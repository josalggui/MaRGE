"""Prepare Binary MRD for SNRAware using a reviewed relative noise profile.

python -m loc_workflow.noise_profile fit scan.mrd profile.json --noise-origin dedicated
python -m loc_workflow.noise_profile fit scan.mrd profile.json --noise-origin dedicated --exclude-noise 2
python -m loc_workflow.noise_profile apply scan.mrd profile.json corrected.mrd

This program does not submit remote jobs, reconstruct PF, or certify SNR units.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
try:
    from mkl_fft.interfaces.numpy_fft import fftn, ifftn, fftshift, ifftshift
except ImportError:
    from scipy.fft import fftn, ifftn, fftshift, ifftshift


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def image_readout(data):
    return fftshift(ifftn(ifftshift(data, axes=1), axes=[1], norm='ortho'), axes=1)


def encode_readout(data):
    return fftshift(fftn(ifftshift(data, axes=1), axes=[1], norm='ortho'), axes=1)


def correct(data, divisor):
    """Complex phase-preserving division in the readout image domain."""
    data = np.asarray(data)
    if data.ndim != 2 or data.shape[0] != 1 or data.shape[1] != len(divisor):
        raise ValueError('Expected single-channel matching readouts; no interpolation or multicoil calibration is implemented.')
    if not np.iscomplexobj(data) or not np.isfinite(data).all():
        raise ValueError('Expected finite complex acquired data.')
    return encode_readout(image_readout(data) / divisor[None, :]).astype(np.complex64)


def validate_profile(profile):
    q = np.asarray(profile['q_relative'], dtype=float)
    if q.ndim != 1 or len(q) < 2 or not np.isfinite(q).all() or np.any(q <= 0):
        raise ValueError('Divisor must be a finite strictly positive vector.')
    if not np.isclose(q.mean(), 1, rtol=1e-12, atol=1e-12):
        raise ValueError('Divisor must already have arithmetic mean 1.')
    ids = profile['noise_selection']['included_measurements_one_based']
    count = profile['noise_selection']['original_noise_measurement_count']
    if not ids or len(set(ids)) != len(ids) or any(type(i) != int or not 1 <= i <= count for i in ids):
        raise ValueError('Invalid retained-noise selection.')
    if not profile.get('source_sha256'):
        raise ValueError('Profile must be bound to the original MRD SHA256.')
    return q, set(ids), count


def fit(args):
    import mrd
    from .noise_profile_model import fit_with_emi, VERSION
    source = Path(args.input)
    target = Path(args.profile)
    if target.exists():
        raise FileExistsError(target)
    before = sha(source)
    samples = []
    with mrd.BinaryMrdReader(str(source)) as reader:
        reader.read_header()
        for item in reader.read_data():
            if not isinstance(item, mrd.StreamItem.Acquisition):
                continue
            if mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT not in item.value.head.flags:
                continue
            data = item.value.data
            if data.shape[0] != 1:
                raise ValueError('This validated profile recipe supports single-channel data only.')
            samples.append(np.array(data[0], copy=True))
    if not samples:
        raise ValueError('No noise-flagged records found. Do not substitute imaging lines silently.')
    excluded = set(args.exclude_noise)
    if any(not 1 <= i <= len(samples) for i in excluded):
        raise ValueError('Excluded noise measurement is outside the recorded range.')
    retained = [i for i in range(1, len(samples) + 1) if i not in excluded]
    if not retained:
        raise ValueError('At least one noise measurement must remain.')
    noise = np.asarray(samples)[np.asarray(retained) - 1]
    if not np.isfinite(noise).all():
        raise ValueError('Nonfinite calibration noise.')
    fitted = fit_with_emi(np.asarray(np.abs(image_readout(noise)), dtype=np.float64), include_rolloff=True)
    if not fitted['optimizer_success']:
        raise ValueError('Profile optimizer did not converge.')
    power = np.asarray(fitted['power'], dtype=float)
    x = np.linspace(-1, 1, len(power))
    for component in fitted['narrow_components']:
        power += component['amplitude_power'] * np.exp(-0.5 * ((x-component['center_normalized']) / component['sigma_normalized'])**2)
    rms = np.sqrt(power)
    profile = {
        'method': 'Resonance plus floor times independent logistic power edges; narrow EMI is diagnostic only',
        'fit_version': VERSION, 'fit_parameters': fitted,
        'noise_origin': 'Dedicated noise records as declared by operator',
        'source_sha256': before, 'source_filename': source.name,
        'q_relative': (rms / rms.mean()).tolist(),
        'noise_selection': {'included_measurements_one_based': retained,
            'excluded_measurements_one_based': sorted(excluded),
            'original_noise_measurement_count': len(samples)},
        'noise_scaling_factor_for_server': 1.41425,
        'model_helper_sha256': sha(Path(__file__).with_name('noise_profile_model.py')),
        'note': 'Relative brightness correction only; SNR-unit calibration is not certified.'}
    validate_profile(profile)
    if sha(source) != before:
        raise ValueError('Source changed during fitting.')
    write_json(target, profile)
    print(f'Saved {target}; retained {len(retained)}/{len(samples)} noise measurements.')
    return profile


def verify_stream(source, destination, q, selected):
    import mrd
    seen = 0
    written = 0
    maximum = 0.
    with mrd.BinaryMrdReader(str(source)) as src, mrd.BinaryMrdReader(str(destination)) as dst:
        if src.read_header() != dst.read_header():
            raise ValueError('MRD header changed.')
        iterator = iter(dst.read_data())
        for item in src.read_data():
            acquisition = isinstance(item, mrd.StreamItem.Acquisition)
            if acquisition and mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT in item.value.head.flags:
                seen += 1
                if seen not in selected:
                    continue
            actual = next(iterator)
            if type(item) != type(actual):
                raise ValueError('Stream item type changed.')
            if acquisition:
                if item.value.head != actual.value.head:
                    raise ValueError('Acquisition header changed.')
                expected = correct(item.value.data, q)
                error = float(np.max(np.abs(expected - actual.value.data)))
                maximum = max(maximum, error)
                if error != 0:
                    raise ValueError(f'Corrected samples fail exact same-backend verification: {error}')
            written += 1
        if next(iterator, None) is not None:
            raise ValueError('Unexpected extra output records.')
    return {'verified_stream_records': written, 'max_transform_error': maximum}


def apply(args):
    import mrd
    source, destination = Path(args.input), Path(args.output)
    profile_path = Path(args.profile)
    profile = json.loads(profile_path.read_text(encoding='utf-8'))
    q, selected, total_noise = validate_profile(profile)
    report_path = destination.with_suffix('.report.json')
    temporary = destination.with_suffix(destination.suffix + '.partial')
    if source.resolve() == destination.resolve() or destination.exists() or report_path.exists() or temporary.exists():
        raise FileExistsError('Choose a new output path; originals and previous outputs are never overwritten.')
    before = sha(source)
    if before != profile['source_sha256']:
        raise ValueError('Profile belongs to a different original MRD. Fit/review a profile for this input.')
    counts = {'noise_seen': 0, 'noise_written': 0, 'imaging_written': 0, 'expected_covariance_samples': 0}
    try:
        with mrd.BinaryMrdReader(str(source)) as reader:
            header = reader.read_header()
            def stream():
                for item in reader.read_data():
                    if isinstance(item, mrd.StreamItem.Acquisition):
                        acquisition = item.value
                        is_noise = mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT in acquisition.head.flags
                        if is_noise:
                            counts['noise_seen'] += 1
                            if counts['noise_seen'] not in selected:
                                continue
                            counts['noise_written'] += 1
                            counts['expected_covariance_samples'] += int(acquisition.data.size)
                        else:
                            counts['imaging_written'] += 1
                        acquisition.data = correct(acquisition.data, q)
                    yield item
            with mrd.BinaryMrdWriter(str(temporary)) as writer:
                writer.write_header(header)
                writer.write_data(stream())
        if counts['noise_seen'] != total_noise or counts['noise_written'] != len(selected):
            raise ValueError('Noise count differs from the approved profile.')
        verification = verify_stream(source, temporary, q, selected)
        if sha(source) != before:
            raise ValueError('Original MRD changed during processing.')
        temporary.replace(destination)
        write_json(report_path, {'input': str(source), 'input_sha256': before,
            'profile_sha256': sha(profile_path), 'output': str(destination),
            'output_sha256': sha(destination), 'divisor_min': float(q.min()),
            'divisor_max': float(q.max()), 'noise_origin': profile.get('noise_origin'),
            'method': profile.get('method'), **counts, **verification,
            'server_settings': {'noise_scaling_factor': 1.41425,
                'q_correction_num_noise_readout_required': 1000000000,
                'denoising_scaling_factor': 1.0, 'output_scale': 1.0,
                'kspace_filter_sigma': 1.0, 'partial_fourier_method': 'None'},
            'next_step': 'Use corrected MRD for BOTH fresh covariance and reconstruction. Never reuse an old covariance buffer. Confirm server Q is skipped.'})
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
    print(f'Prepared and verified {destination}; see {report_path}. No remote job submitted.')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    f = commands.add_parser('fit', help='Fit a relative profile from declared dedicated noise; review before apply.')
    f.add_argument('input'); f.add_argument('profile')
    f.add_argument('--noise-origin', choices=['dedicated'], required=True,
        help='Do not use this automatic fit on noise proxies extracted from imaging data.')
    f.add_argument('--exclude-noise', nargs='*', type=int, default=[])
    f.set_defaults(run=fit)
    a = commands.add_parser('apply', help='Apply a source-matched approved profile, preserving complex data and metadata.')
    a.add_argument('input'); a.add_argument('profile'); a.add_argument('output'); a.set_defaults(run=apply)
    args = parser.parse_args(); args.run(args)

if __name__ == '__main__':
    main()



