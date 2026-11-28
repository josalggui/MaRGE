"""Conversion of RARE local-denoising .mat files to MRD binary streams."""

import sys
import argparse
import numpy as np
from typing import Generator
import mrd
import scipy.io as sio

from .config import KSPACE_FILTER_SIGMA, SNRAWARE_SIGMA_FACTOR


def gaussian_kspace_filter(shape, sigma):
    """Separable Gaussian k-space weighting, same as TEP 329m (--kspace-filter.sigma) and the
    SNRAware training filters (snraware/projects/mri/snr/filter.py, generate_symmetric_filter):
    h(x) = exp(-sigma^2 x^2 / 2), x = (i - n/2) / (n/2 - 1)  (x = +-1 at the k-space edges).
    Larger sigma = stronger filter; sigma = 1 leaves exp(-1/2) = 0.61 at the edge.
    Normalised to 1 at the k-space centre (signal preserving). Axes of length 1 are untouched."""
    h = np.ones(shape, dtype=np.float32)
    for axis, n in enumerate(shape):
        if n < 2:
            continue
        x = (np.arange(n) - n // 2) / max(n / 2 - 1, 1)
        g = np.exp(-0.5 * (sigma * x) ** 2).astype(np.float32)
        view = [1] * len(shape)
        view[axis] = n
        h = h * g.reshape(view)
    return h


def matToMRD(
    input,
    output_file,
    input_field: str = "",
    noise_scale: float = SNRAWARE_SIGMA_FACTOR,
    readout_divisor=None,
    kspace_filter_sigma: float = KSPACE_FILTER_SIGMA,
):
    """
    Convert a RARE local-denoising .mat file to an MRD binary stream.

    Reads k-space data, physical-space trajectory (kx, ky, kz), geometry metadata,
    partial Fourier fraction, and noise standard deviation from the .mat file.
    Applies inverse_axesOrientation to map from acquisition space (rd, ph, sl) to
    physical space (x, y, z). No noise acquisitions are included in the stream;
    instead, noise_std is embedded as a user parameter in the MRD header.

    Args:
        input (str): Path to the input .mat file.
        output_file (str | file-like | None): Destination MRD file path or writable
            binary stream. If None, writes to stdout.
        input_field (str, optional): .mat field name of the k-space array to use.
            If empty, the k-space is read from sampledCartesian.
        noise_scale (float, optional): factor applied to the TRUE image-noise sigma
            of the (q-corrected, k-filtered) image that the model receives. 1.0 means
            "tell the model exactly the measured noise". Defaults to
            config.SNRAWARE_SIGMA_FACTOR.
        readout_divisor (array-like, optional): Reviewed relative-Q profile. When
            supplied, the same phase-preserving readout-domain correction used by
            TEP is applied to both imaging and noise data before calculating
            ``noise_std``.
        kspace_filter_sigma (float, optional): width of the separable Gaussian
            k-space filter h(x) = exp(-s^2 x^2 / 2), x = (i - n/2) / (n/2 - 1),
            applied before the model, as the TEP 329m server does (s = 1). Defaults to
            config.KSPACE_FILTER_SIGMA; None or <= 0 disables it.

    Raises:
        KeyError: If 'parFourierFraction' or 'data_noise' are missing from the .mat file.
    """
    output = sys.stdout.buffer if output_file is None else output_file
    mat_data = sio.loadmat(input)

    # ----------------------------
    # Header info
    # ----------------------------
    axesOrientation = mat_data["axesOrientation"][0]
    nPoints = mat_data["nPoints"][0]          # rd, ph, sl
    nPoints_sig = nPoints[[2, 1, 0]]          # sl, ph, rd
    inverse_axesOrientation = np.argsort(axesOrientation)
    nXYZ = nPoints[inverse_axesOrientation]   # x, y, z
    nPoints = [int(x) for x in nPoints]
    nXYZ = [int(x) for x in nXYZ]
    axesOrientation = [int(x) for x in axesOrientation]
    nPoints_sig = [int(x) for x in nPoints_sig]

    try:
        rdGradAmplitude = mat_data["rd_grad_amplitude"]
    except Exception:
        rdGradAmplitude = mat_data["rdGradAmplitude"]

    fov = mat_data["fov"][0] * 1e1
    fov_adq = fov[np.array(axesOrientation)]
    fov = [int(x) for x in fov.astype(int)]
    fov_adq = [int(x) for x in fov_adq.astype(np.float32)]

    dfov = (mat_data["dfov"][0] * 1e-3).astype(np.float32)
    acqTime = mat_data["acqTime"][0] * 1e-3  # s

    # ----------------------------
    # PF + noise std
    # ----------------------------
    if "parFourierFraction" in mat_data:
        parFourierFraction = float(np.squeeze(mat_data["parFourierFraction"]))
    elif "partialFourierFraction" in mat_data:
        parFourierFraction = float(np.squeeze(mat_data["partialFourierFraction"]))
    else:
        raise KeyError("El MAT no contiene 'parFourierFraction' (ni 'partialFourierFraction').")

    if "data_noise" not in mat_data:
        raise KeyError("El MAT no contiene 'data_noise' (necesario para std(data_noise)).")

    data_noise = np.asarray(mat_data["data_noise"])
    divisor = None
    if readout_divisor is not None:
        divisor = np.asarray(readout_divisor, dtype=float)
        if (
            divisor.ndim != 1
            or len(divisor) != nPoints[0]
            or not np.isfinite(divisor).all()
            or np.any(divisor <= 0)
        ):
            raise ValueError(
                "readout_divisor must be a finite positive vector matching the readout length."
            )
        from .noise_profile import correct

        data_noise = np.concatenate(
            [correct(row[np.newaxis, :], divisor) for row in data_noise], axis=0
        )

    sigma_k = float(np.std(data_noise))   # complex std of one k-space noise sample

    # ----------------------------
    # k-space
    # ----------------------------
    sampledCartesian = mat_data["sampledCartesian"]
    signal = sampledCartesian[:, 3]

    if input_field:
        kSpace = mat_data[input_field]
    else:
        kSpace = np.reshape(signal, nPoints_sig)  # sl, ph, rd

    kSpace = np.reshape(kSpace, (1, kSpace.shape[0], kSpace.shape[1], kSpace.shape[2]))
    if divisor is not None:
        from .noise_profile import correct

        for slice_index in range(kSpace.shape[1]):
            for phase_index in range(kSpace.shape[2]):
                kSpace[:, slice_index, phase_index, :] = correct(
                    kSpace[:, slice_index, phase_index, :], divisor
                )

    # 329m-like Gaussian k-space filter + image-noise sigma of what the model sees.
    # Only acquired samples carry noise (partial Fourier / zero filling -> sqrt(pF)),
    # and the filter attenuates that noise: sigma = sigma_k/sqrt(2)*sqrt(sum(h^2 acq))/N.
    acquired = np.abs(kSpace[0]) > 0
    n_grid = acquired.size
    if kspace_filter_sigma and kspace_filter_sigma > 0:
        kfilter = gaussian_kspace_filter(kSpace.shape[1:], kspace_filter_sigma)
        kSpace = kSpace * kfilter[np.newaxis]
    else:
        kfilter = np.ones(kSpace.shape[1:], dtype=np.float32)
    sigma_image = sigma_k / np.sqrt(2.0) * np.sqrt(np.sum((kfilter ** 2)[acquired])) / n_grid
    sigma_target = float(noise_scale) * sigma_image
    # The container computes sigma = noise_std / sqrt(2) / sqrt(parFourierFraction * N);
    # write the noise_std that makes it use sigma_target.
    noise_std = sigma_target * np.sqrt(2.0) * np.sqrt(parFourierFraction * n_grid)
    print(f"SNRAware sigma factor: {noise_scale} | k-filter sigma: {kspace_filter_sigma} | "
          f"acquired {acquired.mean():.3f} | image sigma {sigma_image:.4g} -> noise_std = {noise_std:.6g}")

    # k vectors
    kTrajec = np.real(sampledCartesian[:, 0:3]).astype(np.float32)
    kTrajec = kTrajec[:, inverse_axesOrientation]  # x,y,z

    kx = np.reshape(kTrajec[:, 0], nPoints_sig)
    ky = np.reshape(kTrajec[:, 1], nPoints_sig)
    kz = np.reshape(kTrajec[:, 2], nPoints_sig)

    kx = np.reshape(kx, (1, kx.shape[0], kx.shape[1], kx.shape[2]))
    ky = np.reshape(ky, (1, ky.shape[0], ky.shape[1], ky.shape[2]))
    kz = np.reshape(kz, (1, kz.shape[0], kz.shape[1], kz.shape[2]))

    rdTimes = np.linspace(-acqTime / 2, acqTime / 2, num=nPoints[0]).reshape((1, 1, 1, nPoints[0]))

    # Position vectors
    rd_pos = np.linspace(-fov_adq[0] / 2, fov_adq[0] / 2, nPoints[0], endpoint=False)
    ph_pos = np.linspace(-fov_adq[1] / 2, fov_adq[1] / 2, nPoints[1], endpoint=False)
    sl_pos = np.linspace(-fov_adq[2] / 2, fov_adq[2] / 2, nPoints[2], endpoint=False)

    ph_posFull, sl_posFull, rd_posFull = np.meshgrid(ph_pos, sl_pos, rd_pos)
    N = nPoints[0] * nPoints[1] * nPoints[2]
    rd_posFull = rd_posFull.reshape((N, 1))
    ph_posFull = ph_posFull.reshape((N, 1))
    sl_posFull = sl_posFull.reshape((N, 1))

    xyz_matrix = np.concatenate((rd_posFull, ph_posFull, sl_posFull), axis=1)
    xyz_matrix = xyz_matrix[:, inverse_axesOrientation]

    x_esp = np.reshape(xyz_matrix[:, 0], nPoints_sig)
    y_esp = np.reshape(xyz_matrix[:, 1], nPoints_sig)
    z_esp = np.reshape(xyz_matrix[:, 2], nPoints_sig)

    x_esp = x_esp.reshape((1, x_esp.shape[0], x_esp.shape[1], x_esp.shape[2]))
    y_esp = y_esp.reshape((1, y_esp.shape[0], y_esp.shape[1], y_esp.shape[2]))
    z_esp = z_esp.reshape((1, z_esp.shape[0], z_esp.shape[1], z_esp.shape[2]))

    # ----------------------------
    # MRD Header
    # ----------------------------
    h = mrd.Header()

    sys_info = mrd.AcquisitionSystemInformationType()
    sys_info.receiver_channels = 1
    h.acquisition_system_information = sys_info

    e = mrd.EncodingSpaceType()
    e.matrix_size = mrd.MatrixSizeType(x=nXYZ[0], y=nXYZ[1], z=nXYZ[2])
    e.field_of_view_mm = mrd.FieldOfViewMm(x=fov[0], y=fov[1], z=fov[2])

    r = mrd.EncodingSpaceType()
    r.matrix_size = mrd.MatrixSizeType(x=nXYZ[0], y=nXYZ[1], z=nXYZ[2])
    r.field_of_view_mm = mrd.FieldOfViewMm(x=fov[0], y=fov[1], z=fov[2])

    enc = mrd.EncodingType()
    enc.trajectory = mrd.Trajectory.CARTESIAN
    enc.encoded_space = e
    enc.recon_space = r
    h.encoding.append(enc)

    if h.user_parameters is None:
        h.user_parameters = mrd.UserParametersType()

    # doubles
    readout_gradient = mrd.UserParameterDoubleType()
    readout_gradient.name = "readout_gradient_intensity"
    readout_gradient.value = float(np.squeeze(rdGradAmplitude))

    pf_param = mrd.UserParameterDoubleType()
    pf_param.name = "parFourierFraction"
    pf_param.value = float(parFourierFraction)

    noise_param = mrd.UserParameterDoubleType()
    noise_param.name = "noise_std"
    noise_param.value = float(noise_std)

    h.user_parameters.user_parameter_double.append(readout_gradient)
    h.user_parameters.user_parameter_double.append(pf_param)
    h.user_parameters.user_parameter_double.append(noise_param)

    # strings
    axes_param = mrd.UserParameterStringType()
    axes_param.name = "axesOrientation"
    axes_param.value = ",".join(map(str, axesOrientation))

    d_fov = mrd.UserParameterStringType()
    d_fov.name = "dfov"
    d_fov.value = ",".join(map(str, dfov))

    h.user_parameters.user_parameter_string.append(axes_param)
    h.user_parameters.user_parameter_string.append(d_fov)

    # ----------------------------
    # Stream acquisitions
    # ----------------------------
    def generate_data() -> Generator[mrd.StreamItem, None, None]:
        """
        Yield MRD StreamItems for all k-space acquisitions in (slice, phase-encode) order.

        Trajectory vectors are in physical space (kx, ky, kz, rdTimes, x_esp, y_esp, z_esp).

        Yields:
            mrd.StreamItem.Acquisition: One item per k-space line.
        """
        acq = mrd.Acquisition()
        acq.data.resize((1, nPoints[0]))
        acq.trajectory.resize((7, nPoints[0]))
        acq.center_sample = round(nPoints[0] / 2)

        for s in range(nPoints[2]):
            for line in range(nPoints[1]):
                # flags + idx VAN EN head en tu API
                acq.head.flags = mrd.AcquisitionFlags(0)
                if line == 0:
                    acq.head.flags |= mrd.AcquisitionFlags.FIRST_IN_ENCODE_STEP_1
                    acq.head.flags |= mrd.AcquisitionFlags.FIRST_IN_SLICE
                    acq.head.flags |= mrd.AcquisitionFlags.FIRST_IN_REPETITION
                if line == nPoints[1] - 1:
                    acq.head.flags |= mrd.AcquisitionFlags.LAST_IN_ENCODE_STEP_1
                    acq.head.flags |= mrd.AcquisitionFlags.LAST_IN_SLICE
                    acq.head.flags |= mrd.AcquisitionFlags.LAST_IN_REPETITION

                acq.head.idx.kspace_encode_step_1 = line
                acq.head.idx.kspace_encode_step_2 = s
                acq.head.idx.slice = s
                acq.head.idx.repetition = 0

                acq.data[:] = kSpace[:, s, line, :]
                acq.trajectory[0, :] = kx[:, s, line, :]
                acq.trajectory[1, :] = ky[:, s, line, :]
                acq.trajectory[2, :] = kz[:, s, line, :]
                acq.trajectory[3, :] = rdTimes[:, :, :, :]
                acq.trajectory[4, :] = x_esp[:, s, line, :]
                acq.trajectory[5, :] = y_esp[:, s, line, :]
                acq.trajectory[6, :] = z_esp[:, s, line, :]

                yield mrd.StreamItem.Acquisition(acq)

    with mrd.BinaryMrdWriter(output) as w:
        w.write_header(h)
        w.write_data(generate_data())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert MAT to MRD")
    parser.add_argument("-i", "--input", type=str, required=True)
    parser.add_argument("-o", "--output", type=str, required=True)
    parser.add_argument("-f", "--input_field", type=str, default="", help="Optional kSpace field in MAT")
    args = parser.parse_args()

    with open(args.output, "wb") as f:
        matToMRD(args.input, f, input_field=args.input_field)


