"""Export of TEP denoised MRD images and k-space to .mat files."""

import sys
import argparse
import mrd
import scipy.io as sio
import numpy as np

def export(input, output, out_field, out_field_k):
    """
    Read the output of the TEP denoising (329m model, 'vgrappasinglechannel') and save it into a .mat file.

    With --denoising.send-out-ori the MRD stream holds two images: image_series_index
    100 (original after q-correction) and 101 (denoised). The denoised one is saved
    under out_field and its k-space (via FFT) under out_field_k; the original one,
    if present, under out_field + '_ori' and out_field_k + '_ori'.

    Args:
        input (file-like | str): Binary MRD stream or path to the input file.
        output (str): Path to the .mat file where results will be saved.
        out_field (str): Field name for the denoised image.
        out_field_k (str): Field name for the denoised k-space.

    Returns:
        np.ndarray: Denoised image data from the MRD stream (before removing the channel dimension).

    Raises:
        RuntimeError: If no image with image_series_index 101 is found.
    """
    img_ori = None
    img_den = None
    with mrd.BinaryMrdReader(input) as reader:
        header = reader.read_header()
        assert header is not None, "No header found in reconstructed file"

        for item in reader.read_data():
            if isinstance(item, (mrd.StreamItem.ImageFloat, mrd.StreamItem.ImageComplexFloat)):
                series = item.value.head.image_series_index
                print(f"MRD image: image_series_index={series}, shape={item.value.data.shape}")
                if series == 100:
                    img_ori = item.value.data
                elif series == 101:
                    img_den = item.value.data

    if img_den is None:
        raise RuntimeError("No denoised image found. Expected image_series_index 101.")

    rawData = sio.loadmat(output)
    rawData[out_field] = img_den[0]
    rawData[out_field_k] = np.fft.fftshift(np.fft.fftn(np.fft.fftshift(img_den[0])))
    if img_ori is not None:
        rawData[out_field + '_ori'] = img_ori[0]
        rawData[out_field_k + '_ori'] = np.fft.fftshift(np.fft.fftn(np.fft.fftshift(img_ori[0])))
    rawData = {k: v for k, v in rawData.items() if not k.startswith('__')}
    sio.savemat(output, rawData)
    return img_den

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Save recon in .mat file")
    parser.add_argument('-i', '--input', type=str, required=False, help="Input file (default stdin)")
    parser.add_argument('-o', '--output', type=str, required=False, help="Output filename .mat")
    parser.add_argument('-of', '--out_field', type=str, required=False, help="Recon img name field")
    parser.add_argument('-ofk', '--out_field_k', type=str, required=False,
                                               help = "Recon kspace name field")
    # parser.set_defaults(
    #     input = '/home/teresa/marcos_tyger/Brain_Images/output.bin',
    #     output= '/home/teresa/marcos_tyger/Brain_Images/brainIR.mat',
    #     out_field = 'tyger_test'
    # )
    
    args = parser.parse_args()

    input = open(args.input, "rb") if args.input is not None else sys.stdin.buffer

    export(input, args.output, args.out_field, args.out_field_k)
