import numpy as np
from scipy.fft import fftn, fftshift


def Gain_est(img, NA=1.35, wavelength=0.635, pixel_size=0.12):
    """
    Estimate camera gain and offset using frequency-domain noise statistics.

    Parameters
    ----------
    img : ndarray
        Image stack with shape (frames, height, width)

    Returns
    -------
    g : float
        Estimated gain
    offset : float
        Estimated offset
    """

    # -----------------------------
    # Get dimensions
    # -----------------------------
    N_frames, H, W = img.shape

    # Size of sub-images
    sub_image_size = H // 3

    # Allocate segmented stack
    segmented_images = np.zeros((sub_image_size, sub_image_size, 9 * N_frames))

    row_stride = sub_image_size
    col_stride = sub_image_size

    # -----------------------------
    # Segment images into 3x3 blocks
    # -----------------------------
    index = 0
    for frame in range(N_frames):

        input_image = img[frame]

        for row in range(0, H - sub_image_size + 1, row_stride):
            for col in range(0, W - sub_image_size + 1, col_stride):

                segmented_images[:, :, index] = input_image[
                    row:row + sub_image_size,
                    col:col + sub_image_size
                ]

                index += 1

    N_seg = segmented_images.shape
    seg_H, seg_W, N_seg_frames = N_seg

    # -----------------------------
    # FFT of segmented images
    # -----------------------------
    f_img = fftshift(
        fftn(segmented_images, axes=(0, 1)),
        axes=(0, 1)
    )

    # -----------------------------
    # Build high-frequency mask
    # -----------------------------
    x, y = np.meshgrid(
        np.arange(1, seg_H + 1),
        np.arange(1, seg_W + 1),
        indexing="ij"
    )

    midpoint = seg_H / 2
    L = pixel_size * seg_H

    r = round(2 * NA * L / wavelength)

    mask = np.ones((seg_H, seg_W))
    inside = ((x - midpoint) ** 2 + (y - midpoint) ** 2) < r ** 2
    mask[inside] = 0

    T = np.sum(mask)

    # -----------------------------
    # Power spectrum statistics
    # -----------------------------
    f_power = np.abs(f_img) ** 2

    ave_f_power = np.sum(
        f_power * mask[:, :, None],
        axis=(0, 1)
    ) / (T * seg_H * seg_W)

    M = seg_H * seg_W
    ave_intensity = np.sum(segmented_images, axis=(0, 1)) / M

    # -----------------------------
    # Linear fit
    # -----------------------------
    a, V0 = np.polyfit(ave_intensity, ave_f_power, 1)

    g = (np.mean(ave_f_power) - V0) / np.mean(ave_intensity)
    offset = -V0 / g

    return g, offset
