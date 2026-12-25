"""Pictures of the CT slice with the largest spleen area, with the outlines of the masks."""
import math

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion

NOTICE = "For research use only. Not for clinical diagnosis."
TILE, HEADER = 384, 44
PREDICTED, REFERENCE = (255, 80, 60), (60, 220, 90)


def _axial(data, affine, k=None):
    """Slices seen from the feet, with the patient's right side on the left of the picture, as radiologists do."""
    ras = nib.as_closest_canonical(nib.Nifti1Image(data, affine))
    spacing = ras.header.get_zooms()
    array = np.asarray(ras.dataobj)
    return (array if k is None else array[:, :, k]), spacing


def draw_case(name, image, mask, reference, dice):
    mask_ras, spacing = _axial(mask.astype(np.uint8), image.affine)
    ref_ras = None if reference is None else _axial(reference.astype(np.uint8), image.affine)[0]
    shown = mask_ras if mask_ras.any() or ref_ras is None else ref_ras
    k = int(shown.sum(axis=(0, 1)).argmax()) if shown.any() else shown.shape[2] // 2

    ct = _axial(image.get_fdata(dtype=np.float32), image.affine)[0][:, :, k]
    gray = (np.clip((ct + 160) / 400, 0, 1) * 255).astype(np.uint8)  # Window: level 40 HU, width 400 HU.
    rgb = np.repeat(gray[..., None], 3, axis=2)
    for m, color in ((ref_ras, REFERENCE), (mask_ras, PREDICTED)):
        if m is not None:
            area = m[:, :, k] > 0
            rgb[area & ~binary_erosion(area)] = color

    # Array axes are (right to left, back to front). The picture needs (front to back, right to left).
    picture = Image.fromarray(np.ascontiguousarray(rgb[::-1, ::-1].transpose(1, 0, 2)))
    width, height = rgb.shape[0] * spacing[0], rgb.shape[1] * spacing[1]
    scale = TILE / max(width, height)
    picture = picture.resize((round(width * scale), round(height * scale)), Image.Resampling.LANCZOS)

    tile = Image.new("RGB", (TILE, TILE + HEADER), "white")
    tile.paste(picture, ((TILE - picture.width) // 2, HEADER + (TILE - picture.height) // 2))
    draw, font = ImageDraw.Draw(tile), ImageFont.load_default(14)
    draw.text((4, 3), f"{name[:32]}, slice {k + 1}/{shown.shape[2]}", "black", font)
    draw.text((4, 22), "no spleen found" if not mask.any() else "" if dice is None else f"Dice {dice:.3f}", "black", font)
    return tile


def save_contact_sheet(tiles, n_total, out_dir):
    cols = min(4, len(tiles))
    sheet = Image.new("RGB", (max(cols * TILE, 2 * TILE), 48 + math.ceil(len(tiles) / cols) * (TILE + HEADER)), "white")
    draw, font = ImageDraw.Draw(sheet), ImageFont.load_default(15)
    draw.text((6, 4), f"First {len(tiles)} of {n_total} CT images. {NOTICE}", "black", font)
    draw.text((6, 25), "Red: TotalSegmentator", PREDICTED, font)
    draw.text((190, 25), "Green: reference mask, if given", (20, 140, 50), font)
    for i, tile in enumerate(tiles):
        sheet.paste(tile, (i % cols * TILE, 48 + i // cols * (TILE + HEADER)))
    sheet.save(out_dir / "preview_image.tiff", compression="tiff_lzw")
    sheet.save(out_dir / "preview_image.png")  # The website shows this one, because browsers can't show TIFF.
