# Spleen segmentation in CT images

Outlines the spleen in abdominal CT images with [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) 2.18.0 and measures its volume. We did not train or tune a model.

**For research use only. Not for clinical diagnosis.**

It uses the open task `total` with `roi_subset=["spleen"]`, whose code and weights have the Apache-2.0 license. The image contains the two models that are needed, so a job never downloads anything. The usage statistics of TotalSegmentator are turned off.

## Input

A ZIP file with one or more 3D CT images in NIfTI format (`.nii.gz` or `.nii`, in Hounsfield units). To compare with reference masks, put them in a folder whose name starts with `label`, with the same file names as the images. This is the layout of the Medical Segmentation Decathlon:

```text
imagesTr/spleen_10.nii.gz
labelsTr/spleen_10.nii.gz
```

Every value above 0 in a reference mask counts as spleen. Images without a reference mask are allowed.

## Output

| File | Content |
| --- | --- |
| `segmentation_results.csv` | For each image: status, volume in mL and time. With a reference mask also its volume, Dice, and HD95 in mm |
| `metrics.json` | Mean, standard deviation, median, minimum and maximum. Only written if there are reference masks |
| `preview_image.tiff`, `preview_image.png` | The slice with the largest spleen area of the first images, with outlines |
| `model_info.json` | Versions, GPU and checksums of the weights |
| `masks/`, `previews/` | One mask (NIfTI) and one picture for each image. Only in `output.zip` |

An image that can't be processed stays in the table with the status `failed`, and has Dice 0 if it has a reference mask. The job fails only if every image failed.

HD95 is the 95th percentile of the pooled distances between the two surfaces, in both directions.

## Parameters

`preview_cases` (1 to 50, 12 by default) is the number of images in the preview picture. It does not change the segmentation.

## Run it without Docker

```shell
pip install TotalSegmentator==2.18.0 nnunetv2==2.6.2 torch==2.6.0 torchvision==0.21.0 numpy==2.2.6
python tools/download_weights.py
python run.py --config '{}' --input-dir-path <input_directory> --output-dir-path <output_directory>
```

`requirements.txt` has the exact versions for the Linux image. The masks can differ by a few voxels between runs and between GPUs. `tools/compare_masks.py` compares the masks of two runs.

## References

- Wasserthal J, et al. TotalSegmentator: Robust Segmentation of 104 Anatomic Structures in CT Images. Radiology: Artificial Intelligence, 2023. https://doi.org/10.1148/ryai.230024
- Isensee F, et al. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. Nature Methods, 2021. https://doi.org/10.1038/s41592-020-01008-z
