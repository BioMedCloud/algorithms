# BioMedCloud algorithms

This repo stores the image analysis algorithms of [BioMedCloud](https://github.com/BioMedCloud). Each algorithm is stored in a folder. It is used together with [`batch`](https://github.com/BioMedCloud/batch), which builds the Docker images that run on AWS Batch.

Available now:

- 2D Gaussian localization, a single-molecule localization microscopy (SMLM) algorithm
- ResNet-50 for grading diabetic retinopathy in fundus images (`resnet50`)
- Spleen segmentation in CT images with TotalSegmentator (`spleen_seg`)

INSPR Biplane will be added later.

## Versions of 2D Gaussian localization

| Folder | What it is | Results in the paper |
|---|---|---|
| `two_d_gaussian_benchmark` | The version archived for the benchmarks of March 2026. It is not maintained | Runtimes, costs and instance selection |
| `two_d_gaussian` | A later version with a revised detection step | The output consistency test (Table S6) |

The two versions detect different numbers of molecules, so don't compare their results directly. With the parameters below, the 256.3 MB dataset of the paper gives 118,733 localizations with `two_d_gaussian_benchmark` and 126,036 with `two_d_gaussian` on a CPU. On a GPU, the number can differ slightly between runs.

### Known limitations of `two_d_gaussian_benchmark`

Only unused files and an unused color map were removed. The computation is kept as it was, including these limitations:

- `psf_sigma`, `intensity_threshold`, `distance_threshold` and `contrast_stretching_percentile` are read from the configuration but not used. The initial PSF sigma is 2.0 pixels, the detection false-positive rate is 1e-9, the cluster size is 5 to 15 pixels, and the minimum distance between emitters is 8 pixels.
- No camera gain or offset correction is applied.

### Known limitations of both versions

- The column `LLR` in `coordinates.csv` is incorrect, because of an error in the formula. It is not used to filter the localizations.
- `two_d_gaussian` does not correct the drift of an input that fits in one batch (at most 2,000 frames), because drift is measured between batches. `two_d_gaussian_benchmark` fails with such an input.

## ResNet-50

For research use only. It is not a medical device and must not be used for clinical diagnosis.

The trained weights are not published. To train your own model, download [APTOS 2019](https://www.kaggle.com/c/aptos2019-blindness-detection) and accept its rules, prepare the images with `resnet50/tools/prepare_aptos.py`, and train with the commands in `resnet50/local_run_cmd.txt`. Then put `model_best.pth` into `resnet50/model/` before building the image. See the [README of the algorithm](resnet50/README.md) (in Chinese) for the input formats and outputs.

## Spleen segmentation

For research use only. Not for clinical diagnosis. See the [README of the algorithm](spleen_seg/README.md).

## Run an algorithm

`run.py` reads a folder of TIFF files, and writes `coordinates.csv`, `preview_image.tiff` and `drift_plot.png`. Use Python 3.10 and install `requirements.txt` of the algorithm first.

```shell
cd two_d_gaussian_benchmark
python run.py \
  --config '{"psf_sigma": 1, "subregion_size": 3, "intensity_threshold": 3, "distance_threshold": 3, "amplify_factor": 10, "super_resolution_image_rendering_sigma": 0.3, "contrast_stretching_percentile": 99}' \
  --input-dir-path <input_directory> \
  --output-dir-path <output_directory>
```

```shell
cd two_d_gaussian
python run.py \
  --config '{"pixel_size": 0.12, "psf_sigma": 1, "subregion_size": 3, "amplify_factor": 10, "super_resolution_image_rendering_sigma": 0.3, "contrast_stretching_percentile": 99}' \
  --input-dir-path <input_directory> \
  --output-dir-path <output_directory>
```

`pixel_size` is required by `two_d_gaussian` and is in micrometers. `coordinates.csv` is in micrometers for `two_d_gaussian`, and in camera pixels for `two_d_gaussian_benchmark`.

If neither `gain` and `offset` nor `na` and `wavelength` are given, `two_d_gaussian` uses a gain of 1 and an offset of 100.

To build a Docker image, follow the README of [`batch`](https://github.com/BioMedCloud/batch).

## License

Apache License 2.0. See [LICENSE](LICENSE).
