# Bessel-like beam experimental intensity dataset

Data for **“Phase-diversity-assisted aberration estimation and feedforward correction of Bessel-like beams”**.

These are **Processed experimental intensity data**, the exact three-channel inputs used by the CNN. They are not raw full-frame CCD images. No model weights, training code, control software, or additional experimental records are included.

## Datasets

| Split | Samples | Purpose |
|---|---:|---|
| `training` | 4,726 | Fit the compared CNN models; 3,726 earlier formal acquisitions and 1,000 October 2026 onsite acquisitions |
| `validation` | 100 | Select checkpoints from a separate onsite acquisition batch |
| `configuration_comparison` | 100 | Compare five fixed architecture/augmentation configurations on the same onsite test samples |
| `independent_test` | 100 | Evaluate the selected frozen ResNet-34 on newly acquired November 30, 2026 samples |

The training, validation, and configuration comparison split is the frozen October 2026 combined catalog. The independent test is the later frozen paper external test. Complete three-image probe groups stay within one split. The 300-sample legacy holdout in the combined catalog is not part of the paper's 100-sample configuration comparison and is omitted here.

## Array and label contract

Each `manifest.jsonl` line gives a `sample_id`, relative `image` filename, image SHA-256, six `label_waves_rms` values, and the shared triplet `normalization_scale`. The matching `.npy` file contains one `(3, 512, 512)` `float32` array in channel-first order. No lossy encoding or value conversion has been applied to the stored image files. Labels preserve the precision of their frozen source manifests.

Channel order is **minus, zero, plus**: Zernike `Z4` defocus probes of **−1, 0, +1 waves RMS**, respectively, added to the same aberration state. The six label coefficients are **Noll Z4, Z5, Z6, Z7, Z8, Z11**, in **waves RMS**. They are known injected SLM coefficients, not independently measured wavefronts of an external lens. The prediction normalization scales in the same order are **12, 5, 5, 1.5, 1.5, 1.5 waves RMS**.

The original frames were cropped to `1024 × 1024` around a fixed batch reference center. Each nonoverlapping `2 × 2` block was area averaged to produce `512 × 512`. For each triplet, the 99.9th percentile of all three resized images gives one shared scalar scale. All channels were divided by that scale and stored as `float32`; they were not separately recentered or normalized. The scalar is retained per sample in the manifest. Do not normalize the `.npy` file again when reproducing CNN inputs.

## Download and extract the Release data

Download the desired ZIP archives and `SHA256SUMS.txt` from this repository's GitHub **Releases** page after publication. The full training set consists of ten independent archives named `training_000000-000499.zip` through `training_004500-004725.zip`. The first nine contain 500 samples each; the last contains 226. Validation, configuration comparison, and independent test each have one archive: `validation.zip`, `configuration_comparison.zip`, and `independent_test.zip`. Download all ten training archives for the complete 4,726-sample training split. Every archive is a standard lossless ZIP and can be extracted by itself; these are separate archives, not dependent pieces of a multipart ZIP.

Check downloaded archive hashes against `SHA256SUMS.txt` (for example, run `sha256sum -c SHA256SUMS.txt` in a folder containing all archives). Extract each archive into the same empty destination folder using your ZIP tool or `python -m zipfile -e ARCHIVE.zip DESTINATION`. The training archives create separate `datasets/training/part_01` through `part_10` directories; the other archives create `datasets/validation`, `datasets/configuration_comparison`, and `datasets/independent_test`. No file from one ZIP is required to open another. Each part has its own `manifest.jsonl` with the original metadata lines and its corresponding unchanged `.npy` files. Concatenating the ten training manifests in part order reproduces the original complete training manifest byte for byte.

Install `requirements.txt`, then run `python examples/load_dataset.py datasets/training/part_01` to inspect the first downloaded training sample. For another split, pass its extracted directory instead. The example verifies the image hash. In the local preparation directory, before Release extraction, the original complete training split remains at `datasets/training`.

```python
import json
from pathlib import Path
import numpy as np

folder = Path('datasets/training/part_01')
record = json.loads((folder / 'manifest.jsonl').open(encoding='utf-8').readline())
image = np.load(folder / record['image'], allow_pickle=False)  # (3, 512, 512)
label = np.asarray(record['label_waves_rms'], dtype=np.float64)  # (6,)
```

## Public scope

This release contains processed experimental intensity data and standalone evaluation metric code. It excludes raw full-frame CCD images, CNN model weights, complete training code, and laboratory control software. The released inputs and code support inspection of the stated data splits and metrics; they do **not** constitute a complete reproduction of every experiment or result in the paper.

## Metrics

`metrics/prediction_metrics.py` exposes `prediction_metrics(predictions, targets)` for per-mode MAE/RMSE in waves RMS and overall nMAE/nRMSE. The normalized metrics divide each of the six residual columns by its fixed scale, then average all sample-mode entries. `metrics/beam_metrics.py` exposes `beam_metrics(image, center_xy_px=None)` for circular symmetry error, first sidelobe peak ratio, radial `J0²` fit `R²`, and main-lobe FWHM diameter in pixels. Its `fwhm_cv(position_mean_fwhm_px)` uses the sample standard deviation of axial-position mean FWHM values (`ddof=1`) divided by their mean; multiply by 100 for percent. `metrics/beam_contract.json` contains the frozen optical metric settings. Optical metrics are computed on the corresponding single-plane measured intensity image, ordinarily a full-resolution CCD crop; the CNN input arrays are supplied for regression reproducibility and are not substitutes for those beam-quality measurements.

```python
from metrics.prediction_metrics import prediction_metrics
from metrics.beam_metrics import beam_metrics, fwhm_cv

# predictions and targets have shape (N, 6), in the Noll order above.
scores = prediction_metrics(predictions, targets)
# beam = beam_metrics(single_plane_intensity_image)
# axial_cv_percent = 100 * fwhm_cv(position_mean_fwhm_px)
```

The methods and parameters follow the frozen regression metric implementation, optical quality contract, and paper axial-scan calculation. `integrity_summary.json` records split counts, byte sizes, and source catalog hashes without exposing local paths.
