# MR-Quantify — Model

Implementation of the MR-Quantify segmentation pipeline. Stage 1 performs
multi-class segmentation (LV endocardium, myocardium, left atrium) on 4-chamber
frames from the CAMUS dataset. The code runs on Apple Silicon (MPS backend) as
well as CUDA.

## Setup

```bash
cd model
python3 -m venv .venv
.venv/bin/pip install -e .
```

> The commands below call `.venv/bin/python` directly instead of activating the
> virtualenv, to avoid conflicts with shell aliases (e.g. a custom `python`
> alias in `~/.zshrc`).

## Layout

```
model/
├── configs/
│   ├── camus_unet.yaml     # Stage 1 training hyper-parameters
│   ├── doppler_unet.yaml   # Stage 2 (Doppler jet) configuration
│   └── echonet_eval.yaml   # cross-dataset evaluation settings
├── src/mr_quantify/
│   ├── data/               # datasets, transforms, splits (CAMUS, Doppler, EchoNet)
│   ├── models/unet.py      # wrapper over monai.networks.nets.UNet
│   ├── clinical/           # clinical measurements (LA area, EF Simpson, MV plane)
│   ├── losses.py           # combined Dice + CrossEntropy loss
│   ├── metrics.py          # per-class Dice, IoU, pixel accuracy
│   ├── train.py            # training loop
│   ├── evaluate.py         # evaluate a checkpoint on the test set
│   ├── infer.py            # single-image inference
│   ├── doppler_*.py        # Stage 2 training / inference / evaluation
│   └── evaluate_echonet.py # cross-dataset evaluation on EchoNet-Dynamic
├── notebooks/              # dataset exploration and result visualization
└── outputs/                # checkpoints, figures, metrics (not versioned)
```

## Usage

```bash
# Smoke test: 5 epochs on a reduced subset (verifies the pipeline end-to-end)
python3 -m mr_quantify.train --config configs/camus_unet.yaml --epochs 5 --smoke

# Full training
python3 -m mr_quantify.train --config configs/camus_unet.yaml

# Evaluate on the test set (replace <run_name> with the folder created under outputs/checkpoints/)
python3 -m mr_quantify.evaluate --checkpoint outputs/checkpoints/<run_name>/best.pt

# Single-image inference
python3 -m mr_quantify.infer \
    --image ../dataset/CAMUS_public/database_nifti/patient0001/patient0001_4CH_ED.nii.gz \
    --checkpoint outputs/checkpoints/<run_name>/best.pt

# TensorBoard
.venv/bin/tensorboard --logdir outputs/runs/
```

## Dataset

CAMUS must be extracted to `../dataset/CAMUS_public/`. The path is configurable
in `configs/camus_unet.yaml`. The default view is 4-chamber (4CH), using the
ED and ES frames. See [`../dataset/README.md`](../dataset/README.md) for download
instructions.

## Metrics

`evaluate.py` produces output of the form:

```
mean Dice (fg) = 0.8741
mean IoU  (fg) = 0.7789
pixel accuracy = 0.9521
  bg       dice=0.9777 iou=0.9563
  lv_endo  dice=0.9237 iou=0.8582
  myo      dice=0.8186 iou=0.6928
  la       dice=0.8800 iou=0.7857
```

### Segmented classes

The CAMUS mask labels four classes:

| Code | Class | Description |
|---|---|---|
| `bg` | Background | Everything that is not annotated cardiac tissue (sector cone, pericardium, etc.) |
| `lv_endo` | LV endocardium | Left-ventricular cavity |
| `myo` | LV myocardium | Left-ventricular muscular wall |
| `la` | Left atrium | Chamber above the mitral valve |

### Definitions

- **Dice coefficient** (`[0, 1]`, higher is better): overlap between the
  predicted mask and the ground truth, `2·|P ∩ G| / (|P| + |G|)`. The standard
  metric in medical segmentation and the primary metric reported here.
- **IoU / Jaccard** (`[0, 1]`, higher is better): `|P ∩ G| / |P ∪ G|`. More
  conservative than Dice; `IoU = Dice / (2 − Dice)`.
- **Pixel accuracy** (`[0, 1]`, higher is better): fraction of correctly
  classified pixels. Useful only as a sanity check, since it is dominated by the
  majority (background) class.

### Foreground vs per-class

- **mean Dice (fg) / mean IoU (fg)**: averaged over tissue classes only
  (`lv_endo`, `myo`, `la`), excluding background. This is the headline metric,
  since background is trivial to predict and inflates any global average.
- **per-class dice/iou**: useful for analyzing where the model under-performs.

### Reference values

Literature benchmarks for CAMUS with fully trained models:

| Metric | Expected (well-trained) | CAMUS benchmark (Leclerc et al., 2019) |
|---|---|---|
| Dice `lv_endo` | 0.92–0.95 | 0.939 |
| Dice `myo` | 0.85–0.90 | 0.871 |
| Dice `la` | 0.88–0.92 | 0.892 |
| Mean Dice (fg) | ≥ 0.85 | ~0.90 |

> Smoke-test results are expected to be poor: 5 epochs on ~16 samples is not
> enough to learn. They only verify that the pipeline runs end-to-end. For
> meaningful results, run full training (`100` epochs in the default config).

## CAMUS citation

> S. Leclerc, E. Smistad, J. Pedrosa, A. Østvik, et al. "Deep Learning for
> Segmentation using an Open Large-Scale Dataset in 2D Echocardiography." *IEEE
> Transactions on Medical Imaging*, vol. 38, no. 9, pp. 2198–2210, Sept. 2019.
> doi: [10.1109/TMI.2019.2900516](https://doi.org/10.1109/TMI.2019.2900516)
