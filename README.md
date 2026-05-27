# MR-Quantify

Automated quantification of mitral regurgitation from 2D echocardiography.

This repository accompanies an undergraduate thesis (Trabalho de Conclusão de
Curso) developed at the Universidade do Vale do Rio dos Sinos (UNISINOS). It
contains the source code, configuration, and reproducible pipeline for a
deep-learning approach to cardiac chamber segmentation and downstream clinical
measurement.

## Overview

The method is organized as a cascade:

1. **Chamber segmentation (Stage 1)** — a multi-class U-Net segments the left
   ventricular endocardium, the myocardium, and the left atrium from 4-chamber
   echocardiographic frames (CAMUS dataset).
2. **Doppler jet segmentation (Stage 2)** — a lightweight U-Net segments the
   regurgitant jet from color-Doppler frames.
3. **Cross-dataset validation** — the Stage 1 model is evaluated on
   EchoNet-Dynamic to assess generalization beyond the training distribution.

On top of the segmentation masks, the package derives clinical measurements:
left-atrial area, ejection fraction (Simpson's biplane method), and the mitral
valve plane.

## Repository layout

```
mr-quantify/
├── model/            # Python package: data, models, training, evaluation, inference
│   ├── configs/      # YAML configurations for each pipeline stage
│   ├── src/          # mr_quantify package source
│   ├── notebooks/    # dataset exploration and result visualization
│   └── README.md     # detailed setup and usage instructions
└── dataset/          # data root (large datasets are not versioned)
    ├── doppler/      # color-Doppler samples and annotations
    └── README.md     # how to obtain CAMUS and EchoNet-Dynamic
```

The CAMUS and EchoNet-Dynamic datasets are **not** included in this repository.
They are governed by their own licenses and must be downloaded from their
official sources — see [`dataset/README.md`](dataset/README.md).

## Getting started

```bash
cd model
python3 -m venv .venv
.venv/bin/pip install -e .
```

See [`model/README.md`](model/README.md) for the full training, evaluation, and
inference workflow.

## Requirements

- Python 3.10+
- PyTorch 2.2+ with MPS (Apple Silicon) or CUDA support
- See [`model/pyproject.toml`](model/pyproject.toml) for the complete dependency list

## Citation

If you reference the CAMUS dataset, cite:

> S. Leclerc, E. Smistad, J. Pedrosa, A. Østvik, et al. "Deep Learning for
> Segmentation using an Open Large-Scale Dataset in 2D Echocardiography." *IEEE
> Transactions on Medical Imaging*, vol. 38, no. 9, pp. 2198–2210, Sept. 2019.
> doi: [10.1109/TMI.2019.2900516](https://doi.org/10.1109/TMI.2019.2900516)

## License

Source code is released for academic use. The datasets used in this work retain
their original licenses; refer to each dataset's terms before use.

## Author

Pietro Degrazia — Universidade do Vale do Rio dos Sinos (UNISINOS)
