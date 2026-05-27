# Datasets

The large datasets used in this project are **not** distributed with this
repository. They are governed by their own licenses and must be obtained from
their official sources. After downloading, place each dataset under this
`dataset/` directory using the layout below.

```
dataset/
├── CAMUS_public/        # download separately (see below)
│   └── database_nifti/
├── EchoNet-Dynamic/     # download separately (see below)
│   ├── FileList.csv
│   ├── VolumeTracings.csv
│   └── Videos/
└── doppler/             # included in this repository
    ├── annotated/
    └── test/
```

## CAMUS

Multi-class 2D echocardiography segmentation dataset (LV endocardium,
myocardium, left atrium) used to train Stage 1.

- **Official page:** https://www.creatis.insa-lyon.fr/Challenge/camus/
- **License:** CC BY-NC-SA 4.0 (non-commercial, attribution, share-alike).
  Free for non-commercial scientific research only.
- **Expected path:** `dataset/CAMUS_public/database_nifti/` (configurable in
  `model/configs/camus_unet.yaml`).

**Required citation:**

> S. Leclerc, E. Smistad, J. Pedrosa, A. Østvik, et al. "Deep Learning for
> Segmentation using an Open Large-Scale Dataset in 2D Echocardiography." *IEEE
> Transactions on Medical Imaging*, vol. 38, no. 9, pp. 2198–2210, Sept. 2019.
> doi: [10.1109/TMI.2019.2900516](https://doi.org/10.1109/TMI.2019.2900516)

## EchoNet-Dynamic

Large-scale echocardiography video dataset used here for cross-dataset
evaluation of the Stage 1 model.

- **Official page:** https://echonet.github.io/dynamic/
- **Access:** requires accepting the Stanford AIMI research-use agreement before
  download. Redistribution is not permitted, so it is not shipped here.
- **Expected path:** `dataset/EchoNet-Dynamic/` containing `FileList.csv`,
  `VolumeTracings.csv`, and the `Videos/` directory. Path configurable in
  `model/configs/echonet_eval.yaml`.

**Required citation:**

> D. Ouyang, B. He, A. Ghorbani, N. Yuan, et al. "Video-based AI for beat-to-beat
> assessment of cardiac function." *Nature*, vol. 580, pp. 252–256, 2020.
> doi: [10.1038/s41586-020-2145-8](https://doi.org/10.1038/s41586-020-2145-8)

## Doppler

The color-Doppler samples and their annotations (`doppler/`) are included in
this repository and used by Stage 2.
