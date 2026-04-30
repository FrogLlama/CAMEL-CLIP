# Preprocessing

This directory contains dataset preprocessing scripts used before CAMEL-CLIP training and downstream evaluation.

## TUAB

- `preprocess_tuab.py`

Converts TUAB EDF files into fixed-size patch pickle files used by the CAMEL-CLIP training and evaluation loaders.

Expected output:

```text
data_root/tuab_preprocessed/
├── train/
│   └── <sample_id>_w00.pkl
└── eval/
    └── <sample_id>_w00.pkl
```

Each pickle contains:

- `eeg_patches`: EEG patch array with shape `(21, 6, 200)`
- `report`: report text
- `sample_id`: sample identifier

## CHB-MIT

- `chbmit/process1.py`
- `chbmit/process2.py`

These scripts are adapted from the CBraMod preprocessing pipeline. They prepare CHB-MIT seizure detection data for downstream classification.

Expected downstream loader input:

```text
data_root/chbmit/
├── train/
├── val/
└── test/
```

Each pickle contains:

- `X`: raw EEG array expected by `camelclip.datasets.chbmit_dataset.CHBMITDataset`
- `y`: binary seizure label

## Mumtaz

- `preprocessing_mumtaz.py`

Prepares Mumtaz depression detection data into an LMDB database used by `camelclip.datasets.mumtaz_dataset.MumtazDataset`.

Expected LMDB location:

```text
data_root/mumtaz/lmdb/
├── data.mdb
└── lock.mdb
```

## Notes

The raw datasets and derived preprocessing outputs are not included in this repository due to dataset licensing and privacy constraints. See the README files under `data_root/` for expected local data layouts.
