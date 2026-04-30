# CHB-MIT Placeholder

Place the CHB-MIT pickle files for downstream classification in this directory.

Expected structure:

```text
data_root/chbmit/
├── train/
├── val/
└── test/
```

Each pickle file contains the following keys:

- `X`: raw EEG array, expected shape `(16, 2560)`
- `y`: binary seizure label

The original dataset and preprocessed files are not included in the repository due to licensing.
