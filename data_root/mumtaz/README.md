# Mumtaz Placeholder

Place the Mumtaz LMDB data for depression detection in this directory.

Expected structure:

```text
data_root/mumtaz/
└── lmdb/
    ├── data.mdb
    └── lock.mdb
```

The LMDB must contain the following entries:

- `__keys__`: A list of keys for `train`, `val`, `test` splits
- Each sample key: A pickled dict containing `sample` and `label`

Raw and derived datasets are not included in the repository due to licensing.
