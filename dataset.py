"""Data loading and leave-one-seizure-out splits for PSPNet.

Each patient's EEG is stored as NumPy arrays of windows with shape
(n_windows, n_channels, n_samples):

    preictal   - one file per seizure (the windows before that seizure)
    interictal - one or more files; read in natural name order
                 (inter_0, inter_1, ..., inter_10) and joined into one timeline

One split per seizure. Its preictal windows are the positive test samples and
the other seizures' preictal windows are the positive training samples. The
interictal timeline is cut into as many contiguous blocks as there are
seizures: split k draws its negative test samples from block k only and its
negative training samples from the other blocks, skipping `guard` windows on
each side of block k. Training and test sets never share a window.
"""
import glob
import os
import re
import zlib

import numpy as np

# 23 bipolar CHB-MIT channels, in the order written by the preprocessing.
CHBMIT_CHANNELS = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2", "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ", "P7-T7", "T7-FT9", "FT9-FT10", "FT10-T8", "T8-P8",
]

# 27 referential Siena channels, in the order written by the preprocessing.
SIENA_CHANNELS = [
    "T4", "F9", "F4", "C4", "FC6", "CP5", "Pz", "P3", "O1", "Fz", "CP1", "CP6", "T3", "P4",
    "F7", "F3", "C3", "T6", "FC5", "FC2", "F10", "FC1", "F8", "T5", "O2", "Fp1", "CP2",
]

# File patterns are relative to --data_root; "{patient}" is replaced by the patient ID.
DATASETS = {
    "chbmit": {
        "sfreq": 256,
        "channels": CHBMIT_CHANNELS,
        "patients": [f"chb{i:02d}" for i in (1, 2, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15,
                                             16, 17, 18, 19, 20, 21, 22, 23)],
        "preictal": "{patient}/pre/*.npy",
        "interictal": "{patient}/inter/*.npy",
    },
    "siena": {
        "sfreq": 512,
        "channels": SIENA_CHANNELS,
        "patients": ["PN03", "PN05", "PN09", "PN10", "PN13", "PN14", "PN16", "PN17"],
        "preictal": "{patient}/pre/*.npy",
        "interictal": "{patient}/inter/*.npy",
    },
    "kaggle": {
        "sfreq": 400,
        "channels": None,  # intracranial EEG: no scalp electrode positions
        "patients": ["Dog_1", "Dog_2", "Dog_3", "Dog_4", "Dog_5", "Patient_1", "Patient_2"],
        "preictal": "pre/{patient}_pre_*.npy",
        "interictal": "inter/{patient}_inter.npy",
    },
}


def natural_key(path):
    """Sort key that puts inter_2 before inter_10."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", os.path.basename(path))]


def find_files(data_root, pattern, patient):
    files = glob.glob(os.path.join(glob.escape(data_root), pattern.format(patient=patient)))
    return sorted(files, key=natural_key)


class Windows:
    """Window arrays from several .npy files, joined along the first axis and read lazily."""

    def __init__(self, files):
        self.arrays = [np.load(f, mmap_mode="r") for f in files]
        self.starts = np.cumsum([0] + [len(a) for a in self.arrays])

    def __len__(self):
        return int(self.starts[-1])

    def take(self, index):
        """Windows at the given positions (sorted), as float32."""
        index = np.sort(np.asarray(index, dtype=np.int64))
        parts = []
        for array, lo, hi in zip(self.arrays, self.starts[:-1], self.starts[1:]):
            local = index[(index >= lo) & (index < hi)] - lo
            if local.size:
                parts.append(np.asarray(array[local], dtype=np.float32))
        if not parts:
            return np.empty((0,) + self.arrays[0].shape[1:], dtype=np.float32)
        return np.concatenate(parts)

    def all(self):
        return self.take(np.arange(len(self)))


def split_seed(seed, patient, fold):
    """Seed that depends only on (seed, patient, fold), so every split is reproducible on its own."""
    return zlib.crc32(f"{seed}/{patient}/{fold}".encode())


def leave_one_seizure_out(data_root, dataset, patient, guard=2, seed=0):
    """Yield (k, name, (x_train, y_train), (x_test, y_test), interictal_index) for each seizure.

    k is the seizure's position in the sorted preictal file list and name its file
    name without extension. x arrays are float32 with shape (n, channels, samples);
    y is 1 for preictal and 0 for interictal. interictal_index holds the interictal
    positions used for training and testing. Patients with fewer than two seizures
    yield nothing.
    """
    if guard < 0:
        raise ValueError("guard must be >= 0")
    cfg = DATASETS[dataset]
    pre_files = find_files(data_root, cfg["preictal"], patient)
    inter_files = find_files(data_root, cfg["interictal"], patient)
    if len(pre_files) < 2 or not inter_files:
        return

    interictal = Windows(inter_files)
    preictal = [Windows([f]).all() for f in pre_files]
    positions = np.arange(len(interictal))
    blocks = np.array_split(positions, len(pre_files))

    for k, path in enumerate(pre_files):
        name = os.path.splitext(os.path.basename(path))[0]
        rng = np.random.default_rng(split_seed(seed, patient, k))
        block = blocks[k]
        x_pre_test = preictal[k]
        others = [p for j, p in enumerate(preictal) if j != k and len(p)]
        outside = np.zeros(len(positions), dtype=bool)
        if block.size:
            outside = (positions < block[0] - guard) | (positions > block[-1] + guard)
        if not (len(x_pre_test) and others and block.size and outside.any()):
            print(f"  [{name}] skipped: too few preictal or interictal windows for this split")
            continue

        x_pre_train = np.concatenate(others)
        # Balanced classes: as many interictal windows as preictal ones, or all that are available.
        test_idx = rng.choice(block, min(len(x_pre_test), block.size), replace=False)
        train_idx = rng.choice(positions[outside], min(len(x_pre_train), int(outside.sum())), replace=False)
        assert np.all((train_idx < block[0] - guard) | (train_idx > block[-1] + guard))
        assert np.all((test_idx >= block[0]) & (test_idx <= block[-1]))

        x_test = np.concatenate([x_pre_test, interictal.take(test_idx)])
        y_test = np.r_[np.ones(len(x_pre_test)), np.zeros(len(test_idx))].astype(np.int64)
        x_train = np.concatenate([x_pre_train, interictal.take(train_idx)])
        y_train = np.r_[np.ones(len(x_pre_train)), np.zeros(len(train_idx))].astype(np.int64)

        index = {"train": np.sort(train_idx), "test": np.sort(test_idx)}
        yield k, name, (x_train, y_train), (x_test, y_test), index
