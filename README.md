# PSPNet

Code for *EEG-based epileptic seizure prediction with patient-tailored spectral-spatial-temporal feature learning*.

PSPNet is trained separately for each patient. It labels short EEG windows as preictal (before a seizure) or interictal. It has three stages: spectral (frequency bands), spatial (channels) and temporal (time steps). A linear classifier comes last.

## Model

```
EEG window (channels x samples)
  |
  |-- fixed sinc filters: 0-4, 4-8, 8-16, 16-32, 32-64 Hz           \
  |-- learnable sinc filters: 8 bands, band edges learned            /  spectral
  |
  |-- channel mixing with a learnable adjacency matrix                \
  |-- depthwise spatial convolution, one set of filters per band      /  spatial
  |
  |-- temporal convolution and pooling                                \
  |-- 5 shifted views -> self-attention -> TCN (one per view)          |  temporal
  '-- linear classifier -> interictal / preictal                      /
```

## Data

The code reads windows saved as `.npy` arrays of shape `(n_windows, n_channels, n_samples)`. We used 5-s windows.

| `--dataset` | Sampling rate | Channels | Preictal files | Interictal files |
|---|---|---|---|---|
| `chbmit` | 256 Hz | 23 bipolar | `<patient>/pre/*.npy` | `<patient>/inter/*.npy` |
| `siena` | 512 Hz | 27 referential | `<patient>/pre/*.npy` | `<patient>/inter/*.npy` |
| `kaggle` | 400 Hz | 15-24 intracranial | `pre/<patient>_pre_*.npy` | `inter/<patient>_inter.npy` |

File paths are relative to `--data_root`. Default patients:


## Training

```
python train.py --dataset chbmit --data_root /path/to/chbmit --device cuda:0
python train.py --dataset siena  --data_root /path/to/siena  --device cuda:0
python train.py --dataset kaggle --data_root /path/to/kaggle --device cuda:0
```

Ablations:

- `--no_learned_bands` keeps only the fixed bands.
- `--no_channel_graph` removes the adjacency matrix.


## Citation

If you use this code, please cite *EEG-based epileptic seizure prediction with patient-tailored spectral-spatial-temporal feature learning*.
