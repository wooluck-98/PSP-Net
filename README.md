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

- Spectral: the fixed filters cover roughly delta to gamma. The learnable filters start at 0-64 Hz in 8-Hz steps and move their edges to the frequencies that matter for the patient. After every optimizer step the edges are kept between 0 Hz and the Nyquist frequency, with bands at least 4 Hz wide.
- Spatial: the adjacency matrix starts from inverse electrode distances on the standard 10-20 template. Weak links are removed and the matrix is normalised. A bipolar channel such as FP1-F7 is placed halfway between its two electrodes. A channel recorded in reverse (P7-T7 next to T7-P7) enters with its sign flipped. The Kaggle data are intracranial, so there the matrix starts as the identity. The matrix is trained with the rest of the network.
- Temporal: self-attention and a temporal convolutional network (TCN) run over five shifted views of the feature sequence. The last step of each view goes to the classifier.

## Requirements

Python 3.7 or newer, PyTorch 1.11 or newer, NumPy, scikit-learn, and MNE-Python. MNE is used only to read electrode positions for CHB-MIT and Siena.

```
pip install torch numpy scikit-learn mne
```

## Data

Preprocessing is not part of this repository. The code reads windows saved as `.npy` arrays of shape `(n_windows, n_channels, n_samples)`. We used 5-s windows. Any window length of at least 280 samples works.

| `--dataset` | Sampling rate | Channels | Preictal files | Interictal files |
|---|---|---|---|---|
| `chbmit` | 256 Hz | 23 bipolar | `<patient>/pre/*.npy` | `<patient>/inter/*.npy` |
| `siena` | 512 Hz | 27 referential | `<patient>/pre/*.npy` | `<patient>/inter/*.npy` |
| `kaggle` | 400 Hz | 15-24 intracranial | `pre/<patient>_pre_*.npy` | `inter/<patient>_inter.npy` |

File paths are relative to `--data_root`. Default patients:

- chbmit: chb01, chb02, chb04-chb10, chb12-chb23
- siena: PN03, PN05, PN09, PN10, PN13, PN14, PN16, PN17
- kaggle: Dog_1-Dog_5, Patient_1, Patient_2 (Patient_1 and Patient_2 resampled to 400 Hz)

Notes on the files:

- There is one preictal file per seizure. Preictal windows of different seizures must not overlap in time.
- Interictal files are read in natural name order (`inter_2` before `inter_10`) and joined into one timeline, so name them in time order.
- Keep only window files in these folders. For example, do not keep a joined copy next to the per-recording files.
- The channel order of CHB-MIT and Siena, the sampling rates and the patient lists are set in `dataset.py`. The CHB-MIT montage contains T8-P8 twice, as in the original recordings.

## Training

```
python train.py --dataset chbmit --data_root /path/to/chbmit --device cuda:0
python train.py --dataset siena  --data_root /path/to/siena  --device cuda:0
python train.py --dataset kaggle --data_root /path/to/kaggle --device cuda:0
```

Ablations:

- `--no_learned_bands` keeps only the fixed bands.
- `--no_channel_graph` removes the adjacency matrix.

| Option | Default |
|---|---|
| `--patients` | all patients of the dataset |
| `--epochs` | 200 |
| `--batch_size` | 256 |
| `--lr` | 5e-4 (Adam) |
| `--weight_decay` | 2e-5 |
| `--gamma` | 0.998 (learning rate multiplied by this after every epoch) |
| `--guard` | 2 |
| `--seed` | 0 |
| `--device` | `cuda` if available, else `cpu` |
| `--out` | `runs` |

The same settings are used for all three datasets.

On one RTX 3090, a chb01 split (3,454 training windows) takes about 1.4 s per epoch, or about 5 min for 200 epochs, and uses about 2.3 GB of GPU memory. Estimated from the training-set sizes, all 21 CHB-MIT patients (84 seizures) take about 7 hours. Training on a CPU is roughly 30 times slower.

Running again with the same `--out`, dataset, ablation flags and seed writes into the same run folder:

- Each patient given is trained again from scratch and its earlier rows are replaced. The other patients' results stay.
- To resume a stopped run, pass the patients that are not finished. You can also split the patients over several jobs.
- The run stops if `--data_root`, `--epochs`, `--batch_size`, `--lr`, `--weight_decay`, `--gamma` or `--guard` differs from the run that created the folder.

## Evaluation

- Each patient is evaluated with leave-one-seizure-out. For every seizure, a new model is trained from scratch.
- The interictal timeline is cut into as many contiguous blocks as the patient has seizures. Split k uses block k for testing. Block k is never used for training.
- Test set: the held-out seizure's preictal windows, plus as many interictal windows from block k (or all of block k if it is smaller).
- Training set: the other seizures' preictal windows, plus as many interictal windows from the other blocks (or all that are available). The `--guard` windows on each side of block k are also left out. If neighbouring windows overlap in time, set `--guard` to at least the number of windows each window overlaps.
- Each model trains for a fixed number of epochs. The test set is used once, after training.
- A window counts as preictal when its preictal probability is above 0.5.
- Metrics are computed per window, with preictal as the positive class: accuracy, sensitivity, specificity, precision, F1 and AUC.
- `summary.csv` first averages the seizures of each patient and then averages over patients.

The random choices (interictal windows, initial weights and batch order) are seeded from `--seed`, the patient and the seizure's position in the sorted preictal file list. A split therefore does not depend on the other splits. Reruns give the same numbers on a CPU with the same number of threads; on a GPU they can differ slightly.

## Outputs

```
runs/<dataset>_<variant>_seed<seed>/
  args.json                                 options of the first run in this folder
  results.csv                               one row per held-out seizure
  summary.csv                               mean per patient, then the mean over patients
  <patient>/results.csv                     this patient's rows
  <patient>/<seizure>.pt                    model weights (state_dict)
  <patient>/<seizure>_interictal_index.npz  interictal positions used for training ("train") and testing ("test")
```

- `<variant>` is `full`, `no-learned-bands`, `no-channel-graph` or `no-learned-bands-no-channel-graph`.
- `<seizure>` is the preictal file name without `.npy`.
- `results.csv` columns: `patient, seizure, n_train, n_test_preictal, n_test_interictal, accuracy, sensitivity, specificity, precision, f1, auc`.
- `summary.csv` columns: `patient, n_seizures` and the same six metrics. The last row, `mean`, is the mean over patients.

## Using the model on its own

```python
import torch
from dataset import CHBMIT_CHANNELS
from train import PSPNet

model = PSPNet(n_channels=23, sfreq=256, channels=CHBMIT_CHANNELS)
model.load_state_dict(torch.load("runs/chbmit_full_seed0/chb01/pre_0.pt", map_location="cpu"))
model.eval()

x = torch.randn(4, 23, 1280)                      # float32 windows: (batch, channels, samples)
with torch.no_grad():
    p_preictal = torch.softmax(model(x), dim=1)[:, 1]
print(model.learned_bands.bands())                # learned band edges in Hz
```

Run this from the repository folder. For weights trained with an ablation flag, build the model with `learned_bands=False` or `channel_graph=False`. For Siena, use `n_channels=27, sfreq=512, channels=SIENA_CHANNELS`. For Kaggle, use `sfreq=400`, leave out `channels`, and give the subject's channel count. If you write your own training loop, call `model.constrain()` after every optimizer step.

## Citation

If you use this code, please cite *EEG-based epileptic seizure prediction with patient-tailored spectral-spatial-temporal feature learning*.
