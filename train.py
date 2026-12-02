"""PSPNet: patient-specific seizure prediction with spectral-spatial-temporal feature learning.

Model, training and evaluation in one file. Example:

    python train.py --dataset chbmit --data_root /data/chbmit_5s --device cuda:0
"""
import argparse
import csv
import json
import math
import os
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from dataset import DATASETS, find_files, leave_one_seizure_out, natural_key, split_seed

# PyTorch notes that the even-length (1, 16) convolution with padding="same" pads a copy of its input.
warnings.filterwarnings("ignore", message="Using padding='same' with even kernel lengths")


# ----------------------------------------------------------------------------- model

class SincConv(nn.Module):
    """Band-pass sinc filters (SincNet) applied to every EEG channel.

    (batch, 1, channels, samples) -> (batch, n_bands, channels, samples).
    The cut-off frequencies are stored in units of 1/scale Hz so they move faster
    than other weights at the same learning rate. constrain() keeps
    0 <= low <= high - min_band_hz and high <= sfreq / 2.
    """

    def __init__(self, low_hz, band_hz, sfreq, kernel_size, trainable=True, min_band_hz=4.0, scale=0.01):
        super().__init__()
        self.kernel_size = kernel_size + (kernel_size % 2 == 0)  # odd length -> symmetric filter
        self.sfreq = float(sfreq)
        self.min_band_hz = float(min_band_hz)
        self.scale = scale
        low = torch.tensor(low_hz, dtype=torch.float32).unsqueeze(1)
        high = low + torch.tensor(band_hz, dtype=torch.float32).unsqueeze(1)
        if trainable:
            self.low = nn.Parameter(low * scale)
            self.high = nn.Parameter(high * scale)
        else:
            self.register_buffer("low", low * scale)
            self.register_buffer("high", high * scale)
        half = self.kernel_size // 2
        window = torch.hamming_window(self.kernel_size, periodic=False)[:half]
        t = torch.arange(-half, 0, dtype=torch.float32).view(1, -1) / self.sfreq  # seconds
        self.register_buffer("window", window, persistent=False)
        self.register_buffer("t", t, persistent=False)

    def edges(self):
        """Lower and upper cut-off frequencies in Hz, shape (n_bands, 1)."""
        return self.low / self.scale, self.high / self.scale

    def bands(self):
        low, high = self.edges()
        return [(round(float(lo), 2), round(float(hi), 2)) for lo, hi in zip(low.flatten(), high.flatten())]

    def forward(self, x):
        low, high = self.edges()
        # Left half of the ideal band-pass impulse response, Hamming-windowed.
        left = (torch.sin(2 * math.pi * high * self.t) - torch.sin(2 * math.pi * low * self.t)) / (math.pi * self.t)
        left = left * self.window
        center = 2 * (high - low)
        kernel = torch.cat([left, center, left.flip(1)], dim=1) / center  # center tap = 1
        return F.conv2d(x, kernel.view(-1, 1, 1, self.kernel_size), padding="same")

    @torch.no_grad()
    def constrain(self):
        s, width = self.scale, self.min_band_hz * self.scale
        nyquist = self.sfreq / 2 * s
        low, high = self.low.clamp(0.0, nyquist - width), self.high.clamp(width, nyquist)
        # A band narrower than the minimum is widened around its centre, so it can still move.
        mid = ((low + high) / 2).clamp(width / 2, nyquist - width / 2)
        narrow = high - low < width
        self.low.copy_(torch.where(narrow, mid - width / 2, low))
        self.high.copy_(torch.where(narrow, mid + width / 2, high))


class TCNBlock(nn.Module):
    """Residual causal temporal convolutions with dilations 1, 2, ..., 2**(depth - 1)."""

    def __init__(self, channels, depth=2, kernel_size=4, dropout=0.3):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(depth):
            pad = (kernel_size - 1) * 2 ** i
            self.layers.append(nn.Sequential(
                nn.ConstantPad1d((pad, 0), 0.0),
                nn.Conv1d(channels, channels, kernel_size, dilation=2 ** i),
                nn.BatchNorm1d(channels), nn.ELU(), nn.Dropout(dropout),
                nn.ConstantPad1d((pad, 0), 0.0),
                nn.Conv1d(channels, channels, kernel_size, dilation=2 ** i),
                nn.BatchNorm1d(channels), nn.ELU(), nn.Dropout(dropout),
            ))
        self.activation = nn.ELU()

    def forward(self, x):  # (batch, channels, steps)
        for layer in self.layers:
            x = self.activation(x + layer(x))
        return x


def build_channel_graph(channels):
    """Initial adjacency matrix from electrode positions of the standard 10-20 template.

    A bipolar channel "X-Y" is placed at the midpoint of electrodes X and Y. Edge
    weight = 1 / distance; weights below the matrix mean are dropped; each self-loop
    (and each pair of channels at the same position) gets the mean of its row; then
    the matrix is normalised as D^-1/2 A D^-1/2. A channel that repeats an earlier
    one in reverse (P7-T7 after T7-P7) carries the negated signal, so its row and
    column change sign and the two channels add up instead of cancelling.
    """
    import mne

    template = mne.channels.make_standard_montage("standard_1020").get_positions()["ch_pos"]
    template = {name.upper(): xyz for name, xyz in template.items()}
    pairs = [ch.upper().split("-") for ch in channels]
    xyz = np.array([np.mean([template[e] for e in pair], axis=0) for pair in pairs])
    dist = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    same = dist < 1e-9
    adj = np.where(same, 0.0, 1.0 / np.where(same, 1.0, dist))
    adj[adj < adj.mean()] = 0.0
    adj = np.where(same, adj.mean(axis=1, keepdims=True), adj)
    d = 1.0 / np.sqrt(adj.sum(axis=1))
    adj = d[:, None] * adj * d[None, :]
    sign = np.array([-1.0 if len(p) == 2 and p[::-1] in pairs[:i] else 1.0 for i, p in enumerate(pairs)])
    return (sign[:, None] * adj * sign[None, :]).astype(np.float32)


class PSPNet(nn.Module):
    """Spectral -> spatial -> temporal network, trained separately for each patient.

    Spectral: fixed sinc filters at 0-4, 4-8, 8-16, 16-32 and 32-64 Hz, plus eight
        learnable sinc filters whose band edges adapt to the patient.
    Spatial: channels are mixed by a learnable adjacency matrix (initialised from
        electrode distances, or the identity when positions are unknown), then one
        depthwise spatial convolution per band.
    Temporal: a temporal convolution, then five shifted views of the feature
        sequence, each passed through multi-head self-attention and a TCN; the last
        step of every view is concatenated and classified as interictal (0) or
        preictal (1).

    Input: (batch, channels, samples) or (batch, 1, channels, samples), float32.
    Output: logits of shape (batch, 2).
    """

    STANDARD_BANDS = ([0, 4, 8, 16, 32], [4, 4, 8, 16, 32])  # low edge, width (Hz)
    LEARNED_BANDS = ([0, 8, 16, 24, 32, 40, 48, 56], [8] * 8)  # initial low edge, width (Hz)

    def __init__(self, n_channels, sfreq, channels=None, learned_bands=True, channel_graph=True,
                 n_features=64, n_views=5, depth_multiplier=3, dropout=0.3):
        super().__init__()
        if channels is not None and len(channels) != n_channels:
            raise ValueError(f"{len(channels)} channel names for {n_channels} channels")
        if sfreq < 128:
            raise ValueError("sfreq must be at least 128 Hz (the fixed bands reach 64 Hz)")
        kernel_size = int(sfreq) // 2  # 0.5-s filters
        self.fixed_bands = SincConv(*self.STANDARD_BANDS, sfreq, kernel_size, trainable=False)
        self.fixed_norm = nn.BatchNorm2d(5)
        n_bands = 5
        self.learned_bands = None
        if learned_bands:
            self.learned_bands = SincConv(*self.LEARNED_BANDS, sfreq, kernel_size, trainable=True)
            self.learned_norm = nn.BatchNorm2d(8)
            n_bands += 8
        self.adjacency = None
        if channel_graph:
            init = build_channel_graph(channels) if channels else np.eye(n_channels, dtype=np.float32)
            self.adjacency = nn.Parameter(torch.from_numpy(init))

        mid = n_bands * depth_multiplier
        self.spatial_conv = nn.Conv2d(n_bands, mid, (n_channels, 1), groups=n_bands)
        self.spatial = nn.Sequential(nn.BatchNorm2d(mid), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(dropout))
        self.temporal = nn.Sequential(
            nn.Conv2d(mid, n_features, (1, 16), padding="same"), nn.BatchNorm2d(n_features),
            nn.ELU(), nn.AvgPool2d((1, 7)), nn.Dropout(dropout),
        )
        self.n_views = n_views
        self.norms = nn.ModuleList([nn.LayerNorm(n_features, eps=1e-6) for _ in range(n_views)])
        self.attentions = nn.ModuleList([
            nn.MultiheadAttention(n_features, num_heads=2, dropout=0.5, batch_first=True)
            for _ in range(n_views)
        ])
        self.tcns = nn.ModuleList([TCNBlock(n_features, dropout=dropout) for _ in range(n_views)])
        self.classifier = nn.Linear(n_features * n_views, 2)
        self.constrain()

    @torch.no_grad()
    def constrain(self):
        """Max-norm limits and band-edge limits; call after every optimizer step."""
        w = self.spatial_conv.weight
        w.copy_(torch.renorm(w, p=2, dim=0, maxnorm=1.0))
        w = self.classifier.weight
        w.copy_(torch.renorm(w, p=2, dim=0, maxnorm=0.25))
        if self.learned_bands is not None:
            self.learned_bands.constrain()

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        n_samples = x.shape[-1]
        bands = [self.fixed_norm(self.fixed_bands(x))]
        if self.learned_bands is not None:
            bands.insert(0, self.learned_norm(self.learned_bands(x)))
        x = torch.cat(bands, dim=1)  # (batch, bands, channels, samples)
        if self.adjacency is not None:
            x = torch.matmul(self.adjacency, x)
        x = self.spatial(self.spatial_conv(x))  # (batch, mid, 1, samples / 8)
        x = self.temporal(x).squeeze(2)  # (batch, features, steps)
        width = x.shape[-1] - self.n_views + 1
        if width < 1:
            raise ValueError(f"windows of {n_samples} samples are too short; "
                             f"at least {56 * self.n_views} are needed")
        features = []
        for i in range(self.n_views):
            h = self.norms[i](x[:, :, i:i + width].transpose(1, 2))  # (batch, width, features)
            h, _ = self.attentions[i](h, h, h)
            h = self.tcns[i](h.transpose(1, 2))  # (batch, features, width)
            features.append(h[:, :, -1])
        return self.classifier(torch.cat(features, dim=1))


# -------------------------------------------------------------------------- training

def train(model, x, y, args, seed):
    generator = torch.Generator().manual_seed(seed)
    drop_last = len(x) % args.batch_size == 1  # a leftover batch of one can break BatchNorm on short windows
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=args.batch_size,
                        shuffle=True, drop_last=drop_last, generator=generator)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=args.gamma)
    criterion = nn.CrossEntropyLoss()
    log_every = max(1, args.epochs // 10)
    model.train()
    for epoch in range(1, args.epochs + 1):
        total, correct, seen = 0.0, 0, 0
        for xb, yb in loader:
            xb, yb = xb.to(args.device), yb.to(args.device)
            logits = model(xb)
            loss = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            model.constrain()
            total += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            seen += len(yb)
        scheduler.step()
        if epoch % log_every == 0 or epoch == args.epochs:
            seen = max(seen, 1)
            print(f"    epoch {epoch:4d}/{args.epochs}  loss {total / seen:.4f}  acc {correct / seen:.4f}")


@torch.no_grad()
def predict(model, x, device, batch_size=512):
    """Preictal log-odds (logit difference) per window; > 0 means preictal probability > 0.5."""
    model.eval()
    scores = []
    for i in range(0, len(x), batch_size):
        logits = model(torch.from_numpy(x[i:i + batch_size]).to(device))
        scores.append((logits[:, 1] - logits[:, 0]).cpu())
    return torch.cat(scores).numpy()


METRICS = ["accuracy", "sensitivity", "specificity", "precision", "f1", "auc"]
RESULT_COLUMNS = ["patient", "seizure", "n_train", "n_test_preictal", "n_test_interictal"] + METRICS
# Options that must match when a run folder is reused (e.g. to add patients or resume).
SETTINGS = ["dataset", "data_root", "epochs", "batch_size", "lr", "weight_decay", "gamma", "guard",
            "no_learned_bands", "no_channel_graph", "seed"]


def evaluate(y, score):
    """Window-level metrics, preictal = positive class, threshold 0.5 on the preictal probability."""
    pred = (score > 0).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return {
        "accuracy": (tp + tn) / len(y),
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "f1": f1_score(y, pred, zero_division=0),
        "auc": roc_auc_score(y, score),
    }


def write_csv(path, header, rows):
    """Write through a temporary file, so another job never reads a half-written file."""
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    os.replace(tmp, path)


def collect(run_dir):
    """Rebuild results.csv and summary.csv from the per-patient results in the run folder."""
    rows, summary = [], []
    for patient in sorted(os.listdir(run_dir), key=natural_key):
        path = os.path.join(run_dir, patient, "results.csv")
        if not os.path.isfile(path):
            continue
        with open(path, newline="") as f:
            patient_rows = list(csv.reader(f))[1:]
        if any(len(r) != len(RESULT_COLUMNS) for r in patient_rows):
            raise ValueError(f"{path} has malformed rows")
        if patient_rows:
            rows += patient_rows
            values = np.array([[float(v) for v in r[len(RESULT_COLUMNS) - len(METRICS):]] for r in patient_rows])
            summary.append([patient, len(patient_rows)] + list(values.mean(axis=0)))
    write_csv(os.path.join(run_dir, "results.csv"), RESULT_COLUMNS, rows)
    if summary:
        overall = np.mean([r[2:] for r in summary], axis=0)
        n_seizures = sum(r[1] for r in summary)
        write_csv(os.path.join(run_dir, "summary.csv"), ["patient", "n_seizures"] + METRICS,
                  summary + [["mean", n_seizures] + list(overall)])
        return len(summary), overall
    return 0, None


def main():
    parser = argparse.ArgumentParser(description="Train and test PSPNet with leave-one-seizure-out splits.")
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--data_root", required=True, help="folder with the preprocessed windows")
    parser.add_argument("--patients", nargs="+", help="patient IDs (default: all patients of the dataset)")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=2e-5)
    parser.add_argument("--gamma", type=float, default=0.998, help="learning-rate decay per epoch")
    parser.add_argument("--guard", type=int, default=2,
                        help="interictal windows kept out of training on each side of the test block")
    parser.add_argument("--no_learned_bands", action="store_true", help="ablation: fixed bands only")
    parser.add_argument("--no_channel_graph", action="store_true", help="ablation: no adjacency mixing")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="default: cuda if available, else cpu")
    parser.add_argument("--out", default="runs", help="parent folder of the run folder")
    args = parser.parse_args()
    if args.guard < 0:
        parser.error("--guard must be >= 0")
    args.data_root = os.path.abspath(args.data_root)

    cfg = DATASETS[args.dataset]
    variant = "full"
    if args.no_learned_bands or args.no_channel_graph:
        variant = "-".join(n for n, off in (("no-learned-bands", args.no_learned_bands),
                                            ("no-channel-graph", args.no_channel_graph)) if off)
    run_dir = os.path.join(args.out, f"{args.dataset}_{variant}_seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)
    args_path = os.path.join(run_dir, "args.json")
    try:
        with open(args_path, "x") as f:  # the first run in this folder records its options
            json.dump(vars(args), f, indent=2)
    except FileExistsError:
        with open(args_path) as f:
            previous = json.load(f)
        changed = [k for k in SETTINGS if previous.get(k) != vars(args)[k]]
        if changed:
            parser.error(f"{run_dir} holds a run with a different {', '.join(changed)}; use another --out")
    torch.backends.cudnn.benchmark = False

    for patient in args.patients or cfg["patients"]:
        print(f"== {patient}")
        rows = []
        n_pre = len(find_files(args.data_root, cfg["preictal"], patient))
        n_inter = len(find_files(args.data_root, cfg["interictal"], patient))
        if n_pre < 2 or n_inter == 0:
            print(f"  skipped: found {n_pre} preictal and {n_inter} interictal files "
                  f"(at least 2 and 1 are needed)")
            splits = []
        else:
            splits = leave_one_seizure_out(args.data_root, args.dataset, patient, guard=args.guard, seed=args.seed)
        for k, name, (x_train, y_train), (x_test, y_test), index in splits:
            seed = split_seed(args.seed, patient, k)
            torch.manual_seed(seed)
            model = PSPNet(n_channels=x_train.shape[1], sfreq=cfg["sfreq"], channels=cfg["channels"],
                           learned_bands=not args.no_learned_bands,
                           channel_graph=not args.no_channel_graph).to(args.device)
            print(f"  [{name}] train {len(y_train)} ({int(y_train.sum())} preictal), "
                  f"test {len(y_test)} ({int(y_test.sum())} preictal)")
            train(model, x_train, y_train, args, seed)
            scores = evaluate(y_test, predict(model, x_test, args.device))  # the test set is used only here
            print("  " + "  ".join(f"{m} {scores[m]:.4f}" for m in METRICS))

            os.makedirs(os.path.join(run_dir, patient), exist_ok=True)
            torch.save(model.state_dict(), os.path.join(run_dir, patient, f"{name}.pt"))
            np.savez(os.path.join(run_dir, patient, f"{name}_interictal_index.npz"), **index)
            rows.append([patient, name, len(y_train), int(y_test.sum()), int(len(y_test) - y_test.sum())]
                        + [scores[m] for m in METRICS])
        patient_csv = os.path.join(run_dir, patient, "results.csv")
        if rows:
            write_csv(patient_csv, RESULT_COLUMNS, rows)
        elif os.path.exists(patient_csv):
            os.remove(patient_csv)  # results of an earlier run that no longer applies
            print(f"  removed the earlier results of {patient}")
        collect(run_dir)

    n_patients, overall = collect(run_dir)
    if n_patients:
        print(f"== mean over {n_patients} patient{'s' if n_patients > 1 else ''} in {run_dir}: "
              + "  ".join(f"{m} {v:.4f}" for m, v in zip(METRICS, overall)))
    else:
        print("== no patient was trained; check --data_root and --patients")


if __name__ == "__main__":
    main()
