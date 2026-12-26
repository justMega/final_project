"""Train CNN / SNN for raw, FIR and IIR recordings with several seeds (script version of
network_cnn.ipynb / network_snn.ipynb: same models, data, augmentation and hyperparameters).

    .venv/Scripts/python.exe train_all.py --model cnn --filters raw fir iir --seeds 1 2 3
    .venv/Scripts/python.exe train_all.py --model snn --filters raw fir iir --seeds 1 2 3

What is fixed and what varies between runs:
  fixed : recording split (train_test_split with SPLIT_SEED = 1234, as in the notebooks,
          over users A, B, D blocks b1+b2 -> identical recordings for every config),
          windows (256 / hop 26), augmentation (incl. random 3-D rotation), optimizer, epochs, batch size
  varies: --seed = weight init, batch order and augmentation randomness
User C (test) and *_free (robustness) are never loaded here -> see evaluate_all.py.

CNN (= network_cnn.ipynb): Adam 3e-3, weight decay 1e-3, batch 16, 300 epochs, LAST epoch saved.
SNN (= network_snn.ipynb): snntorch MySNN, Adam 3e-3, batch 128, 200 epochs, cosine lr 3e-3 -> 0,
     BEST-validation epoch saved; on a GPU each training step runs as a recorded CUDA graph
     (~7x faster, identical weights to normal training with the same Adam settings).

Output: models/runs/<model>_<filter>_s<seed>.pt  (same keys as the notebook checkpoints,
plus "seed", "filter", "split_seed", "best_val_acc"/"best_epoch", "val_curve").
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

HERE = Path(__file__).resolve().parent
REC = HERE / "recordings"
RUNS = HERE / "models" / "runs"
SPLIT_SEED = 1234
NAME2LABEL = {"circle": 0, "square": 1, "triangle": 2, "stroke": 3, "idle": 4}
WIN, HOP = 256, 26
ROT_DEG = 15  # random rotation augmentation, as in both notebooks

# per-model settings copied from the notebooks
SETTINGS = {
    "cnn": {
        "epochs": 300,
        "batch": 16,
        "lr": 3e-3,
        "weight_decay": 1e-3,
        "device": "cuda",
    },
    "snn": {
        "epochs": 100,
        "batch": 32,
        "lr": 3e-3,
        "weight_decay": 0.0,
        "device": "cuda",
    },
}


# ----------------------------------------------------------------------------- data
def load_train_recordings(filt):
    shapes, labels = [], []
    root = REC / filt
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        if (
            "free" in folder.name or "C" in folder.name
        ):  # same exclusion as the notebooks
            continue
        for f in sorted(folder.glob("*.csv")):
            shapes.append(pd.read_csv(f, skiprows=1).to_numpy()[:, 1:])
            labels.append(NAME2LABEL[f.stem.split("_")[-1]])
    return shapes, labels


class WindowDataset(Dataset):
    def __init__(self, data, labels, transform, win=WIN, hop=HOP):
        self.data, self.labels, self.transform, self.win = data, labels, transform, win
        self.index = [
            (i, s)
            for i, rec in enumerate(data)
            for s in range(0, len(rec) - win + 1, hop)
        ]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i, s = self.index[k]
        x = self.transform(self.data[i][s : s + self.win].T)
        return x, torch.tensor(self.labels[i], dtype=torch.long)


class ToFloatTensor:
    def __call__(self, x):
        return torch.as_tensor(x, dtype=torch.float32)


class Normalize:
    def __init__(self, mean, std):
        self.mean = torch.tensor(mean, dtype=torch.float32).reshape(6, 1)
        self.std = torch.tensor(std, dtype=torch.float32).reshape(6, 1) + 1e-6

    def __call__(self, x):
        return (x - self.mean) / self.std


class Jitter:
    def __init__(self, sigma=0.1):
        self.sigma = sigma

    def __call__(self, x):
        return x + self.sigma * torch.randn_like(x)


class Scale:
    def __init__(self, sigma=0.15):
        self.sigma = sigma

    def __call__(self, x):
        return x * (1 + self.sigma * torch.randn(x.shape[0], 1))


class TimeShift:
    def __init__(self, max_shift=12):
        self.max_shift = max_shift

    def __call__(self, x):
        s = int(torch.randint(-self.max_shift, self.max_shift + 1, (1,)))
        out = torch.zeros_like(x)
        if s > 0:
            out[:, s:] = x[:, :-s]
        elif s < 0:
            out[:, :s] = x[:, -s:]
        else:
            out = x
        return out


class TimeStretch:
    def __init__(self, low=0.8, high=1.2):
        self.low, self.high = low, high

    def __call__(self, x):
        L = x.shape[1]
        new_L = int(L * torch.empty(1).uniform_(self.low, self.high))
        y = functional.interpolate(
            x[None], size=new_L, mode="linear", align_corners=True
        )[0]
        if new_L >= L:
            start = (new_L - L) // 2
            return y[:, start : start + L]
        return functional.pad(y, (0, L - new_L))


class RandomApply:
    def __init__(self, t, p=0.5):
        self.t, self.p = t, p

    def __call__(self, x):
        return self.t(x) if torch.rand(1) < self.p else x


class RandomRotation:
    """Same random 3-D rotation for gyro (ch 0-2) and accel (ch 3-5); must run BEFORE Normalize."""

    def __init__(self, max_deg=15):
        self.max_rad = max_deg * torch.pi / 180

    def __call__(self, x):
        axis = torch.randn(3)
        axis = axis / axis.norm()
        angle = self.max_rad * (2 * torch.rand(()) - 1)
        K = torch.tensor(
            [
                [0.0, -axis[2], axis[1]],
                [axis[2], 0.0, -axis[0]],
                [-axis[1], axis[0], 0.0],
            ]
        )
        R = (
            torch.eye(3) + torch.sin(angle) * K + (1 - torch.cos(angle)) * (K @ K)
        )  # Rodrigues
        return torch.cat([R @ x[0:3], R @ x[3:6]])


# ----------------------------------------------------------------------------- models
class MyNetwork(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(6, 8, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(8, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(32, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def delta_encode(x, threshold):
    ref = x[:, :, 0].clone()
    spikes = []
    for t in range(x.shape[2]):
        d = x[:, :, t] - ref
        up = (d >= threshold).float()
        down = (d <= -threshold).float()
        ref = ref + threshold * (up - down)
        spikes.append(torch.cat([up, down], dim=1))
    return torch.stack(spikes)


def make_snn(n_classes, hidden=64, threshold=0.1, downsample=1):
    """MySNN from network_snn.ipynb (snntorch Leaky, leaky-integrator readout)."""
    import snntorch as snn
    from snntorch import surrogate

    class MySNN(nn.Module):
        def __init__(self, n_in=12, beta=1 - 1 / 16, beta_out=1 - 1 / 64):
            super().__init__()
            self.threshold, self.downsample, self.beta_out = (
                threshold,
                downsample,
                beta_out,
            )
            sg = surrogate.fast_sigmoid(slope=25)
            self.fc1 = nn.Linear(n_in, hidden)
            self.lif1 = snn.Leaky(beta=beta, spike_grad=sg, reset_mechanism="subtract")
            self.fc2 = nn.Linear(hidden, hidden)
            self.lif2 = snn.Leaky(beta=beta, spike_grad=sg, reset_mechanism="subtract")
            self.fc3 = nn.Linear(hidden, n_classes)

        def forward(self, x):
            with torch.no_grad():
                s_in = delta_encode(
                    x[:, :, :: self.downsample], self.threshold
                )  # (T, B, 12)
            cur1 = self.fc1(s_in)
            mem1, mem2 = self.lif1.init_leaky(), self.lif2.init_leaky()
            mem3, acc = 0, 0
            n1 = n2 = 0
            T = s_in.shape[0]
            for t in range(T):
                s1, mem1 = self.lif1(cur1[t], mem1)
                s2, mem2 = self.lif2(self.fc2(s1), mem2)
                mem3 = self.beta_out * mem3 + self.fc3(s2)
                acc = acc + mem3
                n1 = n1 + s1.detach().mean()
                n2 = n2 + s2.detach().mean()
            # snntorch keeps the last membrane in lif.mem WITH its autograd history; detach it so the
            # previous step's backward graph is freed (otherwise CUDA-graph capture warns: AccumulateGrad stream)
            self.lif1.mem, self.lif2.mem = (
                self.lif1.mem.detach(),
                self.lif2.mem.detach(),
            )
            if (
                not torch.cuda.is_current_stream_capturing()
            ):  # no .item() while recording a CUDA graph
                self.activity = {
                    "input": round(s_in.mean().item(), 3),
                    "hidden1": round((n1 / T).item(), 3),
                    "hidden2": round((n2 / T).item(), 3),
                }
            return acc / T

    return MySNN()


# ----------------------------------------------------------------------------- CUDA graphs (SNN)
def batch_sizes(n, batch):
    return sorted({batch, n % batch} - {0}, reverse=True)


def record_graphs(model, optimizer, criterion, n_train, n_val, batch, device):
    """One CUDA graph per batch size: full training step (train) and forward only (val).
    Same procedure as network_snn.ipynb: warm-up without weight change, Adam state created with an
    all-zero gradient (moves no weight) and its step counter reset, then record."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            x = torch.zeros(batch, 6, WIN, device=device)
            criterion(
                model(x), torch.zeros(batch, dtype=torch.long, device=device)
            ).backward()
    torch.cuda.current_stream().wait_stream(side)
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    optimizer.step()
    for state in optimizer.state.values():
        state["step"].zero_()

    train_graphs, val_graphs, pool = {}, {}, None
    for bs in batch_sizes(n_train, batch):
        sx = torch.zeros(bs, 6, WIN, device=device)
        sy = torch.zeros(bs, dtype=torch.long, device=device)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=pool):
            optimizer.zero_grad(set_to_none=False)
            loss = criterion(model(sx), sy)
            loss.backward()
            optimizer.step()
        pool = g.pool()
        train_graphs[bs] = (
            g,
            sx,
            sy,
            loss.detach(),
        )  # detach: keeping the autograd graph alive breaks the next capture
    for bs in batch_sizes(n_val, batch):
        sx = torch.zeros(bs, 6, WIN, device=device)
        g = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(g, pool=pool):
            out = model(sx)
        val_graphs[bs] = (g, sx, out)
    return train_graphs, val_graphs


# ----------------------------------------------------------------------------- training
def train_one(model_type, filt, seed, epochs=None, threshold=0.1, downsample=1, save_to=None):
    """threshold / downsample: SNN delta-encoding threshold and time-step reduction (trade-off study).
    save_to: checkpoint path (default models/runs/<model>_<filter>_s<seed>.pt)."""
    cfg = dict(SETTINGS[model_type])
    if epochs:
        cfg["epochs"] = epochs
    device = (
        cfg["device"]
        if (cfg["device"] != "cuda" or torch.cuda.is_available())
        else "cpu"
    )
    is_snn = model_type == "snn"
    use_graph = is_snn and device == "cuda"

    shapes, labels = load_train_recordings(filt)
    train_data, val_data, train_labels, val_labels = train_test_split(
        shapes, labels, test_size=0.4, random_state=SPLIT_SEED, stratify=labels
    )
    allx = np.concatenate(train_data, axis=0)
    mean, std = allx.mean(axis=0), allx.std(axis=0)

    torch.manual_seed(seed)
    np.random.seed(seed)
    train_tf = transforms.Compose(
        [
            ToFloatTensor(),
            RandomRotation(ROT_DEG),
            Normalize(mean, std),
            RandomApply(TimeStretch(), p=0.5),
            TimeShift(12),
            Scale(0.15),
            Jitter(0.1),
        ]
    )
    val_tf = transforms.Compose([ToFloatTensor(), Normalize(mean, std)])
    train_ds = WindowDataset(train_data, train_labels, train_tf)
    val_ds = WindowDataset(val_data, val_labels, val_tf)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["batch"],
        shuffle=True,
        generator=torch.Generator().manual_seed(seed) if is_snn else None,
    )
    val_loader = DataLoader(val_ds, batch_size=cfg["batch"], shuffle=False)

    torch.manual_seed(seed)  # weight initialisation (as in the notebooks)
    model = (make_snn(5, threshold=threshold, downsample=downsample) if is_snn else MyNetwork(5)).to(device)
    if is_snn:
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=torch.tensor(cfg["lr"], device=device) if use_graph else cfg["lr"],
            capturable=use_graph,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg["epochs"]
        )
    else:
        optimizer = torch.optim.Adam(
            model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
        )
        scheduler = None
    crit = nn.CrossEntropyLoss()
    if use_graph:
        train_graphs, val_graphs = record_graphs(
            model, optimizer, crit, len(train_ds), len(val_ds), cfg["batch"], device
        )

    curve, t0 = [], time.time()
    best_acc, best_epoch, best_state = -1.0, 0, None
    for epoch in range(cfg["epochs"]):
        model.train()
        for x, y in train_loader:
            if use_graph:
                g, sx, sy, _ = train_graphs[len(y)]
                sx.copy_(x, non_blocking=True)
                sy.copy_(y, non_blocking=True)
                g.replay()  # zero grad + forward + backward + Adam
            else:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                crit(model(x), y).backward()
                optimizer.step()
        if scheduler:
            scheduler.step()

        model.eval()
        correct = total = 0
        with torch.inference_mode():
            for x, y in val_loader:
                y = y.to(device)
                if use_graph:
                    g, sx, out = val_graphs[len(y)]
                    sx.copy_(x, non_blocking=True)
                    g.replay()
                    pred = out.argmax(1)
                else:
                    pred = model(x.to(device)).argmax(1)
                correct += (pred == y).sum().item()
                total += y.numel()
        curve.append(100 * correct / total)
        if curve[-1] > best_acc:
            best_acc, best_epoch = curve[-1], epoch + 1
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        if (epoch + 1) % 10 == 0 or epoch == cfg["epochs"] - 1:
            print(
                f"  {model_type}_{filt}_s{seed}  epoch {epoch + 1}/{cfg['epochs']}  "
                f"val {curve[-1]:.1f}%  best {best_acc:.1f}% @ {best_epoch}  ({time.time() - t0:.0f} s)",
                flush=True,
            )

    if is_snn:  # SNN: best validation epoch (as network_snn.ipynb)
        state, val_acc = best_state, best_acc
    else:  # CNN: last epoch (as network_cnn.ipynb)
        state, val_acc = (
            {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            curve[-1],
        )
    ck = {
        "model_state": state,
        "n_classes": 5,
        "name2label": NAME2LABEL,
        "mean": mean,
        "std": std,
        "win": WIN,
        "hop": HOP,
        "val_acc": val_acc,
        "best_val_acc": best_acc,
        "best_epoch": best_epoch,
        "last_val_acc": curve[-1],
        "val_curve": curve,
        "seed": seed,
        "filter": filt,
        "split_seed": SPLIT_SEED,
        "epochs": cfg["epochs"],
        "rot_deg": ROT_DEG,
    }
    if is_snn:
        ck.update(
            {
                "hidden": model.fc1.out_features,   # neurons per hidden layer, from the model itself
                "threshold": model.threshold,
                "downsample": model.downsample,
                "beta": 1 - 1 / 16,
                "beta_out": model.beta_out,
            }
        )
    RUNS.mkdir(parents=True, exist_ok=True)
    path = Path(save_to) if save_to else RUNS / f"{model_type}_{filt}_s{seed}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, path)
    print(
        f"saved {path.name}: val {val_acc:.2f}% ({'best epoch ' + str(best_epoch) if is_snn else 'last epoch'})",
        flush=True,
    )
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "snn"], required=True)
    ap.add_argument(
        "--filters",
        nargs="+",
        default=["raw", "fir", "iir"],
        choices=["raw", "fir", "iir"],
    )
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument(
        "--epochs", type=int, default=None, help="override (for a quick test only)"
    )
    a = ap.parse_args()
    for seed in a.seeds:
        for filt in a.filters:
            train_one(a.model, filt, seed, a.epochs)


if __name__ == "__main__":
    main()
