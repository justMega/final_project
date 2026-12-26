"""SNN spike activity + trade-off study (used by network_snn.ipynb, section "Spike activity + trade-off").

Trade-off: delta-encoding threshold vs validation accuracy and inference cost.
  - threshold sweep (256 time steps, no downsampling): 0.05, 0.1, 0.2, 0.4, 0.8 (in std units of the normalized signal)
Every setting is trained with the same protocol as the deployed SNNs (train_all.train_one: same split,
augmentation, optimizer, 100 epochs, best-validation epoch) for seeds 1-3. The baseline (threshold 0.1)
re-uses models/runs/snn_<filter>_s<seed>.pt. Selection uses VALIDATION data only; the test set (user C)
is only used for the activity of the deployed models.

    .venv/Scripts/python.exe snn_tradeoff.py            # trains what is missing, then evaluates
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision import transforms

import train_all as ta

HERE = Path(__file__).resolve().parent
STUDY_DIR = HERE / "models" / "tradeoff"
RESULT_CSV = HERE / "results" / "snn_tradeoff.csv"

THRESHOLDS = [0.05, 0.1, 0.2, 0.4, 0.8]
DOWNSAMPLES = [1]          # time steps are not varied (always 256)
SEEDS = [1, 2, 3]
BASE_THRESHOLD, BASE_DOWNSAMPLE = 0.1, 1

N_IN, HIDDEN, N_CLASSES = 12, 64, 5
# measured HLS kernel: 1 378 084 cycles for 256 time steps at 100 MHz; the kernel is NOT event-driven
# (it loops over every input of every neuron each step), so its time depends only on the time steps.
CYCLES_PER_STEP = 1378084 / 256
CLOCK_HZ = 100e6
DENSE_OPS_PER_STEP = N_IN * HIDDEN + HIDDEN * HIDDEN + HIDDEN * N_CLASSES   # weights touched per step

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def settings():
    """All (threshold, downsample) pairs of the study (baseline once)."""
    pairs = [(th, BASE_DOWNSAMPLE) for th in THRESHOLDS]
    pairs += [(BASE_THRESHOLD, ds) for ds in DOWNSAMPLES if ds != BASE_DOWNSAMPLE]
    return pairs


def ckpt_path(filt, th, ds, seed):
    if (th, ds) == (BASE_THRESHOLD, BASE_DOWNSAMPLE):
        return ta.RUNS / f"snn_{filt}_s{seed}.pt"          # the normal training run
    return STUDY_DIR / f"snn_{filt}_th{th}_ds{ds}_s{seed}.pt"


def train_missing(filt="raw"):
    for th, ds in settings():
        for seed in SEEDS:
            p = ckpt_path(filt, th, ds, seed)
            if not p.exists():
                print(f"training threshold {th}, downsample {ds}, seed {seed}", flush=True)
                ta.train_one("snn", filt, seed, threshold=th, downsample=ds, save_to=p)


# ----------------------------------------------------------------------------- evaluation
def load_model(path):
    ck = torch.load(path, weights_only=False, map_location="cpu")
    m = ta.make_snn(5, hidden=ck["hidden"], threshold=ck["threshold"], downsample=ck["downsample"])
    m.load_state_dict(ck["model_state"])
    return m.to(DEVICE).eval(), ck


def _loader(recs, labels, ck, batch=256):
    tf = transforms.Compose([ta.ToFloatTensor(), ta.Normalize(ck["mean"], ck["std"])])
    return DataLoader(ta.WindowDataset(recs, labels, tf), batch_size=batch, shuffle=False)


def val_loader(filt, ck):
    """Validation windows: the same recording split as training (SPLIT_SEED)."""
    shapes, labels = ta.load_train_recordings(filt)
    _, val_x, _, val_y = train_test_split(shapes, labels, test_size=0.4,
                                          random_state=ta.SPLIT_SEED, stratify=labels)
    return _loader(val_x, val_y, ck)


def test_loader(filt, ck):
    """Test windows: user C, blocks b1/b2 (never used for training or selection)."""
    recs, labels = [], []
    for folder in sorted(p for p in (ta.REC / filt).iterdir() if p.is_dir()):
        if "C" in folder.name and "free" not in folder.name:
            for f in sorted(folder.glob("*.csv")):
                recs.append(pd.read_csv(f, skiprows=1).to_numpy()[:, 1:])
                labels.append(ta.NAME2LABEL[f.stem.split("_")[-1]])
    return _loader(recs, labels, ck)


@torch.inference_mode()
def run_with_spikes(model, x):
    """Same computation as MySNN.forward, but also returns the spike tensors.
    Returns logits (B, 5), s_in (T, B, 12), s1 (T, B, 64), s2 (T, B, 64)."""
    s_in = ta.delta_encode(x[:, :, ::model.downsample], model.threshold)
    cur1 = model.fc1(s_in)
    mem1, mem2 = model.lif1.init_leaky(), model.lif2.init_leaky()
    mem3, acc = 0, 0
    s1_all, s2_all = [], []
    for t in range(s_in.shape[0]):
        s1, mem1 = model.lif1(cur1[t], mem1)
        s2, mem2 = model.lif2(model.fc2(s1), mem2)
        mem3 = model.beta_out * mem3 + model.fc3(s2)
        acc = acc + mem3
        s1_all.append(s1)
        s2_all.append(s2)
    return acc / s_in.shape[0], s_in, torch.stack(s1_all), torch.stack(s2_all)


def window_stats(model, loader):
    """Per-window table: label, pred, spikes per layer (whole window), time steps."""
    rows = []
    for x, y in loader:
        logits, s_in, s1, s2 = run_with_spikes(model, x.to(DEVICE))
        n_in, n1, n2 = (s.sum(dim=(0, 2)).cpu().numpy() for s in (s_in, s1, s2))
        for i in range(len(y)):
            rows.append({"label": int(y[i]), "pred": int(logits[i].argmax()),
                         "spikes_in": n_in[i], "spikes_h1": n1[i], "spikes_h2": n2[i],
                         "T": s_in.shape[0]})
    return pd.DataFrame(rows)


def summarize(df):
    """Accuracy, spike rates (spikes per neuron per time step) and cost per window."""
    T = df["T"].iloc[0]
    syn_ops = df.spikes_in * HIDDEN + df.spikes_h1 * HIDDEN + df.spikes_h2 * N_CLASSES
    return {
        "acc_%": 100 * (df.label == df.pred).mean(),
        "T": T,
        "rate_in": df.spikes_in.mean() / (T * N_IN),
        "rate_h1": df.spikes_h1.mean() / (T * HIDDEN),
        "rate_h2": df.spikes_h2.mean() / (T * HIDDEN),
        "spikes_per_window": (df.spikes_in + df.spikes_h1 + df.spikes_h2).mean(),
        "syn_ops_per_window": syn_ops.mean(),                 # event-driven cost (weights added)
        "dense_ops_per_window": T * DENSE_OPS_PER_STEP,       # what our HLS kernel does
        "fpga_latency_ms": T * CYCLES_PER_STEP / CLOCK_HZ * 1e3,
    }


def evaluate_study(filt="raw"):
    rows = []
    for th, ds in settings():
        for seed in SEEDS:
            p = ckpt_path(filt, th, ds, seed)
            model, ck = load_model(p)
            s = summarize(window_stats(model, val_loader(filt, ck)))
            rows.append({"filter": filt, "threshold": th, "downsample": ds, "seed": seed, **s})
            print(f"th {th:<5} ds {ds}  seed {seed}  val {s['acc_%']:.1f}%  in-rate {s['rate_in']:.3f}"
                  f"  h1 {s['rate_h1']:.3f}  h2 {s['rate_h2']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    RESULT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULT_CSV, index=False)
    return df


if __name__ == "__main__":
    train_missing("raw")
    evaluate_study("raw")
    print(f"written {RESULT_CSV}")
