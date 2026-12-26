"""Evaluate all six configurations {CNN, SNN} x {raw, FIR, IIR} on identical held-out data.

    .venv/Scripts/python.exe evaluate_all.py

Each model is evaluated on recordings filtered the SAME way it was trained
(recordings/raw | fir | iir), normalized with ITS OWN train mean/std from the checkpoint.

Data sets (same recordings for every configuration):
  test : user C, blocks b1 + b2   (user never seen in training -> new-user generalization)
  free : freestyle blocks *_free of all users (robustness only, kept separate)
Windows: 256 frames, hop 26 (as in training), every window counted, idle included.

Writes results/summary.csv (one row per config and set) and
results/<config>_<set>.txt (confusion matrix + per-class precision/recall).

    .venv/Scripts/python.exe evaluate_all.py --runs
evaluates every models/runs/<model>_<filter>_s<seed>.pt from train_all.py instead and writes
results/runs/runs.csv (one row per run) and results/runs/mean_std.csv (mean +- std over seeds).
SNN rows also report spike activity per window (input encoder, hidden 1, hidden 2).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from export_fpga import cnn_forward

HERE = Path(__file__).resolve().parent
REC = HERE / "recordings"
MODELS = HERE / "models"
OUT = HERE / "results"

CONFIGS = [  # (config name, model file, recordings folder)
    ("cnn_raw", "cnn.pt", "raw"), ("cnn_fir", "cnn_fir.pt", "fir"), ("cnn_iir", "cnn_iir.pt", "iir"),
    ("snn_raw", "snn.pt", "raw"), ("snn_fir", "snn_fir.pt", "fir"), ("snn_iir", "snn_iir.pt", "iir"),
]
SETS = {
    "test": lambda folder: folder.startswith("C_") and "free" not in folder,
    "free": lambda folder: "free" in folder,
}


def load_set(root, keep, name2label, win, hop):
    X, Y = [], []
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and keep(p.name)):
        for f in sorted(folder.glob("*.csv")):
            data = pd.read_csv(f, skiprows=1).to_numpy()[:, 1:].astype(np.float32)
            label = name2label[f.stem.split("_")[-1]]
            for s in range(0, len(data) - win + 1, hop):
                X.append(data[s:s + win].T)
                Y.append(label)
    return torch.tensor(np.stack(X)), np.array(Y)


def snn_forward_counts(sd, ck, xn):
    """Same as export_fpga.snn_forward, plus spike counts per window."""
    th, ds, beta, beta_out = ck["threshold"], ck["downsample"], ck["beta"], ck["beta_out"]
    x = xn[:, :, ::ds]
    ref = x[:, :, 0].clone()
    B = x.shape[0]
    mem1 = torch.zeros(B, sd["fc1.weight"].shape[0])
    mem2 = torch.zeros(B, sd["fc2.weight"].shape[0])
    mem3, acc = 0, 0
    n_in = n1 = n2 = torch.zeros(B)
    T = x.shape[2]
    for t in range(T):
        d = x[:, :, t] - ref
        up, down = (d >= th).float(), (d <= -th).float()
        ref = ref + th * (up - down)
        s_in = torch.cat([up, down], 1)
        cur1 = F.linear(s_in, sd["fc1.weight"], sd["fc1.bias"])
        r1 = (mem1 > 1).float(); mem1 = beta * mem1 + cur1 - r1; s1 = (mem1 > 1).float()
        cur2 = F.linear(s1, sd["fc2.weight"], sd["fc2.bias"])
        r2 = (mem2 > 1).float(); mem2 = beta * mem2 + cur2 - r2; s2 = (mem2 > 1).float()
        mem3 = beta_out * mem3 + F.linear(s2, sd["fc3.weight"], sd["fc3.bias"])
        acc = acc + mem3
        n_in = n_in + s_in.sum(1); n1 = n1 + s1.sum(1); n2 = n2 + s2.sum(1)
    return acc / T, (n_in, n1, n2)


def cm_has(y, k):
    """Classes that occur in the true labels (macro averages only over those)."""
    return np.bincount(y, minlength=k) > 0


def report(name, y, pred, classes):
    k = len(classes)
    cm = np.zeros((k, k), int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    with np.errstate(invalid="ignore", divide="ignore"):   # class absent -> NaN (e.g. no idle in freestyle)
        prec = cm.diagonal() / cm.sum(0)
        rec = cm.diagonal() / cm.sum(1)
    lines = [name, "", "confusion matrix (rows = true, cols = predicted)",
             "          " + " ".join(f"{c[:8]:>8}" for c in classes)]
    lines += [f"{classes[i][:8]:>8}  " + " ".join(f"{v:8d}" for v in cm[i]) for i in range(k)]
    lines += ["", f"{'class':>8}  precision  recall"]
    lines += [f"{classes[i][:8]:>8}  {100 * prec[i]:8.1f}  {100 * rec[i]:6.1f}" for i in range(k)]
    return "\n".join(lines) + "\n", prec, rec


_DATA = {}


def get_set(folder, set_name, ck):
    key = (folder, set_name)
    if key not in _DATA:
        _DATA[key] = load_set(REC / folder, SETS[set_name], ck["name2label"], ck["win"], ck["hop"])
    return _DATA[key]


def evaluate(cfg, ck_path, folder, out_dir, tag):
    """All sets for one checkpoint -> list of result rows; writes <tag>_<set>.txt."""
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    sd = {k: v.float().cpu() for k, v in ck["model_state"].items()}
    classes = sorted(ck["name2label"], key=ck["name2label"].get)
    mean = torch.tensor(np.asarray(ck["mean"]), dtype=torch.float32)[None, :, None]
    std = torch.tensor(np.asarray(ck["std"]), dtype=torch.float32)[None, :, None]
    rows = []
    for set_name in SETS:
        X, y = get_set(folder, set_name, ck)
        xn = (X - mean) / std
        row = {"config": cfg, "seed": ck.get("seed", "nb"), "set": set_name, "windows": len(y),
               "val_acc": round(ck["val_acc"], 2)}
        with torch.inference_mode():
            if cfg.startswith("cnn"):
                logits = cnn_forward(sd, xn)
            else:
                parts = [snn_forward_counts(sd, ck, xn[i:i + 256]) for i in range(0, len(xn), 256)]
                logits = torch.cat([p[0] for p in parts])
                for j, key in enumerate(["spikes_in", "spikes_h1", "spikes_h2"]):
                    row[key] = round(float(torch.cat([p[1][j] for p in parts]).mean()), 1)
        pred = logits.argmax(1).numpy()
        text, prec, rec = report(f"{tag} on {set_name} ({folder} recordings, {len(y)} windows)", y, pred, classes)
        (out_dir / f"{tag}_{set_name}.txt").write_text(text)
        row["accuracy"] = round(100 * float((pred == y).mean()), 2)
        row["macro_precision"] = round(100 * float(np.nanmean(prec[cm_has(y, len(classes))])), 2)
        row["macro_recall"] = round(100 * float(np.nanmean(rec)), 2)
        row["idle_recall"] = round(100 * float(rec[ck["name2label"]["idle"]]), 2)
        rows.append(row)
        print(f"{tag:14s} {set_name:4s}  acc {row['accuracy']:6.2f}%  ({len(y)} windows)", flush=True)
    return rows


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", action="store_true",
                    help="evaluate models/runs/*.pt (train_all.py seeds) and report mean +- std")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    if not a.runs:                                   # the six notebook checkpoints
        rows = []
        for cfg, model_file, folder in CONFIGS:
            rows += evaluate(cfg, MODELS / model_file, folder, OUT, cfg)
        df = pd.DataFrame(rows)
        df.to_csv(OUT / "summary.csv", index=False)
        print()
        print(df.to_string(index=False))
        return

    out = OUT / "runs"
    out.mkdir(exist_ok=True)
    rows = []
    for path in sorted((MODELS / "runs").glob("*_s*.pt")):
        model, folder, _ = path.stem.split("_")      # e.g. cnn_fir_s2
        rows += evaluate(f"{model}_{folder}", path, folder, out, path.stem)
    df = pd.DataFrame(rows)
    df.to_csv(out / "runs.csv", index=False)

    metrics = [c for c in ["val_acc", "accuracy", "macro_precision", "macro_recall", "idle_recall",
                           "spikes_in", "spikes_h1", "spikes_h2"] if c in df]
    g = df.groupby(["set", "config"])[metrics]
    agg = g.mean().round(2).astype(str) + " +- " + g.std(ddof=1).round(2).astype(str)
    agg.insert(0, "runs", g.size())
    agg.to_csv(out / "mean_std.csv")
    print()
    print(agg.to_string())


if __name__ == "__main__":
    main()
