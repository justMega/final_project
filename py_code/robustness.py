"""Robustness tests, kept separate from the main test protocol.

    .venv/Scripts/python.exe robustness.py

Models: the DEPLOYED checkpoint of every config (the one on the FPGA; fpga_test.py measured 100 % CNN /
99.86 % SNN prediction agreement, so software results stand for the hardware).

Conditions:
  speed        user-C test recordings (b1+b2, 100 recordings), the drawing part (after the 1 s still
               lead-in) resampled in time by a factor: 0.6 = 40 % faster ... 1.5 = 50 % slower.
               Training augmentation covered 0.8-1.2. Short results are padded with the last frame
               (hand still), long ones keep their extra frames (more windows).
  orientation  user-C test recordings, gyro AND accel vectors rotated by a fixed angle about the sensor
               x, y or z axis (sensor held tilted / rotated). Training augmentation covered +-15 deg.
  execution    the freestyle blocks (*_free) of every user A-D, per user: gestures drawn freely
               (own size, speed and style), no idle recordings. Users A, B, D were in training
               (different recordings), C was not.
Transforms are applied to the RAW int16 data; FIR/IIR configs then see the bit-exact filter output
(apply_filters.py), exactly as in the hardware path. Windows 256 / hop 26, every window counted.

Writes results/comparison/robustness.csv and robustness.png.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from export_fpga import cnn_forward, snn_forward

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "filters"))
import apply_filters as af  # noqa: E402

RES = HERE / "results"
OUT = RES / "comparison"
REC = HERE / "recordings" / "raw"
WIN, HOP, PREROLL = 256, 26, 104
VARIANTS = ["raw_cnn", "fir_cnn", "iir_cnn", "raw_snn", "fir_snn", "iir_snn"]
SPEEDS = [0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5]
ANGLES = [0, 15, 30, 45, 60, 90]
COL = {"cnn": "#257de0", "snn": "#f47230"}
DASH = {"raw": "-", "fir": "--", "iir": ":"}
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


def load(keep):
    recs = []
    for folder in sorted(p for p in REC.iterdir() if p.is_dir() and keep(p.name)):
        for f in sorted(folder.glob("*.csv")):
            recs.append((folder.name, f.stem.split("_")[-1], af.read_raw(f)[3]))
    return recs


def stretch(x, k):
    """Resample the part after the still lead-in by factor k (k > 1 = slower drawing)."""
    head, body = x[:PREROLL], x[PREROLL:].astype(float)
    n = max(2, int(round(len(body) * k)))
    t_new = np.linspace(0, len(body) - 1, n)
    body = np.stack([np.interp(t_new, np.arange(len(body)), body[:, c]) for c in range(6)], 1)
    y = np.concatenate([head, np.rint(body).astype(np.int64)])
    if len(y) < len(x):
        y = np.concatenate([y, np.repeat(y[-1:], len(x) - len(y), 0)])
    return y


def rotate(x, axis, deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    R = {"x": [[1, 0, 0], [0, c, -s], [0, s, c]],
         "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
         "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis]
    R = np.asarray(R)
    y = np.concatenate([x[:, :3] @ R.T, x[:, 3:] @ R.T], 1)
    return np.clip(np.rint(y), -32768, 32767).astype(np.int64)


class Model:
    def __init__(self, variant, ckpt):
        self.filt, self.net = variant.split("_")
        self.ck = torch.load(HERE / "models" / "runs" / ckpt, map_location="cpu", weights_only=False)
        self.sd = {k: v.float() for k, v in self.ck["model_state"].items()}
        self.n2l = self.ck["name2label"]

    def accuracy(self, recs):
        X, Y = [], []
        for _, label, x in recs:
            if self.filt != "raw":
                x = af.FILTERS[self.filt](x)
            for s in range(0, len(x) - WIN + 1, HOP):
                X.append(x[s:s + WIN])
                Y.append(self.n2l[label])
        X = np.stack(X)
        xn = torch.tensor(((X - np.asarray(self.ck["mean"])) / np.asarray(self.ck["std"])).transpose(0, 2, 1),
                          dtype=torch.float32)
        with torch.no_grad():
            lg = torch.cat([(cnn_forward(self.sd, b) if self.net == "cnn" else snn_forward(self.sd, self.ck, b))
                            for b in torch.split(xn, 512)])
        return 100 * float((lg.argmax(1).numpy() == np.asarray(Y)).mean()), len(Y)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hw = pd.read_csv(RES / "fpga" / "summary_test.csv").set_index("variant")
    models = {v: Model(v, hw.loc[v, "checkpoint"]) for v in VARIANTS}
    test = load(lambda n: n.startswith("C_") and "free" not in n)
    free = load(lambda n: "free" in n)

    conds = [("speed", f"{k:g}", k, [(f, l, stretch(x, k)) for f, l, x in test]) for k in SPEEDS]
    conds += [("orientation", f"{ax}{d}", d, [(f, l, rotate(x, ax, d)) for f, l, x in test])
              for ax in "xyz" for d in ANGLES if d]
    conds.insert(len(SPEEDS), ("orientation", "0", 0, test))
    users = sorted({f[0] for f, _, _ in free})
    conds += [("execution", f"free_{u}", u, [r for r in free if r[0][0] == u]) for u in users]
    conds += [("execution", "free_all", "all", free)]

    rows = []
    for kind, name, val, recs in conds:
        for v, m in models.items():
            acc, n = m.accuracy(recs)
            rows.append({"test": kind, "condition": name, "value": val, "config": f"{m.net}_{m.filt}",
                         "windows": n, "accuracy": round(acc, 2)})
        print(f"{kind:11s} {name:8s} " + "  ".join(f"{r['config']} {r['accuracy']:5.1f}" for r in rows[-6:]), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "robustness.csv", index=False)
    plot(df)


def plot(df):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    sp = df[df.test == "speed"].astype({"value": float})
    ori = df[df.test == "orientation"].copy()
    ori["condition"] = ori.condition.astype(str)
    ori["value"] = ori.value.astype(float)
    ori["axis"] = ori.condition.str[0].where(ori.value != 0, "0")
    panels = [(axes[0], sp, "value", "time scale of the drawing (1 = as recorded)",
               "Drawing speed (trained 0.8-1.2)")]
    for ax, axis in zip(axes[1:], ["x", "z"]):
        d = ori[(ori.axis == axis) | (ori.value == 0)]
        panels.append((ax, d, "value", f"rotation about sensor {axis} axis (deg)",
                       f"Orientation, {axis} axis (trained +-15 deg)"))
    for ax, d, xcol, xlabel, title in panels:
        for cfg, g in d.groupby("config"):
            net, filt = cfg.split("_")
            g = g.sort_values(xcol)
            ax.plot(g[xcol].astype(float), g.accuracy, DASH[filt], color=COL[net], lw=2,
                    marker="o", ms=4, label=f"{net.upper()} {filt}")
        ax.axhline(20, color=INK2, lw=1, ls="--")
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel(xlabel, color=INK)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.yaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
        ax.set_ylim(0, 102)
    axes[0].axvspan(0.8, 1.2, color=GRID, alpha=0.6, lw=0)
    for ax in axes[1:]:
        ax.axvspan(0, 15, color=GRID, alpha=0.6, lw=0)
    axes[0].set_ylabel("test accuracy, user C (%)", color=INK)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.04))
    fig.text(0.5, 0.008, "grey band = range covered by training augmentation; dashed line = chance",
             ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(OUT / "robustness.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
