"""Extra figures for the 15-minute video (docs/video/figures).

Runs no models. Reads the recordings, the bit-exact filter models and the existing results
(results/comparison, results/snn_tradeoff.csv, results/fpga_live, vivado_live/reports).
Also copies the four figures made by compare_models.py into the same folder.

    python make_video_figures.py
"""
import re
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "filters"))
import apply_filters as af  # noqa: E402
import filter_analysis as fa  # noqa: E402

OUT = HERE.parent / "docs" / "video" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
RES = HERE / "results"
FS = 98.23                      # measured IMU rate (nominal 104 Hz)
CLASSES = ["circle", "square", "triangle", "stroke", "idle"]
C_RAW, C_FIR, C_IIR = "#7f7f7f", "#1f77b4", "#d62728"
C_CNN, C_SNN = "#1f77b4", "#ff7f0e"

plt.rcParams.update({"figure.dpi": 150, "font.size": 12, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- 1. dataset
def fig_dataset():
    man = pd.read_csv(HERE / "recordings" / "manifest.csv")
    man = man[man["split"] != "freestyle"]
    man["set"] = np.where(man["user"] == "C", "test (user C)", "train+val (A, B, D)")
    counts = man.groupby(["label", "set"]).size().unstack(fill_value=0).reindex(CLASSES)
    fig, ax = plt.subplots(figsize=(8, 4))
    counts.plot.bar(ax=ax, color=["#2ca02c", "#9467bd"], rot=0)
    ax.set_ylabel("recordings")
    ax.set_title("Dataset: 4 users x 2 blocks x 5 classes (+80 freestyle, not shown)")
    for c in ax.containers:
        ax.bar_label(c, fontsize=9)
    save(fig, "01_dataset_counts.png")


# ---------------------------------------------------------------- 2. raw vs FIR vs IIR traces
def pick_recording():
    for p in sorted((HERE / "recordings" / "raw" / "C_b1").glob("*_circle.csv")):
        return p


def fig_traces():
    p = pick_recording()
    x = fa.load(p)
    fir, iir = af.fir_board(x), af.iir_board(x)
    t = np.arange(len(x)) / FS
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, ch, unit, scale in ((axes[0], 2, "gyro z [dps]", 8.75e-3), (axes[1], 3, "accel x [g]", 0.122e-3)):
        ax.plot(t, x[:, ch] * scale, color=C_RAW, lw=1.0, label="raw")
        ax.plot(t, fir[:, ch] * scale, color=C_FIR, lw=1.4, label="FIR (19 taps)")
        ax.plot(t, iir[:, ch] * scale, color=C_IIR, lw=1.4, label="IIR (elliptic, 4th order)")
        ax.set_ylabel(unit)
    axes[0].legend(loc="upper right", ncol=3, fontsize=10)
    axes[1].set_xlabel("time [s]")
    axes[0].set_title(f"Same recording, three paths (bit-exact hardware filters): {p.parent.name}/{p.name}")
    save(fig, "02_traces_raw_fir_iir.png")

    # zoom on 1 s, shows the delay
    i0 = int(np.argmax(np.abs(x[:, 2] - x[:50, 2].mean()) > 30 / 8.75e-3))   # motion onset
    sl = slice(max(i0 - 20, 0), max(i0 - 20, 0) + int(FS))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t[sl], x[sl, 2] * 8.75e-3, "o-", color=C_RAW, ms=3, lw=1, label="raw")
    ax.plot(t[sl], fir[sl, 2] * 8.75e-3, "o-", color=C_FIR, ms=3, lw=1.4, label="FIR (delay 9 samples = 92 ms)")
    ax.plot(t[sl], iir[sl, 2] * 8.75e-3, "o-", color=C_IIR, ms=3, lw=1.4, label="IIR (delay 3.6-6.5 samples = 36-66 ms)")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("gyro z [dps]")
    ax.set_title("Zoom on motion onset: smoothing and delay")
    ax.legend(fontsize=10)
    save(fig, "03_traces_zoom_delay.png")


# ---------------------------------------------------------------- 3. frequency response
def fig_response():
    f, H, GD = fa.responses()
    fr, psd = fa.spectrum(fa.train_files())
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    p = psd[1:].sum(axis=1)
    a1b = a1.twinx()
    a1b.fill_between(fr[1:], p / p.max(), color="#2ca02c", alpha=0.15, step="mid")
    a1b.set_ylim(0, 1.05)
    a1b.set_yticks([])
    a1b.grid(False)
    a1.plot(f, 20 * np.log10(np.abs(H["FIR"]) + 1e-12), color=C_FIR, lw=2, label="FIR")
    a1.plot(f, 20 * np.log10(np.abs(H["IIR"]) + 1e-12), color=C_IIR, lw=2, label="IIR")
    a1.axvspan(0, fa.F_PASS, color="#2ca02c", alpha=0.07)
    a1.axvline(fa.F_PASS, color="k", ls="--", lw=1)
    a1.axvline(fa.F_STOP, color="k", ls=":", lw=1)
    a1.axhline(-40, color="k", ls=":", lw=1)
    a1.text(fa.F_PASS + 0.5, -75, "pass 10 Hz", fontsize=9)
    a1.text(fa.F_STOP + 0.5, -75, "stop 20 Hz / -40 dB", fontsize=9)
    a1.set_ylim(-90, 5)
    a1.set_ylabel("magnitude [dB]")
    a1.set_title("Filter response (deployed fixed-point coefficients); green = gesture spectrum (train)")
    a1.legend(loc="upper right")
    a2.plot(f, 1e3 * GD["FIR"] / FS, color=C_FIR, lw=2, label="FIR (linear phase)")
    a2.plot(f, 1e3 * GD["IIR"] / FS, color=C_IIR, lw=2, label="IIR")
    a2.set_ylim(0, 150)
    a2.set_xlim(0, fa.FS / 2)
    a2.set_ylabel("group delay [ms] at 98.23 Hz")
    a2.set_xlabel("frequency [Hz]")
    a2.legend()
    save(fig, "04_filter_response.png")


# ---------------------------------------------------------------- 4. filter cost
def lut_ff_dsp(rpt):
    txt = rpt.read_text(errors="ignore")
    def grab(name):
        m = re.search(rf"\|\s*{name}\s*\|\s*([\d.]+)", txt)
        return float(m.group(1)) if m else np.nan
    return grab("Slice LUTs"), grab("Slice Registers"), grab("DSPs")


def fig_filter_cost():
    rep = HERE.parent / "vivado_live" / "reports"
    rows = {k: lut_ff_dsp(rep / f"filt_{k}_utilization.rpt") for k in ("raw", "fir", "iir")}
    # fallback to the numbers recorded on 2026-12-16 if a report cannot be parsed
    known = {"raw": (18, 1, 0), "fir": (130, 156, 1), "iir": (721, 2149, 4)}
    rows = {k: (v if not any(np.isnan(v)) else known[k]) for k, v in rows.items()}
    delay = {"raw": 0, "fir": 91.6, "iir": 36.3}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    names = ["raw", "FIR", "IIR"]
    cols = [C_RAW, C_FIR, C_IIR]
    for ax, i, title in zip(axes[:2], (0, 1), ("LUT", "FF")):
        vals = [rows[k][i] for k in ("raw", "fir", "iir")]
        b = ax.bar(names, vals, color=cols)
        ax.bar_label(b, fmt="%d")
        ax.set_title(f"{title} (filter slot, post-route)")
        ax.margins(y=0.15)
    b = axes[2].bar(names, [delay[k] for k in ("raw", "fir", "iir")], color=cols)
    axes[2].bar_label(b, fmt="%.0f ms")
    axes[2].set_title("signal delay (group delay at DC)")
    axes[2].margins(y=0.15)
    fig.suptitle("Filter cost on the PL (DSP: raw 0, FIR 1, IIR 4)", y=1.02)
    save(fig, "05_filter_cost.png")


# ---------------------------------------------------------------- 5. SNN trade-off
def fig_snn_tradeoff():
    df = pd.read_csv(RES / "snn_tradeoff.csv")
    g = df.groupby("threshold").agg(acc=("acc_%", "mean"), acc_sd=("acc_%", "std"),
                                    spikes=("spikes_per_window", "mean"),
                                    ops=("syn_ops_per_window", "mean")).reset_index()
    fig, a1 = plt.subplots(figsize=(8, 4.5))
    a1.errorbar(g["threshold"], g["acc"], yerr=g["acc_sd"], marker="o", color=C_SNN, lw=2, capsize=4,
                label="validation accuracy (mean +- sd, 3 seeds)")
    a1.set_xscale("log")
    a1.set_xticks(g["threshold"])
    a1.set_xticklabels([f"{v:g}" for v in g["threshold"]])
    a1.set_xlabel("delta-encoder threshold [x std]")
    a1.set_ylabel("validation accuracy [%]", color=C_SNN)
    a1.set_ylim(80, 92)
    a2 = a1.twinx()
    a2.plot(g["threshold"], g["spikes"], "s--", color="#555", lw=1.5, label="spikes / window")
    a2.set_ylabel("spikes per window", color="#555")
    a2.grid(False)
    a1.set_title("SNN trade-off: encoder threshold vs accuracy and spike activity (raw)")
    h1, l1 = a1.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    a1.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=10)
    save(fig, "06_snn_tradeoff.png")


# ---------------------------------------------------------------- 6. CNN vs SNN hardware
def fig_cnn_vs_snn():
    cmp = pd.read_csv(RES / "comparison" / "comparison.csv")
    cmp.columns = [c.strip() for c in cmp.columns]
    # fixed numbers from comparison.md (raw variants) so the figure does not depend on csv column names
    data = {
        "FPGA test accuracy [%]": (97.7, 88.4),
        "latency / window [ms]": (1.48, 13.75),
        "LUT": (2083, 2613),
        "DSP": (6, 0),
        "energy / window [uJ] (est.)": (71, 522),
    }
    fig, axes = plt.subplots(1, len(data), figsize=(14, 3.8))
    for ax, (k, (c, s)) in zip(axes, data.items()):
        b = ax.bar(["CNN", "SNN"], [c, s], color=[C_CNN, C_SNN])
        ax.bar_label(b, fmt="%g")
        ax.set_title(k, fontsize=11)
        ax.margins(y=0.15)
    fig.suptitle("CNN vs SNN on the Zynq-7020 PL (raw input, 100 MHz, batch 1)", y=1.03)
    save(fig, "07_cnn_vs_snn_bars.png")


# ---------------------------------------------------------------- 7. real-time budget
def fig_budget():
    fig, ax = plt.subplots(figsize=(9, 3.2))
    hop = 26 / FS * 1e3
    items = [("CNN kernel", 1.48, C_CNN), ("SNN kernel", 13.75, C_SNN), ("PCAP partial load", 7.9, "#8c564b"),
             ("hop (new window every 26 frames)", hop, "#bbbbbb")]
    for i, (n, v, c) in enumerate(items):
        ax.barh(i, v, color=c)
        ax.text(v + 3, i, f"{v:.2f} ms", va="center")
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([n for n, _, _ in items])
    ax.invert_yaxis()
    ax.set_xlim(0, hop * 1.2)
    ax.set_xlabel("time [ms]")
    ax.set_title("Real-time budget: CNN uses 0.6 %, SNN 5.2 % of each 265 ms hop")
    save(fig, "08_realtime_budget.png")


# ---------------------------------------------------------------- 8. live run timeline
def fig_live():
    live = RES / "fpga_live"
    for model in ("iir_cnn", "iir_snn"):
        wins = sorted(live.glob(f"{model}_*_windows.csv"))
        if not wins:
            continue
        # the run with the most gesture events
        best = max(wins, key=lambda f: len(pd.read_csv(str(f).replace("_windows", "_gestures"))))
        w = pd.read_csv(best)
        g = pd.read_csv(str(best).replace("_windows", "_gestures"))
        # the logged t_board_s assumed 104 Hz; recompute from the frame counter at the measured rate
        w["t_board_s"] = w["frame_end"] / FS
        g["t_board_s"] = g["frame_end"] / FS
        steps = np.diff(w["frame_end"].to_numpy())
        n_all, skipped = len(w), int(w["skipped"].sum())
        t0 = max(w["t_board_s"].iloc[0], g["t_board_s"].iloc[0] - 5.0) if len(g) else w["t_board_s"].iloc[0]
        span = 60.0
        w = w[(w["t_board_s"] >= t0) & (w["t_board_s"] - t0 <= span)]
        g = g[(g["t_board_s"] - t0 <= span) & (g["t_board_s"] >= t0)]
        fig, ax = plt.subplots(figsize=(11, 3.6))
        ax.scatter(w["t_board_s"] - t0, w["pred"], s=10, c=w["conf"], cmap="viridis", vmin=0.3, vmax=1)
        for _, r in g.iterrows():
            k = CLASSES.index(r["gesture"])
            ax.axvline(r["t_board_s"] - t0, color="#d62728", alpha=0.4, lw=1)
            ax.text(r["t_board_s"] - t0, 4.45, r["gesture"], rotation=90, fontsize=8, color="#d62728",
                    va="bottom", ha="center")
        ax.set_yticks(range(5))
        ax.set_yticklabels(CLASSES)
        ax.set_ylim(-0.5, 5.6)
        ax.set_xlabel("board time [s]")
        ax.set_title(f"Live run on the board, {model}: one prediction per window (dots, colour = confidence), "
                     f"red = UART gesture event", fontsize=11)
        ax.text(0.01, 0.02, f"whole run: {n_all} windows, frame step always {steps.min()}"
                f"{'' if steps.min() == steps.max() else '..' + str(steps.max())} -> no dropped samples; "
                f"skipped = {skipped}", transform=ax.transAxes, fontsize=9,
                bbox=dict(fc="white", alpha=0.8, ec="none"))
        save(fig, f"09_live_timeline_{model}.png")


# ---------------------------------------------------------------- 9. filter effect on accuracy
def fig_filter_effect():
    acc = {"CNN": {"raw": 97.7, "FIR": 96.1, "IIR": 96.7}, "SNN": {"raw": 88.4, "FIR": 87.0, "IIR": 86.6}}
    resp = {"CNN": {"raw": 755, "FIR": 826, "IIR": 841}, "SNN": {"raw": 1113, "FIR": 1368, "IIR": 1241}}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    xs = np.arange(3)
    for i, (net, c) in enumerate((("CNN", C_CNN), ("SNN", C_SNN))):
        b = a1.bar(xs + (i - 0.5) * 0.38, list(acc[net].values()), 0.38, color=c, label=net)
        a1.bar_label(b, fmt="%.1f", fontsize=9)
        b = a2.bar(xs + (i - 0.5) * 0.38, list(resp[net].values()), 0.38, color=c, label=net)
        a2.bar_label(b, fmt="%d", fontsize=9)
    for a in (a1, a2):
        a.set_xticks(xs)
        a.set_xticklabels(["raw", "FIR", "IIR"])
        a.legend()
    a1.set_ylim(80, 100)
    a1.set_ylabel("FPGA test accuracy [%]")
    a1.set_title("Accuracy (700 test windows, user C)")
    a2.set_ylabel("median response [ms]")
    a2.set_title("End-to-end response (onset -> UART event)")
    save(fig, "10_filter_effect.png")


def fig_robustness():
    df = pd.read_csv(RES / "comparison" / "robustness.csv")
    styles = {"raw": "-", "fir": "--", "iir": ":"}
    fig, axes = plt.subplots(1, 5, figsize=(18, 4), sharey=True)

    def curve(ax, sub, xvals):
        for cfg, d in sub.groupby("config"):
            net, filt = cfg.split("_")
            ax.plot(xvals(d), d["accuracy"], styles[filt], marker="o", ms=3, lw=1.8,
                    color=C_CNN if net == "cnn" else C_SNN, label=f"{net.upper()} {filt}")
        ax.axhline(20, color="k", ls="--", lw=0.8)

    sp = df[df["test"] == "speed"].copy()
    sp["v"] = sp["value"].astype(float)
    curve(axes[0], sp.sort_values("v"), lambda d: d["v"])
    axes[0].axvspan(0.8, 1.2, color="#eee", zorder=0)
    axes[0].set_title("drawing speed (x = time scale)")
    ori = df[df["test"] == "orientation"].copy()
    for ax, axis in zip(axes[1:4], "xyz"):
        sub = ori[(ori["condition"] == "0") | ori["condition"].str.startswith(axis)].copy()
        sub["deg"] = sub["condition"].str.lstrip("xyz").replace("", "0").astype(float)
        curve(ax, sub.sort_values("deg"), lambda d: d["deg"])
        ax.axvspan(0, 15, color="#eee", zorder=0)
        ax.set_title(f"rotation about {axis} [deg]")
    ex = df[(df["test"] == "execution") & (df["condition"] == "free_all")]
    b = axes[4].bar([c.replace("_", "\n") for c in ex["config"]], ex["accuracy"],
                    color=[C_CNN if c.startswith("cnn") else C_SNN for c in ex["config"]])
    axes[4].bar_label(b, fmt="%.0f", fontsize=9)
    axes[4].axhline(20, color="k", ls="--", lw=0.8)
    axes[4].set_title("freestyle (all users)")
    axes[0].set_ylabel("accuracy [%]")
    axes[0].set_ylim(0, 100)
    h, lab = axes[1].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Robustness (separate from the main test; user C test recordings, transformed; "
                 "grey = trained range, dashed = chance)", y=1.02)
    save(fig, "11_robustness_video.png")


def copy_existing():
    for n in ("accuracy.png", "accuracy_vs_latency.png", "confusion_hw.png", "robustness.png"):
        src = RES / "comparison" / n
        if src.exists():
            shutil.copy(src, OUT / f"cmp_{n}")
            print("copied", n)


if __name__ == "__main__":
    for fn in (fig_dataset, fig_traces, fig_response, fig_filter_cost, fig_snn_tradeoff, fig_cnn_vs_snn,
               fig_budget, fig_live, fig_filter_effect, fig_robustness, copy_existing):
        try:
            fn()
        except Exception as e:  # keep going, report at the end
            print(f"FAILED {fn.__name__}: {e!r}")
