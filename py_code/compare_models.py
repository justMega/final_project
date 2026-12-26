"""Six-configuration comparison {CNN, SNN} x {raw, FIR, IIR}: one table + figures for the report.

    .venv/Scripts/python.exe compare_models.py

Collects results that other scripts already produced; it runs no model and needs no board.
Inputs (refresh them first if a model or kernel changed):
  results/runs/runs.csv            evaluate_all.py --runs     (3 seeds per config, software)
  results/fpga/summary_*.csv       fpga_test.py               (deployed seed on the board)
  results/fpga/<variant>_test.csv  fpga_test.py               (per-window board predictions)
  ../vitis_part/<comp>/.../csynth.xml                          (HLS latency / clock estimate)
  results/comparison/hw_reports/   vivado_part/scripts/report_variants.tcl (post-route RM util + WNS)
  results/fpga_live/*_windows.csv  fpga_live.py               (optional, live runs)
Writes results/comparison/: comparison.csv, comparison.md, accuracy.png, accuracy_vs_latency.png,
confusion_hw.png.

All accuracies are on the SAME windows: test = user C blocks b1+b2 (700 windows, user never seen in
training), free = freestyle blocks of all users (560 windows, no idle class, robustness only).
"""
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = RES / "comparison"
HLS = HERE.parent / "vitis_part"

NETS, FILTERS = ["cnn", "snn"], ["raw", "fir", "iir"]
HLS_DIR = {("cnn", "raw"): "cnn", ("cnn", "fir"): "cnn_fir", ("cnn", "iir"): "cnn_iir",
           ("snn", "raw"): "snn", ("snn", "fir"): "snn_fir", ("snn", "iir"): "snn_iir"}
CLASSES = ["circle", "square", "triangle", "stroke", "idle"]
DEVICE = {"LUT": 53200, "FF": 106400, "BRAM": 140, "DSP": 220}   # xc7z020 (BRAM = 36 Kb tiles)
FS = 98.23                  # measured IMU frame rate on the board (fpga_live.py); nominal ODR 104 Hz
WIN, HOP, CLK_MHZ = 256, 26, 100
HOP_MS = HOP / FS * 1e3     # one prediction per hop = the real-time budget per window

# validated default categorical slots 1 and 2 (light surface) - colour follows the network
COL = {"cnn": "#257de0", "snn": "#f47230"}
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


# ----------------------------------------------------------------------------- collectors
def hls_numbers(comp):
    xml = next((HLS / comp).glob("*/hls/syn/report/csynth.xml"))
    root = ET.parse(xml).getroot()
    perf = root.find("PerformanceEstimates")
    res = root.find("AreaEstimates/Resources")
    return {"hls_cycles": int(perf.find("SummaryOfOverallLatency/Worst-caseLatency").text),
            "hls_clk_ns": float(perf.find("SummaryOfTimingAnalysis/EstimatedClockPeriod").text),
            "hls_lut": int(res.find("LUT").text), "hls_ff": int(res.find("FF").text),
            "hls_bram18": int(res.find("BRAM_18K").text), "hls_dsp": int(res.find("DSP").text)}


def util_numbers(variant):
    """Post-route utilization of the reconfigurable module (report_variants.tcl)."""
    f = OUT / "hw_reports" / f"{variant}_util.rpt"
    if not f.exists():
        return {}
    txt = f.read_text()

    def used(name):
        m = re.search(rf"^\|\s*{re.escape(name)}\s*\|\s*([\d.]+)", txt, re.M)
        return float(m.group(1)) if m else np.nan
    out = {"lut": used("Slice LUTs"), "ff": used("Slice Registers"),
           "bram36": used("Block RAM Tile"), "dsp": used("DSPs")}
    t = OUT / "hw_reports" / f"{variant}_timing.rpt"
    if t.exists():   # first data row after the "WNS(ns)" header of the Design Timing Summary
        lines = t.read_text().splitlines()
        i = next(k for k, l in enumerate(lines) if l.strip().startswith("WNS(ns)"))
        out["wns_ns"] = float(lines[i + 2].split()[0])
    return out


def ops_per_window(net, ck_path, spikes):
    """CNN: multiply-accumulates. SNN: dense synaptic ops and event-driven ones (spike * fan-out)."""
    sd = torch.load(ck_path, map_location="cpu", weights_only=False)["model_state"]
    if net == "cnn":
        L = [256, 64, 16]           # conv output lengths (padding 2, maxpool 4 between)
        macs = sum(sd[f"net.{i}.weight"].numel() * l for i, l in zip([0, 3, 6], L))
        return {"macs": macs + sd["net.10.weight"].numel()}
    w1, w2, w3 = (sd[f"fc{i}.weight"] for i in (1, 2, 3))
    T = 256
    dense = T * (w1.numel() + w2.numel() + w3.numel())
    event = spikes["spikes_in"] * w1.shape[0] + spikes["spikes_h1"] * w2.shape[0] + spikes["spikes_h2"] * w3.shape[0]
    return {"dense_syn_ops": dense, "event_syn_ops": round(event)}


def param_numbers(ck_path):
    """Trainable weights + biases; on the FPGA all of them are ap_fixed<16,2> constants in the kernel."""
    sd = torch.load(ck_path, map_location="cpu", weights_only=False)["model_state"]
    n = sum(v.numel() for k, v in sd.items() if k.endswith((".weight", ".bias")) and v.dim() > 0)
    return {"params": n, "weight_storage_kb": n * 2 / 1000}


def power_numbers(variant):
    """Vectorless report_power of the full routed design (power_variants.tcl): chip total + NN slot."""
    f = OUT / "hw_reports" / f"{variant}_power.rpt"
    if not f.exists():
        return {}
    txt = f.read_text()
    tot = float(re.search(r"Total On-Chip Power \(W\)\s*\|\s*([\d.]+)", txt).group(1))
    ps = float(re.search(r"^\|\s+processing_system7_0\s*\|\s*([\d.]+)", txt, re.M).group(1))
    slot = float(re.search(r"^\|\s+hier_0\s*\|\s*([\d.]+)", txt, re.M).group(1))
    return {"chip_power_w": tot, "ps7_power_w": ps, "slot_power_mw": 1e3 * slot}


def per_class(df):
    """FPGA per-class precision / recall (%) on the test windows."""
    out = {}
    for c in CLASSES:
        tp = ((df.fpga == c) & (df.label == c)).sum()
        out[f"prec_{c}"] = 100 * tp / max(1, (df.fpga == c).sum())
        out[f"rec_{c}"] = 100 * tp / max(1, (df.label == c).sum())
    return out


def live_numbers(variant):
    files = sorted((RES / "fpga_live").glob(f"{variant}_*_windows.csv"))
    if not files:
        return {}
    df = pd.concat(pd.read_csv(f) for f in files)
    return {"live_windows": len(df), "live_infer_ms": round(df.infer_ms.mean(), 3),
            "live_ps_ms": round(df.ps_ms.mean(), 3), "live_skipped": int(df.skipped.sum())}


def confusion(df):
    cm = np.zeros((5, 5), int)
    for t, p in zip(df.label, df.fpga):
        cm[CLASSES.index(t), CLASSES.index(p)] += 1
    return cm


# ----------------------------------------------------------------------------- table
def build():
    runs = pd.read_csv(RES / "runs" / "runs.csv")
    hw = {s: pd.read_csv(RES / "fpga" / f"summary_{s}.csv").set_index("variant") for s in ("test", "free")}
    rows, cms = [], {}
    for net in NETS:
        for filt in FILTERS:
            cfg, variant = f"{net}_{filt}", f"{filt}_{net}"
            h_test, h_free = hw["test"].loc[variant], hw["free"].loc[variant]
            seed = int(re.search(r"_s(\d+)\.pt", h_test.checkpoint).group(1))
            r = runs[runs.config == cfg]
            rt, rf = r[r.set == "test"], r[r.set == "free"]
            dep = rt[rt.seed == seed].iloc[0]
            row = {"config": cfg, "network": net.upper(), "filter": filt.upper(), "deployed_seed": seed,
                   "val_acc_deployed": dep.val_acc,
                   "sw_test_mean": rt.accuracy.mean(), "sw_test_std": rt.accuracy.std(ddof=1),
                   "sw_test_macro_f_recall": rt.macro_recall.mean(),
                   "sw_idle_recall_mean": rt.idle_recall.mean(),
                   "sw_free_mean": rf.accuracy.mean(), "sw_free_std": rf.accuracy.std(ddof=1),
                   "sw_test_deployed": dep.accuracy,
                   "hw_test_acc": h_test["fpga_acc_%"], "hw_free_acc": h_free["fpga_acc_%"],
                   "hw_sw_agreement_test": h_test["agreement_%"], "hw_sw_agreement_free": h_free["agreement_%"],
                   "hw_latency_us": h_test.time_us_mean, "pcap_load_ms": h_test.pcap_load_ms,
                   "partial_bitstream_kb": h_test.bitstream_bytes / 1000}
            row |= hls_numbers(HLS_DIR[(net, filt)])
            row |= util_numbers(variant)
            spikes = dep[["spikes_in", "spikes_h1", "spikes_h2"]] if net == "snn" else None
            if net == "snn":
                row |= {k: dep[k] for k in ["spikes_in", "spikes_h1", "spikes_h2"]}
            row |= ops_per_window(net, HERE / "models" / "runs" / h_test.checkpoint, spikes)
            row |= live_numbers(variant)
            row |= param_numbers(HERE / "models" / "runs" / h_test.checkpoint)
            row |= power_numbers(variant)
            preds = pd.read_csv(RES / "fpga" / f"{variant}_test.csv")
            row |= per_class(preds)
            rows.append(row)
            cms[cfg] = confusion(preds)
    df = pd.DataFrame(rows)
    df["windows_per_s"] = 1e6 / df.hw_latency_us
    df["realtime_margin_x"] = HOP_MS * 1e3 / df.hw_latency_us
    if "slot_power_mw" in df:
        df["energy_slot_uj"] = df.slot_power_mw * df.hw_latency_us / 1e3        # mW * us = nJ -> uJ
        df["energy_chip_mj"] = df.chip_power_w * df.hw_latency_us / 1e3         # W * us = uJ -> mJ
    rsp = OUT / "response_time.csv"
    if rsp.exists():
        df = df.merge(pd.read_csv(rsp).drop(columns=["compute_ms"]), on="config", how="left")
    rob = OUT / "robustness.csv"
    if rob.exists():
        r = pd.read_csv(rob)
        pick = {"speed_0.6": ("speed", "0.6"), "speed_1.5": ("speed", "1.5"), "tilt_x45": ("orientation", "x45"),
                "tilt_y45": ("orientation", "y45"), "rot_z45": ("orientation", "z45"), "rot_z90": ("orientation", "z90")}
        for col, (t, c) in pick.items():
            s = r[(r.test == t) & (r.condition.astype(str) == c)].set_index("config").accuracy
            df[f"rob_{col}"] = df.config.map(s)
    return df, cms


# ----------------------------------------------------------------------------- figures
def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_accuracy(df):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, (key, title) in zip(axes, [("test", "Test set: user C (700 windows)"),
                                       ("free", "Freestyle set, all users (560 windows)")]):
        x = np.arange(3)
        for j, net in enumerate(NETS):
            d = df[df.network == net.upper()].set_index("filter").loc[["RAW", "FIR", "IIR"]]
            xs = x + (j - 0.5) * 0.36
            ax.bar(xs, d[f"sw_{key}_mean"], 0.33, color=COL[net], label=f"{net.upper()} software, mean of 3 seeds",
                   edgecolor="white", linewidth=2)
            ax.errorbar(xs, d[f"sw_{key}_mean"], d[f"sw_{key}_std"], fmt="none", ecolor=INK, capsize=3, lw=1)
            ax.scatter(xs, d[f"hw_{key}_acc"], s=46, marker="D", color="white", edgecolor=INK, zorder=3,
                       linewidth=1.3, label="FPGA, deployed seed" if j == 0 else None)
            for xi, v in zip(xs, d[f"hw_{key}_acc"]):
                ax.annotate(f"{v:.1f}", (xi, v), xytext=(0, 7), textcoords="offset points",
                            ha="center", fontsize=8, color=INK)
        if key == "free":
            ax.axhline(20, color=INK2, lw=1, ls="--")
            title += "\ndashed line = chance (20 %)"
        ax.set_xticks(x, ["raw", "FIR", "IIR"])
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_ylim(0, 105)
        style(ax)
    axes[0].set_ylabel("accuracy (%)", color=INK)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / "accuracy.png", dpi=200)
    plt.close(fig)


def fig_acc_latency(df):
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for net in NETS:
        d = df[df.network == net.upper()]
        ax.scatter(d.hw_latency_us / 1000, d.hw_test_acc, s=70, color=COL[net], edgecolor="white",
                   linewidth=2, label=net.upper(), zorder=3)
        order = d.sort_values("hw_test_acc", ascending=False)["filter"].tolist()
        for _, r in d.iterrows():
            dy = {0: 3, 1: -3, 2: -10}[order.index(r["filter"])]      # spread labels of close points
            ax.annotate(r["filter"].lower(), (r.hw_latency_us / 1000, r.hw_test_acc), xytext=(9, dy),
                        textcoords="offset points", fontsize=8.5, color=INK)
    ax.axvline(HOP_MS, color=INK2, lw=1, ls="--")
    ax.text(HOP_MS * 0.95, 80.5, f"real-time budget\n(hop 26 @ {FS:g} Hz)", ha="right", fontsize=8, color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(0.8, 400)
    ax.set_ylim(80, 100)
    ax.set_xlabel("FPGA latency per window (ms, log scale, 100 MHz)", color=INK)
    ax.set_ylabel("FPGA test accuracy (%)", color=INK)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "accuracy_vs_latency.png", dpi=200)
    plt.close(fig)


def fig_confusion(cms):
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.6))
    short = ["circ", "sq", "tri", "strk", "idle"]
    for ax, (cfg, cm) in zip(axes.flat, cms.items()):
        rec = cm / cm.sum(1, keepdims=True)
        ax.imshow(rec, cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                            color="white" if rec[i, j] > 0.55 else INK)
        acc = 100 * np.trace(cm) / cm.sum()
        ax.set_title(f"{cfg.replace('_', ' / ').upper()}   {acc:.1f} %", fontsize=10, color=INK, loc="left")
        ax.set_xticks(range(5), short, fontsize=8)
        ax.set_yticks(range(5), short, fontsize=8)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("true", color=INK2)
    for ax in axes[1]:
        ax.set_xlabel("predicted (FPGA)", color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "confusion_hw.png", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- markdown
def markdown(df):
    f = lambda v, d=1: "-" if v is None or pd.isna(v) else f"{v:.{d}f}"
    cnn, snn = df[df.network == "CNN"].iloc[0], df[df.network == "SNN"].iloc[0]
    L = ["# Model comparison: {CNN, SNN} x {raw, FIR, IIR}", "",
         "Generated by `py_code/compare_models.py`. Accuracy is measured on the SAME windows for all six configs.",
         "- **test**: user C, blocks b1+b2: 100 recordings, 700 windows, includes idle. User C was never used in training.",
         "- **free**: freestyle blocks of users A-D: 80 recordings, 560 windows, no idle. Used for robustness only.",
         "- **SW**: mean +- std over 3 training seeds.",
         "- **FPGA**: the seed with the best VALIDATION accuracy (never chosen on test), run on the board.", ""]

    # ---------------------------------------------------------------- side-by-side
    L += ["## Side-by-side CNN / SNN", "",
          "The hardware is identical for raw / FIR / IIR. Only the weights and the normalization constants differ,",
          "so one column per network is enough. Accuracies are given as raw / FIR / IIR.", "",
          "| | CNN | SNN |", "|---|---|---|"]

    def three(net, col, d=1):
        s = df[df.network == net].set_index("filter")
        return " / ".join(f(s.loc[k, col], d) for k in ["RAW", "FIR", "IIR"])
    rows = [
        ("Architecture", "3x conv1d (8/16/32 ch, k=5) + maxpool4 x2 + global avg + FC 32->5",
         "delta spike encoder (12 inputs) -> LIF 64 -> LIF 64 -> leaky integrator 5"),
        ("Parameters / weight storage", f"{cnn.params:,} / {cnn.weight_storage_kb:.1f} kB",
         f"{snn.params:,} / {snn.weight_storage_kb:.1f} kB"),
        ("Precision (FPGA)", "weights ap_fixed<16,2>, activations <18,9>, accum <32,12>",
         "weights ap_fixed<16,2>, membranes <24,8>, spikes 1 bit, output sum <40,16>"),
        ("Input window", f"{WIN} frames x 6 ch = {WIN / FS:.2f} s at {FS} Hz", "same, 1 frame = 1 time step"),
        ("Time steps", "- (whole window at once)", "T = 256, downsample 1, threshold 0.1 std"),
        ("Normalization / encoding", "inside the kernel (mean, 1/std)", "inside the kernel (delta threshold in raw units)"),
        ("Ops per window", f"{cnn.macs / 1e3:.0f} k MAC",
         f"dense {snn.dense_syn_ops / 1e6:.2f} M synaptic ops; event-driven "
         + " / ".join(f"{v / 1e3:.0f} k" for v in df[df.network == "SNN"].event_syn_ops)),
        ("SW test accuracy (3 seeds)", three("CNN", "sw_test_mean"), three("SNN", "sw_test_mean")),
        ("FPGA test accuracy", three("CNN", "hw_test_acc"), three("SNN", "hw_test_acc")),
        ("FPGA idle recall", three("CNN", "rec_idle") + " %", three("SNN", "rec_idle") + " %"),
        ("HW vs SW prediction agreement", three("CNN", "hw_sw_agreement_test", 2) + " %",
         three("SNN", "hw_sw_agreement_test", 2) + " %"),
        ("Kernel latency per window", f"{cnn.hw_latency_us:.1f} us ({cnn.hls_cycles:,} cycles)",
         f"{snn.hw_latency_us:.1f} us ({snn.hls_cycles:,} cycles)"),
        ("Throughput (kernel bound)", f"{cnn.windows_per_s:.0f} windows/s", f"{snn.windows_per_s:.0f} windows/s"),
        ("Prediction rate (live)", f"1 per hop = {1e3 / HOP_MS:.2f} Hz ({HOP_MS:.0f} ms); margin {cnn.realtime_margin_x:.0f}x",
         f"same; margin {snn.realtime_margin_x:.0f}x"),
        ("End-to-end response (median, onset -> event)", three("CNN", "response_ms_median", 0) + " ms",
         three("SNN", "response_ms_median", 0) + " ms"),
        ("Correct gesture events", three("CNN", "correct_event_%") + " %", three("SNN", "correct_event_%") + " %"),
        ("LUT / FF / BRAM36 / DSP (slot, post-route)",
         f"{cnn.lut:.0f} / {cnn.ff:.0f} / {cnn.bram36:g} / {cnn.dsp:.0f}",
         f"{snn.lut:.0f} / {snn.ff:.0f} / {snn.bram36:g} / {snn.dsp:.0f}"),
        ("Timing slack WNS at 100 MHz", three("CNN", "wns_ns", 2) + " ns", three("SNN", "wns_ns", 2) + " ns"),
        ("Power, slot (vectorless estimate)", three("CNN", "slot_power_mw", 0) + " mW", three("SNN", "slot_power_mw", 0) + " mW"),
        ("Energy per classification, slot (estimate)", three("CNN", "energy_slot_uj", 0) + " uJ",
         three("SNN", "energy_slot_uj", 0) + " uJ"),
        ("Partial bitstream / PCAP load", f"{cnn.partial_bitstream_kb:.0f} kB / {cnn.pcap_load_ms:.1f} ms",
         f"{snn.partial_bitstream_kb:.0f} kB / {snn.pcap_load_ms:.1f} ms"),
    ]
    L += [f"| {a} | {b} | {c} |" for a, b, c in rows]
    L += ["", "**Measurement conventions**",
          f"- Board: Zynq-7020 (xc7z020clg400-1). PL clock {CLK_MHZ} MHz. Batch size 1 (one window per kernel call).",
          f"- Sampling rate is {FS} Hz (measured; nominal 104 Hz). Prediction rate is one window per hop of {HOP} frames.",
          "  The SNN steps once per frame (T = 256 per window), so its time steps are not extra samples.",
          "- Kernel latency is measured with the PS global timer, from kernel start to done.",
          "  The window is already in BRAM, read by the kernel over m_axi.",
          "  Normalization (CNN) and spike encoding (SNN) run inside the kernel, so they ARE included.",
          "  Sensor acquisition, the filter (it is applied while the data is written) and UART are NOT included.",
          f"  Live measurement (IIR variants): PS time per window = kernel + "
          f"{1e3 * (df.live_ps_ms - df.live_infer_ms).mean():.1f} us bookkeeping.",
          "- End-to-end response runs from motion onset (gyro > 30 dps off the still lead-in) to the gesture event.",
          "  An event needs 3 equal non-idle windows in a row, the rule of the live PS code.",
          "  The figure includes window filling, the hop quantisation, the filter delay, PS compute and the UART message.",
          "  See `response_time.py` and the table below.",
          "- Ops: CNN = multiply-accumulates of all conv and FC layers.",
          "  SNN dense = T x (12x64 + 64x64 + 64x5), the work the kernel actually does: it loops over all synapses every step.",
          "  SNN event-driven = sum over spikes of the fan-out (spikes x 64 or x 5), measured on the test set.",
          "  It shows the sparsity a spike-driven design could exploit; this kernel does not exploit it.",
          "- Resources: the reconfigurable module only (report_variants.tcl, routed RM checkpoint).",
          "  Inference only; filters and the static design are not included.",
          "- Power: Vivado report_power, vectorless with the default 12.5 % toggle rate. This is an ESTIMATE, not measured.",
          "  It assumes the slot is always active and does not model spike sparsity.",
          f"  Whole chip: {df.chip_power_w.mean():.2f} W, of which the ARM PS7 accounts for {df.ps7_power_w.mean():.2f} W.",
          "  Slot energy per classification = slot power x kernel latency.",
          "  Spike sparsity alone does not prove an energy advantage, and here the SNN costs about 7x more energy per window,",
          "  because it runs 9x longer at similar power.", ""]

    # ---------------------------------------------------------------- accuracy
    L += ["## Accuracy per configuration", "",
          "| config | SW test (3 seeds) | SW idle recall | FPGA test | HW/SW agreement | SW free | FPGA free |",
          "|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        L.append(f"| {r.config} | {f(r.sw_test_mean)} +- {f(r.sw_test_std)} | {f(r.sw_idle_recall_mean)} | "
                 f"{f(r.hw_test_acc)} | {f(r.hw_sw_agreement_test, 2)} % | {f(r.sw_free_mean)} +- {f(r.sw_free_std)} | "
                 f"{f(r.hw_free_acc)} |")
    L += ["", "### FPGA per-class precision / recall (%) on the test set", "",
          "| config | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * len(CLASSES)]
    for _, r in df.iterrows():
        L.append(f"| {r.config} | " + " | ".join(f"{r[f'prec_{c}']:.0f} / {r[f'rec_{c}']:.0f}" for c in CLASSES) + " |")
    L += ["", "Confusion matrices: confusion_hw.png. Main confusions:",
          "- **CNN:** almost all errors are idle windows taken for a gesture: circle or triangle, plus square for FIR.",
          "  The four gestures are recognised with at least 96 % recall. Idle recall is 85-92 %.",
          "  Idle is the hardest class because some idle variants move: pick-up, wobble, abandoned start.",
          "- **SNN:** square and triangle get mixed up both ways (12-27 windows each). Stroke leaks into idle (6-21).",
          "  Idle is taken for triangle. Circle stays at at least 96 % recall.",
          "  The SNN sees only signal changes (delta encoding), so the corner-based shapes (square, triangle) are",
          "  harder for it to separate than for the CNN.", ""]

    # ---------------------------------------------------------------- hw cost
    L += ["## Hardware cost (reconfigurable module, post-route, xc7z020)", "",
          "| config | latency/window | HLS cycles | ops/window | LUT | FF | BRAM36 | DSP | WNS | slot power | energy/window |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        ops = f"{r.macs / 1e3:.0f} k MAC" if r.network == "CNN" else \
              f"{r.event_syn_ops / 1e3:.0f} k syn (dense {r.dense_syn_ops / 1e6:.2f} M)"
        L.append(f"| {r.config} | {r.hw_latency_us / 1000:.2f} ms | {r.hls_cycles:,} | {ops} | "
                 f"{f(r.get('lut'), 0)} | {f(r.get('ff'), 0)} | {f(r.get('bram36'))} | {f(r.get('dsp'), 0)} | "
                 f"{f(r.get('wns_ns'), 3)} ns | {f(r.get('slot_power_mw'), 0)} mW | {f(r.get('energy_slot_uj'), 0)} uJ |")
    L += ["", f"Device: {DEVICE['LUT']} LUT, {DEVICE['FF']} FF, {DEVICE['BRAM']} BRAM36, {DEVICE['DSP']} DSP. "
          f"Real-time budget: one window every {HOP} frames at {FS} Hz = {HOP_MS:.0f} ms.", ""]

    snn_rows = df[df.network == "SNN"]
    L += ["## SNN spike activity (deployed seed, test set, spikes per window)", "",
          "| config | input encoder | hidden 1 | hidden 2 | event-driven / dense ops |", "|---|---|---|---|---|"]
    for _, r in snn_rows.iterrows():
        L.append(f"| {r.config} | {r.spikes_in:.0f} | {r.spikes_h1:.0f} | {r.spikes_h2:.0f} | "
                 f"{100 * r.event_syn_ops / r.dense_syn_ops:.1f} % |")
    L.append("")

    # ---------------------------------------------------------------- response
    if "response_ms_median" in df:
        L += ["## End-to-end response and filter delay (response_time.py)", "",
              "| config | correct event | wrong | none | false event before onset | false event on idle | "
              "response median (p10-p90) | filter group delay |",
              "|---|---|---|---|---|---|---|---|"]
        for _, r in df.iterrows():
            L.append(f"| {r.config} | {f(r['correct_event_%'])} % | {f(r['wrong_event_%'])} % | {f(r['no_event_%'])} % | "
                     f"{f(r['pre_onset_false_event_%'])} % | {f(r['idle_false_event_%'])} % | "
                     f"{f(r.response_ms_median, 0)} ms ({f(r.response_ms_p10, 0)}-{f(r.response_ms_p90, 0)}) | "
                     f"{r.filter_group_delay_ms} ms |")
        d = lambda net, filt: df[(df.network == net) & (df["filter"] == filt)].response_ms_median.iloc[0]
        L += ["",
              "Setup: 80 gesture and 20 idle recordings of user C. Each one gets 3.2 s of still hand in front,",
              "goes through the bit-exact filter, and is classified with the deployed model.",
              "Times are quantised to the 265 ms hop.",
              "",
              "**Filter delay vs model effect.** The filter delay is the analytic group delay of the bit-exact filter:",
              f"FIR 9 samples ({9e3 / FS:.0f} ms), IIR 3.6 samples at DC, up to 6.5 at 8 Hz.",
              "The median response changes with the filter by:",
              f"- CNN: FIR {d('CNN', 'FIR') - d('CNN', 'RAW'):+.0f} ms, IIR {d('CNN', 'IIR') - d('CNN', 'RAW'):+.0f} ms.",
              f"- SNN: FIR {d('SNN', 'FIR') - d('SNN', 'RAW'):+.0f} ms, IIR {d('SNN', 'IIR') - d('SNN', 'RAW'):+.0f} ms.",
              "For the CNN the shift is close to the group delay, so the filter just delays the data.",
              "For the SNN the shift is much larger than the group delay, so it is a model effect.",
              "A likely cause: the filter smooths the signal, the delta encoder fires fewer spikes early in the",
              "gesture, and the network needs more windows to commit.",
              "",
              "False events: still or idle windows that pass the 3-in-a-row rule as a gesture.",
              f"Both networks produce them: on {df['idle_false_event_%'].min():.0f}-{df['idle_false_event_%'].max():.0f} % "
              f"of idle recordings, and before onset on {df['pre_onset_false_event_%'].min():.1f}-"
              f"{df['pre_onset_false_event_%'].max():.1f} % of gesture recordings (highest for raw SNN).",
              "A confidence threshold or a longer confirm run would cut them, at the cost of response time.", ""]

    # ---------------------------------------------------------------- robustness
    rob = OUT / "robustness.csv"
    if rob.exists():
        r = pd.read_csv(rob)
        piv = r.pivot_table(index=["test", "condition"], columns="config", values="accuracy", sort=False)
        cols = [f"{n}_{k}" for n in NETS for k in FILTERS]
        L += ["## Robustness (robustness.py; separate from the main test protocol)", "",
              "Deployed models, software reference (bit-exact filters).",
              "- **Speed and orientation:** user-C test recordings, transformed.",
              "  Speed = time scale of the drawing (> 1 means slower). Orientation = gyro and accel rotated about one sensor axis.",
              "- **Execution:** freestyle blocks, per user. A, B and D were in training (other recordings), C was not.",
              "- Training augmentation covered a 0.8-1.2 time stretch and +-15 deg of rotation.", "",
              "| test | condition | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
        for (t, c), row in piv.iterrows():
            L.append(f"| {t} | {c} | " + " | ".join(f"{row[k]:.1f}" for k in cols) + " |")
        L += ["",
              "- **Speed:** both networks hold up inside the trained range.",
              "  At 1.5x slower the CNN drops to about 84 % and the SNN to 65-73 %.",
              "  Faster drawing hurts less, because the gesture still fits in the window.",
              "- **Tilt about x/y** (the gravity vector moves between channels): the CNN collapses beyond 15 deg",
              "  (35-44 % at 45 deg). The SNN degrades slowly (51-73 % at 45 deg). Its delta encoder only sees changes,",
              "  so a constant gravity offset does not matter. The CNN normalizes absolute values, and gravity dominates the accel.",
              "- **Rotation about z** (gravity unchanged): here the CNN is the more robust one (raw CNN 95 % at 45 deg,",
              "  SNN 48-66 %).",
              "- **Freestyle:** near chance for every config. User C's freestyle reaches only 5-9 %,",
              "  because most of its windows are called idle.",
              "  The models learned the cued, fixed-length way of drawing, not free execution.",
              "  This is the main limitation and needs more varied training data.", "",
              "Figure: robustness.png", ""]

    if "live_windows" in df:
        lv = df.dropna(subset=["live_windows"])
        if len(lv):
            L += ["## Live runs on the board", "", "| config | windows | inference ms | PS total ms | skipped |",
                  "|---|---|---|---|---|"]
            for _, r in lv.iterrows():
                L.append(f"| {r.config} | {r.live_windows:.0f} | {r.live_infer_ms:.3f} | {r.live_ps_ms:.3f} | "
                         f"{r.live_skipped:.0f} |")
            L.append("")
    L += ["Figures: accuracy.png, accuracy_vs_latency.png, confusion_hw.png, robustness.png"]
    (OUT / "comparison.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, cms = build()
    df.round(3).to_csv(OUT / "comparison.csv", index=False)
    markdown(df)
    fig_accuracy(df)
    fig_acc_latency(df)
    fig_confusion(cms)
    print((OUT / "comparison.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
