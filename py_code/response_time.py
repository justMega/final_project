"""End-to-end response time of the live gesture decision, replayed offline on the board's own predictions.

    .venv/Scripts/python.exe response_time.py

Each user-C test recording (raw) is streamed as the live loop would see it: PAD = 312 frames (3.2 s) of
still hand are put in front (the recording's own still lead-in, mirrored so there is no jump), the stream
goes through the bit-exact FIR/IIR model (apply_filters.py), and the DEPLOYED checkpoint classifies every
256-frame window, hop 26. Without the padding the earliest possible event is fixed by the 416-frame
recording, not by the model. Software models stand in for the board: fpga_test.py measured 100 % (CNN) /
99.86 % (SNN) prediction agreement. The decision rule is the one in vitis_part/imu_live_src/main.c:
the same non-idle class must win CONFIRM = 3 windows in a row -> gesture event.

Time zero per recording = MOTION ONSET, detected from the raw gyro: the first frame where any gyro axis
leaves the still lead-in (median of frames 0..103) by more than 30 dps. The event time is the last frame
of the confirming window, plus the measured PS time per window (kernel + bookkeeping) and the UART event
message (8 bytes at 921600 baud). The filter's group delay is NOT added: the FIR/IIR models already see
delayed data, so it is inside the measured number; it is listed separately for comparison.

Limits: the stream ends with the recording (frame 416 + PAD); a gesture not confirmed by then counts as
"no event". Times are quantised to the hop (26 frames = 265 ms). Idle recordings are padded the same way;
any event on them is a false event. On gesture recordings an event that fires before the motion onset
(i.e. on still hand) is counted as a false event, and the response is the first event AFTER onset.

Writes results/comparison/response_time.csv (per config) and response_events.csv (per recording).
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from export_fpga import cnn_forward, snn_forward

sys.path.insert(0, str(Path(__file__).resolve().parent / "filters"))
import apply_filters as af  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = RES / "comparison"
REC = HERE / "recordings" / "raw"

FS = 98.23                       # measured live frame rate (fpga_live.py)
WIN, HOP, CONFIRM, REFRACTORY = 256, 26, 3, 104
GYRO_LSB_PER_DPS = 1000 / 8.75
ONSET_DPS, PREROLL, PAD = 30, 104, 312
UART_MS = 8 * 10 / 921600 * 1e3   # 8-byte 'g' message, 10 bits per byte
PS_MS = {"cnn": 1.479, "snn": 13.752}   # live PS time per window (fpga_live, 2026-12-16)
GROUP_DELAY = {"raw": (0.0, 0.0), "fir": (9.0, 9.0), "iir": (3.57, 6.53)}  # samples, DC and 0-8 Hz max
VARIANTS = ["raw_cnn", "fir_cnn", "iir_cnn", "raw_snn", "fir_snn", "iir_snn"]


def onset(x):
    x = x[:, :3].astype(float)
    dev = np.abs(x - np.median(x[:PREROLL], axis=0)).max(1) / GYRO_LSB_PER_DPS
    moving = np.flatnonzero(dev[PREROLL // 2:] > ONSET_DPS)
    return int(moving[0]) + PREROLL // 2 if len(moving) else None


def stream(x):
    """PAD still frames (mirrored lead-in) + the recording; ends of the pad join x[0] smoothly."""
    seg = x[:PREROLL]
    tile = np.concatenate([seg, seg[::-1]])
    pad = np.concatenate([tile] * (PAD // len(tile) + 2))[-PAD:]
    return np.concatenate([pad, x])


def predict(net, ck, x, classes):
    sd = {k: v.float() for k, v in ck["model_state"].items()}
    starts = list(range(0, len(x) - WIN + 1, HOP))
    X = np.stack([x[s:s + WIN] for s in starts])
    xn = torch.tensor(((X - np.asarray(ck["mean"])) / np.asarray(ck["std"])).transpose(0, 2, 1), dtype=torch.float32)
    with torch.no_grad():
        lg = cnn_forward(sd, xn) if net == "cnn" else snn_forward(sd, ck, xn)
    return [classes[i] for i in lg.argmax(1).tolist()], starts


def all_events(preds, starts):
    """Every gesture event of the PS rule: CONFIRM equal non-idle windows in a row, REFRACTORY frames quiet."""
    out, run_cls, run, last = [], None, 0, None
    for p, s in zip(preds, starts):
        run = run + 1 if p == run_cls else 1
        run_cls = p
        end = s + WIN                    # frame index just after the confirming window
        if p != "idle" and run == CONFIRM and (last is None or end - last >= REFRACTORY):
            out.append((p, end))
            last = end
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    recs = []
    for folder in sorted(p for p in REC.iterdir() if p.is_dir() and p.name.startswith("C_") and "free" not in p.name):
        for f in sorted(folder.glob("*.csv")):
            _, _, _, x = af.read_raw(f)
            raw = stream(x)
            o = onset(x) if not f.stem.endswith("idle") else None
            recs.append((f"{folder.name}/{f.name}", f.stem.split("_")[-1], o,
                         {"raw": raw, "fir": af.fir_board(raw), "iir": af.iir_board(raw)}))
    hw = pd.read_csv(RES / "fpga" / "summary_test.csv").set_index("variant")
    events, rows = [], []
    for v in VARIANTS:
        filt, net = v.split("_")
        ck = torch.load(HERE / "models" / "runs" / hw.loc[v, "checkpoint"], map_location="cpu", weights_only=False)
        classes = sorted(ck["name2label"], key=ck["name2label"].get)
        for rec, label, t0, data in recs:
            preds, starts = predict(net, ck, data[filt], classes)
            ev = [(c, f - PAD) for c, f in all_events(preds, starts)]   # frames relative to recording start
            if t0 is None:                                               # idle: every event is false
                pre, after = ev, []
            else:
                pre, after = [e for e in ev if e[1] <= t0], [e for e in ev if e[1] > t0]
            cls, frame = after[0] if after else (None, None)
            resp = (frame - t0) / FS * 1e3 + PS_MS[net] + UART_MS if frame is not None else np.nan
            events.append({"variant": v, "recording": rec, "label": label, "onset_frame": t0,
                           "false_events_before": len(pre), "event": cls, "event_frame": frame,
                           "response_ms": resp})
        e = pd.DataFrame([x for x in events if x["variant"] == v])
        g_ = e[e.label != "idle"]
        ok = g_[g_.event == g_.label]
        idle = e[e.label == "idle"]
        gd = GROUP_DELAY[filt]
        rows.append({
            "config": f"{net}_{filt}", "gesture_recordings": len(g_),
            "correct_event_%": 100 * len(ok) / len(g_),
            "wrong_event_%": 100 * (g_.event.notna() & (g_.event != g_.label)).mean(),
            "no_event_%": 100 * g_.event.isna().mean(),
            "idle_false_event_%": 100 * (idle.false_events_before > 0).mean(),
            "pre_onset_false_event_%": 100 * (g_.false_events_before > 0).mean(),
            "response_ms_median": ok.response_ms.median(), "response_ms_p10": ok.response_ms.quantile(0.1),
            "response_ms_p90": ok.response_ms.quantile(0.9),
            "onset_frame_median": g_.onset_frame.median(),
            "filter_group_delay_ms": f"{1e3 * gd[0] / FS:.1f}" + (f" .. {1e3 * gd[1] / FS:.1f}" if gd[1] != gd[0] else ""),
            "compute_ms": PS_MS[net] + UART_MS})
    pd.DataFrame(events).to_csv(OUT / "response_events.csv", index=False)
    out = pd.DataFrame(rows).round(2)
    out.to_csv(OUT / "response_time.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
