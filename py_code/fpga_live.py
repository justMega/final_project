"""Live gesture classification on the FPGA (design data_live + vitis_part/imu_live_app).

    .venv/Scripts/python.exe fpga_live.py --port COM5 --filter iir --net cnn
    .venv/Scripts/python.exe fpga_live.py --port COM5 --filter raw --net snn --minutes 2
    .venv/Scripts/python.exe fpga_live.py --port COM5 --no-load          keep the loaded variants
    .venv/Scripts/python.exe fpga_live.py --fake                         no board: checks this script only

Steps:
  1. load the NN partial  (../vivado_live/bitstreams/nn_<filter>_<net>.bin, slot hier_0)
     and the filter partial (filt_<filter>.bin, slot filt_0). Loading the filter resets the BRAM ring,
     so the first window comes ~2.6 s later (256 frames at ~98 Hz).
  2. start the live loop: the PS runs the kernel on the newest 256-frame window every HOP frames and
     sends each result; it sends a gesture event when the same non-idle class wins 3 windows in a row.
  3. Ctrl+C (or --minutes) stops it.

Writes results/fpga_live/<variant>_<time>_windows.csv and ..._gestures.csv, and prints a summary:
kernel time, PS time per window, and the check for dropped samples
(frames counted by the FPGA vs. wall-clock time, and windows the PS skipped).

Close any serial terminal first: only one program can open the COM port.
"""
import argparse
import struct
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BITS = HERE.parent / "vivado_live" / "bitstreams"
OUT = HERE / "results" / "fpga_live"

BAUD = 921600          # must match BAUD in vitis_part/imu_live_src/main.c
HOP = 26
FS = 98.23             # measured IMU frame rate (2026-12-16, 3 runs, 11 min). Nominal ODR is 104 Hz;
                       # this sensor's internal oscillator runs ~5.5 % slow. Used only to show times.
CLASSES = ["circle", "square", "triangle", "stroke", "idle"]
MODELS = ["raw_cnn", "fir_cnn", "iir_cnn", "raw_snn", "fir_snn", "iir_snn"]   # model id = index
STATUS = {0: "ok", 1: "checksum error", 2: "too big / bad length", 3: "no sync word in bitstream",
          4: "PCAP error", 5: "timeout", 6: "bad arguments"}
W_FMT = "<III5iIIHB"   # seq, frame_end, pred, logits[5], infer_ticks, total_ticks, skipped, model
G_FMT = "<IIBB"        # gseq, frame_end, model, gesture


# ----------------------------------------------------------------------------- serial link
class Board:
    def __init__(self, port):
        import serial
        self.s = serial.Serial(port, BAUD, timeout=5)
        time.sleep(0.6)                  # > 0.5 s quiet: the PS drops any half-received command
        self.s.reset_input_buffer()

    def write(self, b):
        self.s.write(b)

    def read(self, n):
        b = self.s.read(n)
        if len(b) != n:
            raise TimeoutError(f"board sent {len(b)} of {n} bytes - is imu_live_app running, baud {BAUD}?")
        return b


class FakeBoard:
    """Answers like imu_live_app (random predictions, real timing), to test this script."""
    TPS = 325_000_000

    def __init__(self):
        self.rx = b""
        self.live = False
        self.fc = 0
        self.seq = self.gseq = 0
        self.t_last = time.time()
        self.rng = np.random.default_rng(0)
        self.run = [4, 0]

    def write(self, b):
        tag = b[:1]
        if tag == b"P":
            self.rx += b"p" + struct.pack("<4sII", b"LIV1", self.TPS, self.fc)
        elif tag == b"L":
            slot, n, s = struct.unpack("<BII", b[1:10])
            ok = len(b) - 10 == n and sum(b[10:]) & 0xFFFFFFFF == s
            if slot == 0:
                self.fc = 0
            self.rx += b"l" + struct.pack("<II", 0 if ok else 1, int(0.008 * self.TPS))
        elif tag == b"S":
            self.model, self.hop = struct.unpack("<BH", b[1:4])
            self.live, self.target = True, 256
            self.t_last = time.time()
            self.rx += b"s" + struct.pack("<I", 0)
        elif tag == b"X":
            self.live = False
            self.rx += b"x" + struct.pack("<II", self.seq, 0)

    def _tick(self):
        if not self.live:
            return
        frames = int((time.time() - self.t_last) * FS)
        if frames:
            self.fc += frames
            self.t_last += frames / FS
        while self.fc >= self.target:
            if self.rng.random() < 0.15:
                self.run = [int(self.rng.integers(0, 4)), 0]
            pred = self.run[0] if self.run[1] < 4 else 4
            self.run[1] += 1
            lg = self.rng.normal(0, 1, 5)
            lg[pred] += 3
            self.rx += b"w" + struct.pack(W_FMT, self.seq, self.target, pred, *[int(v * 65536) for v in lg],
                                          480_000, 490_000, 0, self.model)
            if pred < 4 and self.run[1] == 3:
                self.rx += b"g" + struct.pack(G_FMT, self.gseq, self.target, self.model, pred)
                self.gseq += 1
            self.seq += 1
            self.target += self.hop

    def read(self, n):
        t0 = time.time()
        while len(self.rx) < n:
            self._tick()
            if len(self.rx) >= n:
                break
            if time.time() - t0 > 5:
                raise TimeoutError("fake board: no data")
            time.sleep(0.01)
        b, self.rx = self.rx[:n], self.rx[n:]
        return b


def expect(board, tag):
    t = board.read(1)
    if t != tag:
        raise RuntimeError(f"expected reply {tag!r}, got {t!r} - protocol out of step, reset the board")


def ping(board):
    board.write(b"P")
    expect(board, b"p")
    magic, tps, fc = struct.unpack("<4sII", board.read(12))
    if magic != b"LIV1":
        raise RuntimeError(f"unexpected reply {magic!r} to ping (is nn_tet_app running instead of imu_live_app?)")
    return tps, fc


def load_partial(board, slot, path, tps):
    data = path.read_bytes()
    t0 = time.time()
    board.write(b"L" + struct.pack("<BII", slot, len(data), sum(data) & 0xFFFFFFFF) + data)
    expect(board, b"l")
    st, ticks = struct.unpack("<II", board.read(8))
    if st != 0:
        raise RuntimeError(f"loading {path.name} failed: {STATUS.get(st, st)}")
    print(f"loaded {path.name:16s} PCAP {ticks / tps * 1e3:5.1f} ms   (UART {time.time() - t0:4.1f} s)")


# ----------------------------------------------------------------------------- live loop
def live(board, model_id, tps, minutes):
    board.write(b"S" + struct.pack("<BH", model_id, HOP))
    expect(board, b"s")
    (st,) = struct.unpack("<I", board.read(4))
    if st != 0:
        raise RuntimeError(f"start failed: {STATUS.get(st, st)}")
    print(f"live: {MODELS[model_id]}, window 256 frames, hop {HOP} ({HOP / FS * 1e3:.0f} ms). "
          "First result after ~2.6 s. Ctrl+C to stop.\n")

    wins, gestures = [], []
    t_end = time.time() + minutes * 60 if minutes else None
    stopping = False
    try:
        while True:
            if t_end and time.time() > t_end and not stopping:
                board.write(b"X")
                stopping = True
            tag = board.read(1)
            if tag == b"w":
                seq, fend, pred, *rest = struct.unpack(W_FMT, board.read(struct.calcsize(W_FMT)))
                lg, (infer, total, skipped, model) = rest[:5], rest[5:]
                logits = np.array(lg) / 65536.0
                p = np.exp(logits - logits.max())
                p /= p.sum()
                name = CLASSES[pred] if pred < len(CLASSES) else "ERR"
                wins.append(dict(seq=seq, frame_end=fend, t_board_s=fend / FS, t_pc=time.time(), pred=pred,
                                 cls=name, conf=float(p.max()) if pred < 5 else 0.0,
                                 **{f"logit_{c}": float(v) for c, v in zip(CLASSES, logits)},
                                 infer_ms=infer / tps * 1e3, ps_ms=total / tps * 1e3, skipped=skipped,
                                 model=MODELS[model]))
                print(f"  #{seq:5d}  t={fend / FS:7.2f} s  {name:8s} {p.max():4.0%}   "
                      f"kernel {infer / tps * 1e3:6.2f} ms   PS {total / tps * 1e3:6.2f} ms"
                      + (f"   SKIPPED {skipped}" if skipped else ""))
            elif tag == b"g":
                gseq, fend, model, g = struct.unpack(G_FMT, board.read(struct.calcsize(G_FMT)))
                gestures.append(dict(gseq=gseq, frame_end=fend, t_board_s=fend / FS, t_pc=time.time(),
                                     gesture=CLASSES[g], model=MODELS[model]))
                print(f"  >>> GESTURE {gseq}: {CLASSES[g].upper()}  at t={fend / FS:.2f} s  ({MODELS[model]})")
            elif tag == b"x":
                n, skipped_total = struct.unpack("<II", board.read(8))
                print(f"\nstopped: {n} windows, {skipped_total} skipped by the PS")
                break
            else:
                raise RuntimeError(f"unexpected byte {tag!r} in the live stream - reset the board")
    except KeyboardInterrupt:
        if not stopping:
            board.write(b"X")
            stopping = True
        # drain until the 'x' reply
        while True:
            tag = board.read(1)
            if tag == b"w":
                board.read(struct.calcsize(W_FMT))
            elif tag == b"g":
                board.read(struct.calcsize(G_FMT))
            elif tag == b"x":
                n, skipped_total = struct.unpack("<II", board.read(8))
                print(f"\nstopped: {n} windows, {skipped_total} skipped by the PS")
                break
    return pd.DataFrame(wins), pd.DataFrame(gestures)


def summary(w):
    if len(w) < 2:
        print("not enough windows for a summary")
        return
    gaps = np.diff(w.frame_end)
    frames = w.frame_end.iloc[-1] - w.frame_end.iloc[0]
    secs = w.t_pc.iloc[-1] - w.t_pc.iloc[0]
    print(f"\nkernel time  : mean {w.infer_ms.mean():.2f} ms, max {w.infer_ms.max():.2f} ms")
    print(f"PS per window: mean {w.ps_ms.mean():.2f} ms, max {w.ps_ms.max():.2f} ms  (budget {HOP / FS * 1e3:.0f} ms)")
    print(f"windows      : {len(w)}, frame step always {HOP}: {bool((gaps == HOP).all())}, "
          f"PS-skipped windows: {int(w.skipped.sum())}")
    print(f"sample rate  : {frames} frames in {secs:.1f} s (PC clock) = {frames / secs:.2f} Hz "
          f"(expected ~{FS} Hz; a change would mean lost frames or a different IMU)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--filter", choices=["raw", "fir", "iir"], default="iir")
    ap.add_argument("--net", choices=["cnn", "snn"], default="cnn")
    ap.add_argument("--minutes", type=float, default=0, help="stop after this time (0 = until Ctrl+C)")
    ap.add_argument("--no-load", action="store_true", help="do not load partial bitstreams")
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args()
    if not a.fake and not a.port:
        ap.error("--port is required (or --fake)")

    variant = f"{a.filter}_{a.net}"
    board = FakeBoard() if a.fake else Board(a.port)
    tps, fc = ping(board)
    print(f"imu_live_app answers: timer {tps / 1e6:.0f} MHz, frame_count {fc}")
    if not a.no_load:
        load_partial(board, 1, BITS / f"nn_{variant}.bin", tps)
        load_partial(board, 0, BITS / f"filt_{a.filter}.bin", tps)

    w, g = live(board, MODELS.index(variant), tps, a.minutes)
    summary(w)
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S") + ("_fake" if a.fake else "")
    w.to_csv(OUT / f"{variant}_{stamp}_windows.csv", index=False)
    g.to_csv(OUT / f"{variant}_{stamp}_gestures.csv", index=False)
    print(f"wrote {OUT / f'{variant}_{stamp}_windows.csv'} and ..._gestures.csv ({len(g)} gestures)")


if __name__ == "__main__":
    main()
