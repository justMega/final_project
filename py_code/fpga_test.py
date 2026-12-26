"""Run the six network variants on the FPGA (DFX design data_test_raw + vitis_part/nn_tet_app).

    .venv/Scripts/python.exe fpga_test.py --port COM5                 all six variants, test set (user C)
    .venv/Scripts/python.exe fpga_test.py --port COM5 --variants raw_cnn fir_snn --limit 5
    .venv/Scripts/python.exe fpga_test.py --fake                      no board: checks this script only

For every variant:
  1. send its partial bitstream (../vivado_part/bitstreams/<variant>.bin); the PS loads it through PCAP;
  2. send every recording of the set, filtered the way the variant was trained (recordings/raw|fir|iir);
     the PS runs the kernel on all windows (256 frames, hop 26 -> 7 per recording) and returns
     prediction, logits and kernel time per window;
  3. compare with the PyTorch model of the same checkpoint (named in vitis_part/<hls>/fpga_weights.h).

Writes results/fpga/<variant>_<set>.csv (one row per window) and results/fpga/summary_<set>.csv.

Close the Vitis serial terminal first: only one program can open the COM port.
The PS prints its banner at 115200 baud and then switches to BAUD.
"""
import argparse
import re
import struct
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from export_fpga import cnn_forward, snn_forward

HERE = Path(__file__).resolve().parent
REC = HERE / "recordings"
HLS = HERE.parent / "vitis_part"
BITS = HERE.parent / "vivado_part" / "bitstreams"
OUT = HERE / "results" / "fpga"

BAUD = 921600          # must match BAUD in nn_tet_app/src/main.c
WIN, HOP = 256, 26
# variant (= partial bitstream name) -> (network, filter, HLS component folder)
VARIANTS = {
    "raw_cnn": ("cnn", "raw", "cnn"), "fir_cnn": ("cnn", "fir", "cnn_fir"), "iir_cnn": ("cnn", "iir", "cnn_iir"),
    "raw_snn": ("snn", "raw", "snn"), "fir_snn": ("snn", "fir", "snn_fir"), "iir_snn": ("snn", "iir", "snn_iir"),
}
SETS = {"test": lambda f: f.startswith("C_") and "free" not in f, "free": lambda f: "free" in f}
STATUS = {0: "ok", 1: "checksum error", 2: "too big / bad length", 3: "no sync word in bitstream",
          4: "PCAP error", 5: "timeout", 6: "bad arguments"}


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
            raise TimeoutError(f"board sent {len(b)} of {n} bytes - is nn_tet_app running and the baud {BAUD}?")
        return b


def expect(board, tag):
    t = board.read(1)
    if t != tag:
        raise RuntimeError(f"expected reply {tag!r}, got {t!r} - protocol out of step, reset the board")


def diagnose(port):
    """No reply at BAUD: find out why (wrong baud? app not running?)."""
    import serial
    print(f"no reply at {BAUD} baud - checking {port} at 115200 ...")
    with serial.Serial(port, 115200, timeout=2) as s:
        s.reset_input_buffer()
        s.write(b"P")
        r = s.read(13)
    if r[:1] == b"p" and r[1:5] == b"NTT1":
        raise RuntimeError("the app answers at 115200: the switch to 921600 did not happen. "
                           "Set BAUD = 115200 in fpga_test.py (slower bitstream upload) and tell Claude.")
    raise RuntimeError(f"no answer at 115200 either (got {r!r}). Check: nn_tet_app was started on the board "
                       f"(Run As -> hardware) AFTER programming the FPGA, {port} is the board's port "
                       "(Device Manager -> Ports), and no serial terminal has the port open. "
                       f"'fpga_test.py --port {port} --listen' shows what the board prints while you restart the app.")


def listen(port, seconds=30):
    """Print everything the board sends at 115200 (the banner) - start/restart the app meanwhile."""
    import serial
    print(f"listening on {port} at 115200 for {seconds} s - start nn_tet_app now ...")
    with serial.Serial(port, 115200, timeout=0.5) as s:
        t0 = time.time()
        while time.time() - t0 < seconds:
            b = s.read(256)
            if b:
                print(b.decode("ascii", "replace"), end="", flush=True)
    print("\n(done)")


def ping(board):
    board.write(b"P")
    expect(board, b"p")
    magic, tps, max_frames = struct.unpack("<4sII", board.read(12))
    if magic != b"NTT1":
        raise RuntimeError(f"unexpected reply {magic!r} to ping")
    return tps, max_frames


def load_partial(board, path, tps):
    data = path.read_bytes()
    board.write(b"L" + struct.pack("<II", len(data), sum(data) & 0xFFFFFFFF))
    t0 = time.time()
    for i in range(0, len(data), 4096):
        board.write(data[i:i + 4096])
    expect(board, b"l")
    st, ticks, ap_ctrl = struct.unpack("<III", board.read(12))
    if st != 0:
        raise RuntimeError(f"loading {path.name} failed: {STATUS.get(st, st)}")
    return ticks / tps * 1e3, time.time() - t0, ap_ctrl


def run_recording(board, rec, tps):
    """rec: (frames, 6) int. Returns list of (pred, logits[5], time_us) per window."""
    payload = rec.astype("<i2").tobytes()
    board.write(b"R" + struct.pack("<HHI", len(rec), HOP, sum(payload) & 0xFFFFFFFF) + payload)
    expect(board, b"r")
    st, nwin = struct.unpack("<IH", board.read(6))
    if st != 0:
        raise RuntimeError(f"run failed: {STATUS.get(st, st)}")
    out = []
    for _ in range(nwin):
        v = struct.unpack("<I5iI", board.read(28))
        pred = v[0] if v[0] != 0xFFFFFFFF else -1        # -1 = kernel timeout
        out.append((pred, np.array(v[1:6]) / 65536.0, v[6] / tps * 1e6))
    return out


# ----------------------------------------------------------------------------- data + reference
def checkpoint_of(hls_dir):
    m = re.search(r"// from (\S+\.pt)", (HLS / hls_dir / "fpga_weights.h").read_text())
    if not m:
        raise RuntimeError(f"no '// from <ckpt>.pt' line in {hls_dir}/fpga_weights.h - re-export it")
    return HERE / "models" / "runs" / m.group(1)


def load_recordings(filt, keep):
    recs = []
    for folder in sorted(p for p in (REC / filt).iterdir() if p.is_dir() and keep(p.name)):
        for f in sorted(folder.glob("*.csv")):
            recs.append((f"{folder.name}/{f.name}", f.stem.split("_")[-1],
                         pd.read_csv(f, skiprows=1).to_numpy()[:, 1:].astype(np.int64)))
    return recs


def reference(net, ck, rec):
    """PyTorch float logits of every window (same windows as the PS: start 0, 26, ...)."""
    sd = {k: v.float() for k, v in ck["model_state"].items()}
    X = np.stack([rec[s:s + WIN] for s in range(0, len(rec) - WIN + 1, HOP)])
    xn = torch.tensor(((X - np.asarray(ck["mean"])) / np.asarray(ck["std"])).transpose(0, 2, 1), dtype=torch.float32)
    with torch.no_grad():
        lg = cnn_forward(sd, xn) if net == "cnn" else snn_forward(sd, ck, xn)
    return lg.numpy()


# ----------------------------------------------------------------------------- fake board (no hardware)
class FakeBoard:
    """Speaks the PS protocol, answers with the PyTorch model: tests this script without the FPGA."""
    TPS = 333_333_333

    def __init__(self):
        self.rx, self.ck, self.net = b"", None, None

    def write(self, b):
        self.inbuf = getattr(self, "inbuf", b"") + b
        self._process()

    def read(self, n):
        b, self.rx = self.rx[:n], self.rx[n:]
        if len(b) != n:
            raise TimeoutError("fake board: no reply")
        return b

    def _process(self):
        while self.inbuf:
            c = self.inbuf[:1]
            if c == b"P":
                self.inbuf = self.inbuf[1:]
                self.rx += b"p" + struct.pack("<4sII", b"NTT1", self.TPS, 1365)
            elif c == b"L":
                if len(self.inbuf) < 9: return
                n, s = struct.unpack("<II", self.inbuf[1:9])
                if len(self.inbuf) < 9 + n: return
                data, self.inbuf = self.inbuf[9:9 + n], self.inbuf[9 + n:]
                ok = (sum(data) & 0xFFFFFFFF) == s and b"\xaa\x99\x55\x66" in data[:256]
                self.rx += b"l" + struct.pack("<III", 0 if ok else 3, int(0.0042 * self.TPS), 4)
            elif c == b"R":
                if len(self.inbuf) < 9: return
                nf, hop, s = struct.unpack("<HHI", self.inbuf[1:9])
                if len(self.inbuf) < 9 + nf * 12: return
                data, self.inbuf = self.inbuf[9:9 + nf * 12], self.inbuf[9 + nf * 12:]
                rec = np.frombuffer(data, "<i2").reshape(nf, 6).astype(np.int64)
                lg = reference(self.net, self.ck, rec)
                self.rx += b"r" + struct.pack("<IH", 0, len(lg))
                for l in lg:
                    self.rx += struct.pack("<I5iI", int(l.argmax()), *[int(round(v * 65536)) for v in l], 400_000)
            else:
                self.inbuf = self.inbuf[1:]


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", help="COM port of the PYNQ-Z2 (e.g. COM5)")
    ap.add_argument("--fake", action="store_true", help="no board: simulate the PS to test this script")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--set", default="test", choices=list(SETS))
    ap.add_argument("--limit", type=int, default=0, help="only the first N recordings (quick check)")
    ap.add_argument("--listen", action="store_true", help="only print what the board sends at 115200 (30 s)")
    a = ap.parse_args()
    if not a.fake and not a.port:
        ap.error("give --port COMx (or --fake)")
    if a.listen:
        return listen(a.port)

    board = FakeBoard() if a.fake else Board(a.port)
    try:
        tps, max_frames = ping(board)
    except TimeoutError:
        board.s.close()
        diagnose(a.port)
    print(f"board ok: timer {tps / 1e6:.1f} MHz, up to {max_frames} frames per recording")
    global OUT
    if a.fake:
        OUT = OUT / "fake"                  # never mix simulated numbers with real ones
    OUT.mkdir(parents=True, exist_ok=True)

    summary = []
    for v in a.variants:
        net, filt, hls = VARIANTS[v]
        ckpt = checkpoint_of(hls)
        ck = torch.load(ckpt, weights_only=False, map_location="cpu")
        label2name = {i: n for n, i in ck["name2label"].items()}
        if a.fake:
            board.ck, board.net = ck, net

        load_ms, send_s, ap_ctrl = load_partial(board, BITS / f"{v}.bin", tps)
        print(f"\n{v}: loaded {v}.bin (PCAP {load_ms:.1f} ms, UART {send_s:.1f} s, kernel idle={bool(ap_ctrl & 4)}), "
              f"weights {ckpt.name}, data recordings/{filt}")

        recs = load_recordings(filt, SETS[a.set])
        if a.limit:
            recs = recs[:a.limit]
        rows = []
        for i, (name, label, rec) in enumerate(recs):
            hw = run_recording(board, rec, tps)
            ref = reference(net, ck, rec)
            for w, ((pred, lg, us), rl) in enumerate(zip(hw, ref)):
                rows.append({"recording": name, "start": w * HOP, "label": label,
                             "fpga": label2name.get(pred, "TIMEOUT"), "pytorch": label2name[int(rl.argmax())],
                             "max_logit_diff": float(np.abs(lg - rl).max()), "time_us": us,
                             **{f"fpga_logit{c}": lg[c] for c in range(5)},
                             **{f"pt_logit{c}": rl[c] for c in range(5)}})
            print(f"\r  {i + 1}/{len(recs)} recordings", end="", flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(OUT / f"{v}_{a.set}.csv", index=False)

        s = {"variant": v, "network": net, "filter": filt, "checkpoint": ckpt.name, "windows": len(df),
             "fpga_acc_%": 100 * (df.fpga == df.label).mean(), "pytorch_acc_%": 100 * (df.pytorch == df.label).mean(),
             "agreement_%": 100 * (df.fpga == df.pytorch).mean(), "max_logit_diff": df.max_logit_diff.max(),
             "time_us_mean": df.time_us.mean(), "time_us_min": df.time_us.min(), "time_us_max": df.time_us.max(),
             "pcap_load_ms": load_ms, "bitstream_bytes": (BITS / f"{v}.bin").stat().st_size}
        summary.append(s)
        print(f"\n  FPGA acc {s['fpga_acc_%']:.1f}%  PyTorch acc {s['pytorch_acc_%']:.1f}%  agreement {s['agreement_%']:.1f}%  "
              f"max logit diff {s['max_logit_diff']:.3f}  kernel {s['time_us_mean']:.0f} us/window")

    pd.DataFrame(summary).to_csv(OUT / f"summary_{a.set}.csv", index=False)
    print(f"\nwritten {OUT / f'summary_{a.set}.csv'}" + ("   (FAKE board - numbers are not from the FPGA)" if a.fake else ""))


if __name__ == "__main__":
    main()
