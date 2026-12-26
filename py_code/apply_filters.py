"""Make FIR- and IIR-filtered copies of every raw recording, bit-exact with the board.

    python apply_filters.py

    recordings/raw/<user_block>/<take>.csv  ->  recordings/fir/<user_block>/<take>.csv
                                            ->  recordings/iir/<user_block>/<take>.csv

The output files have the same format as the raw ones (header line, column line,
n + 6 integer channels), so the notebooks / export_fpga.py only change the folder.
The header line gets an extra "filter=fir|iir" field.

Filters = the PL implementations, not floating-point stand-ins:
  FIR: FIR Compiler in data_capture_fir, model filters/tb_fir_check.py
       (19 taps Q1.15 from final_project_fir_norm.coe, full-precision accumulate,
        rounding mode + Output_Width read from the IP .xci), then fir_sat16.vhd
        clamps the 17-bit result to int16 before the BRAM (no wrap-around)
  IIR: HLS iir_filter, model filters/iir_model.py
       (2 biquads, Q2.16 coefficients, 8 guard bits, saturating to int16)

Initial state (= "transient handling" in the report):
  Every recording starts with the filter in steady state for its first sample, as if
  the sensor had been held still at x[0] forever. Done by prepending WARMUP copies of
  x[0], filtering, and dropping those outputs. This matches the board, where the
  filter runs continuously and the user holds still for the 1 s preroll before each
  gesture. Zero initial state would instead give a start-up transient of up to ~8500
  counts on az for ~60 frames. State is NOT carried between recordings.
"""

import sys
from pathlib import Path

import iir_model
import numpy as np
import tb_fir_check as fir_model

root = Path(".")
sys.path.insert(0, str(root / "filters"))

RAW = root / "recordings" / "raw"
OUT = {"fir": root / "recordings" / "fir", "iir": root / "recordings" / "iir"}
# frames of x[0] before the recording (IIR settles to < 1 LSB well before this)
WARMUP = 600


# ---------------------------------------------------------------- filters
FIR_TAPS = fir_model.load_coe(fir_model.COE)
FIR_MODE, FIR_OUT_W = fir_model.ip_settings()
IIR_B, IIR_A = iir_model.quantize(np.loadtxt(root / "final_project_iir.txt"))


def warm(x):
    return np.vstack([np.repeat(x[:1], WARMUP, axis=0), x])


def fir_board(x):
    y17, _, _ = fir_model.expected(warm(x), FIR_TAPS, FIR_MODE, FIR_OUT_W)
    return np.clip(y17, -32768, 32767)[WARMUP:]  # = fir_sat16.vhd


def iir_board(x):
    return iir_model.iir_fixed(warm(x), IIR_B, IIR_A)[WARMUP:]


FILTERS = {"fir": fir_board, "iir": iir_board}


# ---------------------------------------------------------------- files
def read_raw(path):
    lines = path.read_text().splitlines()
    header, columns = lines[0], lines[1]
    data = np.loadtxt(lines[2:], delimiter=",", dtype=np.int64)
    return header, columns, data[:, 0], data[:, 1:7]


def write(path, header, columns, n, y):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = np.column_stack([n, y]).astype(np.int64)
    with open(path, "w", newline="\n") as f:
        f.write(f"{header} filter={path.parts[-3]}\n{columns}\n")
        np.savetxt(f, rows, fmt="%d", delimiter=",")


def main():
    files = sorted(p for p in RAW.glob("*/*.csv"))
    if not files:
        raise SystemExit(f"no recordings in {RAW}")
    print(
        f"FIR: {len(FIR_TAPS)} taps, {FIR_MODE}, output {FIR_OUT_W} bit -> clamped to int16"
    )
    print(f"IIR: {len(IIR_B)} biquads, Q2.16, warm-up {WARMUP} frames of x[0]")

    clipped = {k: 0 for k in FILTERS}  # samples clamped at the int16 limits
    for i, path in enumerate(files, 1):
        header, columns, n, x = read_raw(path)
        rel = path.relative_to(RAW)
        for name, f in FILTERS.items():
            y = f(x)
            clipped[name] += int(np.sum(np.abs(y) >= 32767))
            write(OUT[name] / rel, header, columns, n, y)
        if i % 50 == 0 or i == len(files):
            print(f"  {i}/{len(files)}")

    print(f"done: {len(files)} recordings -> {OUT['fir']} and {OUT['iir']}")
    for name, c in clipped.items():
        print(
            f"  {name}: {c} samples clamped at the int16 limit (gyro at full scale + filter overshoot)"
        )


if __name__ == "__main__":
    main()
