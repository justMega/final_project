"""Filter analysis for the report (used by filter.ipynb, section "Filter analysis").

All numbers come from the TRAINING recordings only (users A, B, D; the same recording split as
train_all.py), and from the bit-exact models of the hardware filters (apply_filters.py):
  FIR: 19 taps Q1.15, FIR Compiler rounding, clamp to int16
  IIR: 2 biquads, Q2.16 coefficients, 26-bit internal data, saturate to int16
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "filters"))
import apply_filters as af  # noqa: E402
import iir_model  # noqa: E402

FS = 104.0
CHANNELS = ["gx", "gy", "gz", "ax", "ay", "az"]
NAME2LABEL = {"circle": 0, "square": 1, "triangle": 2, "stroke": 3, "idle": 4}
SPLIT_SEED = 1234
F_PASS, F_STOP = 10.0, 20.0          # filter spec (Hz)
NFFT = 4096

# ---------------------------------------------------------------- data
def train_files():
    """Raw recordings of the TRAINING part of the split (exactly as train_all.py / the notebooks)."""
    files = []
    for folder in sorted(p for p in (HERE / "recordings/raw").iterdir() if p.is_dir()):
        if "free" in folder.name or "C" in folder.name:
            continue
        files += sorted(folder.glob("*.csv"))
    labels = [NAME2LABEL[f.stem.split("_")[-1]] for f in files]
    train, _val, _, _ = train_test_split(files, labels, test_size=0.4, random_state=SPLIT_SEED,
                                         stratify=labels)
    return sorted(train)


def load(path):
    return af.read_raw(path)[3]                     # (T, 6) int


# ---------------------------------------------------------------- filters
H_FIR = af.FIR_TAPS / 2**15                         # deployed FIR taps (real values)
SOS_FLOAT = np.loadtxt(HERE / "final_project_iir.txt")
B_Q, A_Q = af.IIR_B, af.IIR_A
SOS_Q = np.hstack([B_Q / 2**16, np.ones((2, 1)), A_Q / 2**16])   # deployed IIR coefficients


def fir_float(x):
    return signal.lfilter(H_FIR, [1.0], af.warm(x).astype(float), axis=0)[af.WARMUP:]


def iir_float(x, sos=SOS_FLOAT):
    return signal.sosfilt(sos, af.warm(x).astype(float), axis=0)[af.WARMUP:]


def responses():
    """Frequency response + group delay of the deployed filters (and the float IIR design)."""
    f, h_fir = signal.freqz(H_FIR, worN=NFFT, fs=FS)
    _, h_iir = signal.sosfreqz(SOS_Q, worN=NFFT, fs=FS)
    _, h_iir_f = signal.sosfreqz(SOS_FLOAT, worN=NFFT, fs=FS)
    _, gd_fir = signal.group_delay((H_FIR, [1.0]), w=NFFT, fs=FS)
    gd_iir = np.zeros(NFFT)
    for s in SOS_Q:
        gd_iir += signal.group_delay((s[:3], s[3:]), w=NFFT, fs=FS)[1]
    return f, {"FIR": h_fir, "IIR": h_iir, "IIR float": h_iir_f}, {"FIR": gd_fir, "IIR": gd_iir}


def response_table():
    f, H, GD = responses()
    db = {k: 20 * np.log10(np.abs(v) + 1e-15) for k, v in H.items()}
    pb, sb, gb = f <= F_PASS, f >= F_STOP, f <= 8.0
    rows = []
    for k in H:
        d = db[k]
        rows.append({
            "filter": k,
            "DC gain dB": d[0],
            "passband ripple dB (0-10 Hz)": d[pb].max() - d[pb].min(),
            "-3 dB at Hz": f[np.argmax(d < d[0] - 3)],
            "stopband min attenuation dB (>=20 Hz)": -d[sb].max(),
            "worst stopband at Hz": f[sb][np.argmax(d[sb])],
            "group delay DC ms": 1e3 * GD[k][0] / FS if k in GD else np.nan,
            "group delay 0-8 Hz min..max ms": (f"{1e3 * GD[k][gb].min() / FS:.1f} .. {1e3 * GD[k][gb].max() / FS:.1f}"
                                               if k in GD else ""),
        })
    return pd.DataFrame(rows).set_index("filter")


# ---------------------------------------------------------------- 1. spectrum
def spectrum(files):
    psd = []
    for p in files:
        x = load(p).astype(float)
        fr, pw = signal.welch(x - x.mean(axis=0), fs=FS, nperseg=128, axis=0)
        psd.append(pw)
    return fr, np.mean(psd, axis=0)


def power_marks(fr, mean_psd):
    rows = []
    for name, cols in (("gyro", [0, 1, 2]), ("accel", [3, 4, 5])):
        p = mean_psd[1:, cols].sum(axis=1)
        p = p / p.sum()
        cum, f = np.cumsum(p), fr[1:]
        rows.append({"sensor": name, "peak Hz": f[np.argmax(p)],
                     **{f"{int(q*100)}% below Hz": f[np.searchsorted(cum, q)] for q in (0.90, 0.95, 0.99)},
                     "power above 10 Hz %": 100 * p[f > F_PASS].sum(),
                     "power above 20 Hz %": 100 * p[f >= F_STOP].sum()})
    return pd.DataFrame(rows).set_index("sensor")


# ---------------------------------------------------------------- 2. fixed vs float
def fixed_vs_float(files):
    """Error of the bit-exact hardware model against floating-point filtering of the same input.
    "arithmetic only": float filter with the SAME quantized coefficients (Q1.15 / Q2.16)
                       -> error caused by the fixed-point arithmetic (rounding, word lengths).
    "IIR vs MATLAB double": the original double-precision SOS from MATLAB
                       -> coefficient quantization + arithmetic.
    (The FIR taps were exported from MATLAB already in Q1.15, so for the FIR the quantized taps
    ARE the MATLAB coefficients.)
    Samples where the hardware clamps to int16 are excluded (counted separately)."""
    cases = (("FIR (arithmetic only)", af.fir_board, fir_float),
             ("IIR (arithmetic only)", af.iir_board, lambda x: iir_float(x, SOS_Q)),
             ("IIR vs MATLAB double", af.iir_board, iir_float))
    out = []
    for name, hw, fl in cases:
        err, sig, clamped, n = [], [], 0, 0
        for p in files:
            x = load(p)
            y_hw, y_fl = hw(x).astype(float), fl(x)
            ok = np.abs(y_hw) < 32767
            clamped += int((~ok).sum()); n += ok.size
            err.append((y_hw - y_fl)[ok])
            sig.append((y_fl - y_fl.mean(axis=0))[ok])   # signal power without the DC part (gravity)
        e, s = np.concatenate(err), np.concatenate(sig)
        out.append({"comparison": name, "samples": n, "max |error| LSB": np.abs(e).max(),
                    "RMS error LSB": np.sqrt(np.mean(e**2)), "mean error LSB": e.mean(),
                    "SNR dB (AC signal / error)": 10 * np.log10(np.mean(s**2) / np.mean(e**2)),
                    "clamped samples": clamped})
    return pd.DataFrame(out).set_index("comparison")


# ---------------------------------------------------------------- 3. noise / distortion / delay
def band_power(y, lo, hi):
    fr, pw = signal.welch(y - y.mean(axis=0), fs=FS, nperseg=128, axis=0)
    m = (fr >= lo) & (fr <= hi)
    return pw[m].sum(axis=0)                         # per channel


def clamps(x):
    """True if the FIR or IIR output hits the int16 limit anywhere (gyro at full scale)."""
    return bool((np.abs(af.fir_board(x)) >= 32767).any() or (np.abs(af.iir_board(x)) >= 32767).any())


def noise_distortion(files):
    """Reference-free measures on real recordings (no 'clean' signal is assumed):
    - noise band 20-52 Hz: the gestures have < 1 % of their power there, so what is there is mostly
      sensor noise / vibration. Attenuation = power in / power out of that band.
      Recordings where the output clamps at int16 are left out: clamping is a non-linear cut that
      itself creates high frequencies.
    - idle recordings (hand held still, no gesture): std of the signal in / out.
    - gesture band 0.5-8 Hz (about 95 % of the gesture power): power out / in -> how much of the
      gesture is kept (0 dB = untouched)."""
    flt = {"FIR": af.fir_board, "IIR": af.iir_board}
    acc = {k: {"noise_in": 0, "noise_out": 0, "gest_in": 0, "gest_out": 0, "idle_in": [], "idle_out": []}
           for k in flt}
    skipped = 0
    for p in files:
        x = load(p)
        if clamps(x):
            skipped += 1
            continue
        is_idle = p.stem.endswith("idle")
        for k, f in flt.items():
            y = f(x)
            a = acc[k]
            a["noise_in"] += band_power(x, F_STOP, FS / 2); a["noise_out"] += band_power(y, F_STOP, FS / 2)
            a["gest_in"] += band_power(x, 0.5, 8); a["gest_out"] += band_power(y, 0.5, 8)
            if is_idle:
                a["idle_in"].append((x - x.mean(axis=0)).std(axis=0))
                a["idle_out"].append((y - y.mean(axis=0)).std(axis=0))
    rows = []
    for k, a in acc.items():
        for grp, cols in (("gyro", slice(0, 3)), ("accel", slice(3, 6))):
            i_in, i_out = np.mean(a["idle_in"], axis=0)[cols].mean(), np.mean(a["idle_out"], axis=0)[cols].mean()
            rows.append({
                "filter": k, "sensor": grp,
                "noise band 20-52 Hz attenuation dB": 10 * np.log10(a["noise_in"][cols].sum() / a["noise_out"][cols].sum()),
                "idle std in -> out (LSB)": f"{i_in:.0f} -> {i_out:.0f}",
                "idle reduction dB": 20 * np.log10(i_in / i_out),
                "gesture band 0.5-8 Hz gain dB": 10 * np.log10(a["gest_out"][cols].sum() / a["gest_in"][cols].sum()),
            })
    df = pd.DataFrame(rows).set_index(["filter", "sensor"])
    df.attrs["skipped"] = skipped
    return df


def shape_distortion(files):
    """Waveform distortion in the gesture band: the filter output is compared with the input after
    removing (a) the delay and (b) the noise band. Both signals are first band-limited to 0-8 Hz with
    the same zero-phase reference low-pass, so only what the filter changes INSIDE the gesture band
    counts. Distortion = residual power / signal power (dB, lower is better).
    Idle recordings are skipped (no gesture to align)."""
    ref_sos = signal.butter(6, 8.0, fs=FS, output="sos")
    out = {}
    for k, f, d in (("FIR", af.fir_board, 9), ("IIR", af.iir_board, None)):
        lags, res, sig = [], 0.0, 0.0
        for p in files:
            if p.stem.endswith("idle"):              # no gesture -> nothing to align
                continue
            x = load(p).astype(float)
            y = f(load(p)).astype(float)
            xb = signal.sosfiltfilt(ref_sos, x - x.mean(axis=0), axis=0)
            yb = signal.sosfiltfilt(ref_sos, y - y.mean(axis=0), axis=0)
            # best delay over all channels (cross-correlation), 0..30 samples
            cc = [np.sum(xb[: len(x) - L] * yb[L:]) for L in range(31)]
            L = int(np.argmax(cc))
            lags.append(L)
            a, b = xb[50: len(x) - L - 50], yb[50 + L: len(x) - 50]
            res += np.sum((b - a) ** 2); sig += np.sum(a ** 2)
        out[k] = {"measured delay median ms": 1e3 * np.median(lags) / FS,
                  "measured delay range ms": f"{1e3 * min(lags) / FS:.0f} .. {1e3 * max(lags) / FS:.0f}",
                  "gesture-band distortion dB": 10 * np.log10(res / sig)}
    return pd.DataFrame(out).T


if __name__ == "__main__":
    files = train_files()
    print(len(files), "training recordings")
    pd.set_option("display.width", 200)
    fr, mp = spectrum(files)
    print(power_marks(fr, mp).round(2))
    print(response_table().round(2).T)
    print(fixed_vs_float(files).round(3))
    print(noise_distortion(files).round(2))
    print(shape_distortion(files).round(2))


# ---------------------------------------------------------------- 4. deployment choice
def recognition_table():
    """Validation accuracy (mean +- std over seeds 1-3, train_all.py) for every network and filter,
    plus the test accuracy of the deployed model measured on the FPGA (results/fpga/)."""
    import torch
    rows = []
    fpga = pd.read_csv(HERE / "results/fpga/summary_test.csv").set_index("variant")
    for net in ("cnn", "snn"):
        for filt in ("raw", "fir", "iir"):
            v = [torch.load(HERE / f"models/runs/{net}_{filt}_s{s}.pt", map_location="cpu",
                            weights_only=False)["val_acc"] for s in (1, 2, 3)]
            rows.append({"network": net.upper(), "filter": filt.upper(),
                         "val % mean": np.mean(v), "val % std": np.std(v, ddof=1), "val % best seed": max(v),
                         "FPGA test % (deployed)": fpga.loc[f"{filt}_{net}", "fpga_acc_%"]})
    return pd.DataFrame(rows).set_index(["network", "filter"])
