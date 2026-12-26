"""Export the trained CNN and SNN to the Vitis HLS kernels.

Default (no arguments), as before:
Reads   models/cnn.pt, models/snn.pt              (saved by network_cnn.ipynb / network_snn.ipynb)
Writes  ../vitis_part/cnn/fpga_weights.h          quantized weights + normalization constants
        ../vitis_part/cnn/test_vectors.txt        test windows + PyTorch prediction/logits
        ../vitis_part/snn/fpga_weights.h
        ../vitis_part/snn/test_vectors.txt

One checkpoint (e.g. a train_all.py run) into any HLS component folder:
    .venv/Scripts/python.exe export_fpga.py --model cnn --ckpt models/runs/cnn_fir_s1.pt --out ../vitis_part/cnn_fir
The filter (raw / fir / iir) is taken from the checkpoint ("filter" key, default raw): the test
windows are read from recordings/<filter>/, i.e. the same data the network was trained on.

Test windows come from user C, who is held out of training in both notebooks.

The float reference below re-implements both networks with plain torch ops, exactly like the
notebook classes do (incl. snntorch's LIF: delayed reset by subtraction, spike when mem > 1),
so this script does not need the notebook code.

Run from py_code/:   .venv/Scripts/python.exe export_fpga.py
"""
import os

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_CNN = os.path.join(HERE, "..", "vitis_part", "cnn")
OUT_SNN = os.path.join(HERE, "..", "vitis_part", "snn")

TEST_USER = "C"     # held out of training in both notebooks
TEST_START = 78     # window start frame inside each 416-frame recording (one of the dataset windows)

# Fixed-point fractional bits; must match the typedefs in the HLS sources
W_FRAC = 14         # weights/biases: ap_fixed<16,2>
MEAN_FRAC = 14      # CNN mean:       ap_fixed<32,18>
ISTD_FRAC = 32      # CNN 1/std:      ap_ufixed<24,-8>
TH_FRAC = 10        # SNN delta-encoding threshold in raw units: ap_fixed<32,22>


# ----------------------------------------------------------------------------- helpers
def quant(x, frac):
    """Round to the fixed-point grid with `frac` fractional bits (exactly representable in C)."""
    return np.round(np.asarray(x, dtype=np.float64) * 2.0 ** frac) / 2.0 ** frac


def c_array(name, ctype, arr, frac):
    arr = quant(arr, frac)
    dims = "".join(f"[{d}]" for d in arr.shape)

    def fmt(a):
        if a.ndim == 1:
            return "{" + ", ".join(repr(float(v)) for v in a) + "}"
        return "{\n" + ",\n".join(fmt(s) for s in a) + "}"

    return f"static const {ctype} {name}{dims} = {fmt(arr)};\n\n"


def load_test_windows(win, filt="raw"):
    ROOT = os.path.join(HERE, "recordings", filt)
    X, Y = [], []
    for folder in sorted(os.listdir(ROOT)):
        if not folder.startswith(TEST_USER) or "free" in folder:
            continue
        for file in sorted(os.listdir(os.path.join(ROOT, folder))):
            data = pd.read_csv(os.path.join(ROOT, folder, file), skiprows=1).to_numpy()[:, 1:]
            X.append(data[TEST_START:TEST_START + win])
            Y.append(file.split("_")[-1].split(".")[0])
    return np.stack(X).astype(np.int64), Y        # (N, win, 6) raw int16 values


def write_vectors(path, X, labels, preds, logits):
    """One block per window: '# label pred logit0..logit4', then 1 line of win*6 raw ints
    in BRAM order (frame-major: Gx Gy Gz Ax Ay Az of frame 0, then frame 1, ...)."""
    with open(path, "w") as f:
        f.write(f"{len(X)} {X.shape[1]}\n")
        for x, y, p, lo in zip(X, labels, preds, logits):
            f.write(f"# {y} {p} " + " ".join(f"{v:.6f}" for v in lo) + "\n")
            f.write(" ".join(str(int(v)) for v in x.reshape(-1)) + "\n")


# ----------------------------------------------------------------------------- float references
def cnn_forward(sd, xn):
    """xn: (B, 6, T) normalized. Same as MyNetwork in network_cnn.ipynb."""
    a = F.max_pool1d(F.relu(F.conv1d(xn, sd["net.0.weight"], sd["net.0.bias"], padding=2)), 4)
    a = F.max_pool1d(F.relu(F.conv1d(a, sd["net.3.weight"], sd["net.3.bias"], padding=2)), 4)
    a = F.relu(F.conv1d(a, sd["net.6.weight"], sd["net.6.bias"], padding=2))
    return F.linear(a.mean(2), sd["net.10.weight"], sd["net.10.bias"])


def snn_forward(sd, ck, xn):
    """xn: (B, 6, T) normalized. Same as MySNN in network_snn.ipynb."""
    th, ds, beta, beta_out = ck["threshold"], ck["downsample"], ck["beta"], ck["beta_out"]
    x = xn[:, :, ::ds]
    ref = x[:, :, 0].clone()
    mem1 = torch.zeros(x.shape[0], sd["fc1.weight"].shape[0])
    mem2 = torch.zeros(x.shape[0], sd["fc2.weight"].shape[0])
    mem3, acc = 0, 0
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
    return acc / T


# ----------------------------------------------------------------------------- export
def header_top(guard, ck, extra):
    names = sorted(ck["name2label"], key=ck["name2label"].get)
    s = f"// GENERATED by py_code/export_fpga.py - do not edit by hand\n#ifndef {guard}\n#define {guard}\n\n"
    s += f"#define WIN {ck['win']}             // frames per window\n#define N_AXES 6           // Gx Gy Gz Ax Ay Az\n"
    s += f"#define N_CLASSES {ck['n_classes']}\n// classes: " + ", ".join(f"{i}={n}" for i, n in enumerate(names)) + "\n"
    s += extra + "\n"
    return s


def export_cnn(ckpt=os.path.join(HERE, "models", "cnn.pt"), out=OUT_CNN):
    ck = torch.load(ckpt, weights_only=False, map_location="cpu")
    filt = ck.get("filter", "raw")
    sd = {k: v.float() for k, v in ck["model_state"].items()}
    mean, std = np.asarray(ck["mean"]), np.asarray(ck["std"])

    h = header_top("CNN_FPGA_WEIGHTS_H", ck, f"// from {os.path.basename(ckpt)}, filter {filt}, val acc {ck['val_acc']:.1f}%\n")
    h += c_array("MEAN", "mean_t", mean, MEAN_FRAC)
    h += c_array("INV_STD", "istd_t", 1.0 / std, ISTD_FRAC)
    for name, key in [("C1", "net.0"), ("C2", "net.3"), ("C3", "net.6"), ("FC", "net.10")]:
        h += c_array(f"{name}_W", "w_t", sd[key + ".weight"].numpy(), W_FRAC)
        h += c_array(f"{name}_B", "w_t", sd[key + ".bias"].numpy(), W_FRAC)
    h += "#endif\n"
    open(os.path.join(out, "fpga_weights.h"), "w").write(h)

    X, labels = load_test_windows(ck["win"], filt)
    xn = torch.tensor(((X - mean) / std).transpose(0, 2, 1), dtype=torch.float32)
    with torch.no_grad():
        logits = cnn_forward(sd, xn).numpy()
    preds = logits.argmax(1)
    y = np.array([ck["name2label"][n] for n in labels])
    write_vectors(os.path.join(out, "test_vectors.txt"), X, y, preds, logits)
    print(f"CNN {filt} -> {out}: header + {len(X)} test windows written, PyTorch accuracy on them {100 * (preds == y).mean():.1f}%")


def export_snn(ckpt=os.path.join(HERE, "models", "snn.pt"), out=OUT_SNN):
    ck = torch.load(ckpt, weights_only=False, map_location="cpu")
    filt = ck.get("filter", "raw")
    sd = {k: v.float() for k, v in ck["model_state"].items()}
    mean, std = np.asarray(ck["mean"]), np.asarray(ck["std"])
    ds, T = ck["downsample"], ck["win"] // ck["downsample"]
    assert ck["beta"] == 1 - 1 / 16 and ck["beta_out"] == 1 - 1 / 64, "HLS uses shifts for beta: 15/16 and 63/64"
    assert T & (T - 1) == 0, "T_STEPS must be a power of 2 (logits = acc >> log2(T))"
    layers = sorted({k.split(".")[0] for k in sd if k.endswith(".weight")})
    assert layers == ["fc1", "fc2", "fc3"], (f"SNN has layers {layers}: the HLS kernel (snn_mlp.cpp) is written for exactly "
                                             "2 hidden LIF layers (fc1, fc2) + output fc3")

    extra = (f"#define DOWNSAMPLE {ds}\n#define T_STEPS {T}       // = WIN / DOWNSAMPLE\n"
             f"#define LOG2_T {int(np.log2(T))}\n#define N_IN {2 * 6}          // 6 UP + 6 DOWN spike channels\n"
             f"#define HIDDEN {sd['fc1.weight'].shape[0]}\n"
             f"// from {os.path.basename(ckpt)}, filter {filt}, val acc {ck['val_acc']:.1f}%, encoding threshold {ck['threshold']} std\n")
    h = header_top("SNN_FPGA_WEIGHTS_H", ck, extra)
    # Delta encoding works the same in raw units: x_n - ref_n >= th  <=>  x - ref >= th * std
    h += "// delta-encoding threshold per channel, in raw sensor units (= threshold * std)\n"
    h += c_array("TH_RAW", "ref_t", ck["threshold"] * std, TH_FRAC)
    for name in ["fc1", "fc2", "fc3"]:
        h += c_array(f"{name.upper()}_W", "w_t", sd[name + ".weight"].numpy(), W_FRAC)
        h += c_array(f"{name.upper()}_B", "w_t", sd[name + ".bias"].numpy(), W_FRAC)
    h += "#endif\n"
    open(os.path.join(out, "fpga_weights.h"), "w").write(h)

    X, labels = load_test_windows(ck["win"], filt)
    xn = torch.tensor(((X - mean) / std).transpose(0, 2, 1), dtype=torch.float32)
    with torch.no_grad():
        logits = snn_forward(sd, ck, xn).numpy()
    preds = logits.argmax(1)
    y = np.array([ck["name2label"][n] for n in labels])
    write_vectors(os.path.join(out, "test_vectors.txt"), X, y, preds, logits)
    print(f"SNN {filt} -> {out}: header + {len(X)} test windows written, PyTorch accuracy on them {100 * (preds == y).mean():.1f}%")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "snn"])
    ap.add_argument("--ckpt", help="checkpoint .pt (e.g. models/runs/cnn_fir_s1.pt)")
    ap.add_argument("--out", help="HLS component folder to write fpga_weights.h + test_vectors.txt into")
    a = ap.parse_args()
    if a.model is None:                       # old behaviour: notebook checkpoints -> vitis_part/cnn, snn
        export_cnn()
        export_snn()
    else:
        assert a.ckpt and a.out, "--model needs --ckpt and --out"
        (export_cnn if a.model == "cnn" else export_snn)(os.path.abspath(a.ckpt), os.path.abspath(a.out))
