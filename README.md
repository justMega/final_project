# FPGA-accelerated hand-gesture recognition: CNN vs SNN

Classifies hand-drawn gestures (circle, square, triangle, stroke, idle) from a hand-held IMU on a
PYNQ-Z2 (Zynq-7020). A CNN and a spiking network (SNN) run in the programmable logic, each with raw,
FIR-filtered or IIR-filtered input, and can be swapped at runtime with Dynamic Function eXchange (DFX).

SDU Mini Project 2026.

## Results

User C was held out of training: 700 test windows, run on the board.

| | CNN | SNN |
|---|---|---|
| Test accuracy, raw / FIR / IIR | 97.7 / 96.1 / 96.7 % | 88.4 / 87.0 / 86.6 % |
| Agreement with PyTorch | 100 % | 99.86 % |
| Latency per window | 1.48 ms | 13.75 ms |
| LUT / FF / BRAM36 / DSP (raw variant) | 2,083 / 2,562 / 8 / 6 | 2,613 / 2,828 / 6.5 / 0 |

Freestyle drawing (22-28 %) is no better than a constant guess (25 %): the models learned the cued way of
drawing. All tables: [comparison.md](py_code/results/comparison/comparison.md).

## Layout

| Folder | Content |
|---|---|
| `py_code/` | recording, filtering, training, evaluation and board-test scripts |
| `py_code/recordings/` | dataset: 480 recordings as `raw`, `fir` and `iir`; users are coded A-D |
| `py_code/models/runs/` | trained weights, 3 seeds per configuration |
| `py_code/results/` | software, FPGA, live and robustness results |
| `vitis_part/` | HLS kernels (`cnn*`, `snn*`, `iir_filter`) and PS applications |
| `vivado_part/` | main Vivado project, build scripts, bitstreams for the six-variant test |
| `vivado_live/` | Vivado project and bitstreams for the live system |
| `docs/` | report, recording protocol, video script |

Generated Vivado/Vitis output is not in the repository.

## Python

```
cd py_code
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

Run from `py_code/` with `.venv/Scripts/python.exe <script>`:

| Step | Script |
|---|---|
| Record the dataset | `capture_data.py --user A --block b1 --hand R` |
| Make the bit-exact FIR/IIR copies | `apply_filters.py` |
| Train | `train_all.py --model cnn --filters raw fir iir --seeds 1 2 3` (same for `snn`) |
| Evaluate in software | `evaluate_all.py --runs` |
| SNN threshold study | `snn_tradeoff.py` |
| Export weights to HLS | `export_fpga.py --model cnn --ckpt models/runs/cnn_fir_s1.pt --out ../vitis_part/cnn_fir` |
| Test all variants on the board | `fpga_test.py --port COM5` |
| Live recognition | `fpga_live.py --port COM5 --filter iir --net cnn` |
| Response time, robustness | `response_time.py`, `robustness.py` |
| Comparison tables and figures | `compare_models.py` |

`network_cnn.ipynb`, `network_snn.ipynb` and `filter.ipynb` show the same models and the filter design step by step.

## Hardware

Built with Vivado / Vitis 2026.1 and the PYNQ-Z2 board files. The bitstreams are included; the PS
applications have to be built.

1. **HLS kernels.** In Vitis, run synthesis and packaging for each component in `vitis_part/` (`cnn`,
   `cnn_fir`, `cnn_iir`, `snn`, `snn_fir`, `snn_iir`, `iir_filter`). The block designs use these packaged IPs.
2. **Bitstreams (optional).** Open the `.xpr` project and generate the block-design output products.
   `vivado_part/scripts/rebuild_dfx.tcl` rebuilds the six test variants, and `live_build.tcl` the live design.
3. **Live application.** From `vitis_part/`: `vitis -s make_live_app.py`, then from `imu_live_src/`:
   `xsdb run_on_board.tcl`. Then start `fpga_live.py`.
4. **Six-variant test.** Create a platform named `nn_test` from `vivado_part/data_test_raw_wrapper.xsa`, build
   `nn_tet_app`, then run `xsdb run_on_board.tcl` from its folder. Then start `fpga_test.py`.
