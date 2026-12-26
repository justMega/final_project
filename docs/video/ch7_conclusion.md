## Chapter 7 — Conclusion and limitations  (14:00 – 15:00, ~160 words)

### 7.1 Preferred model for this setup  (~20 s)
**On screen:** Summary slide "CNN vs SNN on the Zynq-7020, user C, 700 test windows". Two columns, CNN highlighted: FPGA accuracy raw / FIR / IIR (CNN 97.7 / 96.1 / 96.7 %, SNN 88.4 / 87.0 / 86.6 %); latency per window (1.48 ms vs 13.75 ms); LUT (2,083 vs 2,613); DSP (6 vs 0); energy per classification (about 71 µJ vs about 522 µJ). Footnote: "power and energy: vectorless Vivado estimate, not measured".
**Narration:**
> For this tested setup I prefer the CNN: on the board it is about 9 to 10 points more accurate, about 9 times faster, uses fewer LUTs and, by the vectorless estimate, needs about 7 times less energy per classification, at the cost of 6 DSP slices.

### 7.2 Merit of the SNN and the live filter  (~18 s)
**On screen:** The same slide; the SNN cells "0 DSP" and the 45° tilt result (rotation about x and y: CNN 35–44 %, SNN 51–73 %) are marked. Below, a second line: "Live filter: IIR, group delay 36–66 ms vs FIR 92 ms, both about 42 dB attenuation in 20–52 Hz".
**Narration:**
> The SNN needs no DSPs and, because of the delta encoding, tolerates a tilted hand better; its sparse spikes would only save work in an event-driven datapath, which this kernel is not. The IIR remains the live filter because of its lower delay at equal attenuation.

### 7.3 Limitations and next steps  (~22 s)
**On screen:** Slide "Limitations → next steps", one line per item as it is spoken: "Freestyle 22–28 % (chance 20 %) → more varied recordings"; "False events on idle 15–35 % → confidence threshold or longer confirmation"; "Energy estimated only → measured power"; "4 users, 1 held out → more users"; "Dense SNN kernel → event-driven kernel". Then the end card: project title, "Report: [REPORT LINK]", "Code: [CODE LINK]" (replace with the real URLs before export).
**Narration:**
> Freestyle drawing is near chance, because the training data is too uniform; idle motion causes false events, which a confidence threshold or a longer confirmation run should reduce; energy is only estimated; and there are only 4 users.

> Next, I would record more varied data, implement an event-driven SNN kernel and measure power. Report and code are linked on the final slide.

**Hand-off:** This concludes the presentation.
