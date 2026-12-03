# Round 4: extract the SAME metrics from every paper (NotebookLM)

Purpose: fill the "Metrics reported in the literature" table and later the results comparison with numbers, one fixed template per paper.

```
Use only my sources. If a value is absent write NOT FOUND. Never guess. Give page or table for each value, and keep the paper's own units.

For EACH of these papers: Llisterri Gimenez; TinyFedTL (Kopparapu); TIFeD (Colombo); TinyCFL (Ibrar); Tanovic and Mezei; Schlonsak (insole); Kang 2024; Kang 2025; Shalby (Dendron); Craighero; Hayajneh; Conv-ScaleNet (Ting); Haseeb; TCP-HAR (Sacco); Bock; Chen; FLEdge; fill this template:

1. Dataset and protocol: dataset name, sampling rate (Hz), window length, validation scheme (random split / k-fold / leave-one-subject-out / other), number of seeds or runs, whether confidence intervals or significance tests are reported.
2. Accuracy: accuracy %, macro-F1 or F1 (say which averaging), per-class results reported (yes/no).
3. Convergence: rounds to converge or number of rounds trained, local epochs, learning rate.
4. Timing: inference latency (value, unit, mean or worst case), training time (per epoch or round), end-to-end latency, jitter, deadline misses.
5. Memory: RAM, flash, peak heap or stack (KB), model parameters or size.
6. Energy: current (mA), power (mW), energy per inference or round (mJ or J), supply voltage, whether radio was on, measurement instrument.
7. Communication: bytes per round up and down, payload format (JSON/CBOR/binary), round-trip time, quantisation or compression used.
8. Privacy: attack evaluated (label leakage / membership inference / reconstruction), attack accuracy/AUC/recall, defence evaluated (DP, secure aggregation, TLS), accuracy cost, defence overhead (time, RAM, energy).
9. Hardware: board/MCU, clock speed, RTOS or bare metal.

Output one compact table per paper in this exact row order. At the end, list every metric where two or more papers report different units or definitions (for example mAh vs mA, accuracy vs F1, window length) so I can normalise them.
```

After the answer: I fill Table "Metrics reported in the literature" with real values and add a results comparison table, and I flag every comparison that is not like-for-like.
