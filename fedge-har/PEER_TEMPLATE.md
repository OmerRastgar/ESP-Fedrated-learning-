# Peer paper template: fill one per paper, then score similarity

## Part 1: parameters to fill (one row each)

| # | Group | Parameter | Answer format |
|---|---|---|---|
| 1 | Task | Task and application | free text |
| 2 | Task | Sensor type and placement | e.g. 6-axis IMU, wrist |
| 3 | Task | Sampling rate | Hz |
| 4 | Task | Window length and stride | seconds or samples |
| 5 | Task | Classes | number and names |
| 6 | Task | Subjects or users | number |
| 7 | Task | Samples per subject or per node | number |
| 8 | Task | Dataset | public name or own data |
| 9 | Model | Model type | MLP / CNN / LSTM / autoencoder / other |
| 10 | Model | Layers and sizes | e.g. 9-16-8-4 |
| 11 | Model | Parameter count | number |
| 12 | Model | Numeric precision | float32 / int8 / bfloat16 |
| 13 | Device | MCU or board | name |
| 14 | Device | CPU clock | MHz |
| 15 | Device | RAM and flash | KB |
| 16 | Device | RTOS | name, or none (bare metal / Arduino) |
| 17 | Device | Training on MCU | yes / no / partial |
| 18 | Device | Training scope | full network / last layer / other |
| 19 | Device | Training algorithm | SGD / Adam / other, momentum, clipping |
| 20 | Device | Learning rate, epochs, batch size | numbers |
| 21 | Device | Inference on MCU | yes / no |
| 22 | Device | Training and inference at the same time | yes / no / not stated |
| 23 | FL | Federated learning used | yes / no |
| 24 | FL | Aggregation algorithm | FedAvg / other |
| 25 | FL | Number of real nodes (not simulated) | number |
| 26 | FL | Rounds and local epochs per round | numbers |
| 27 | FL | Data split across nodes | IID / non-IID, how |
| 28 | FL | Transmission medium and protocol | Wi-Fi HTTP / BLE / serial / other |
| 29 | FL | Payload format and bytes per round | JSON / binary, bytes |
| 30 | FL | Security on the link | TLS / none / other |
| 31 | Eval | Validation scheme | random split / k-fold / leave-one-subject-out / other |
| 32 | Eval | Accuracy or F1 value | number, which metric, which averaging |
| 33 | Eval | Baselines compared | centralised / local only / other FL |
| 34 | Eval | Repeats, seeds, confidence intervals | number or none |
| 35 | Perf | Inference latency | value, unit, mean or worst case |
| 36 | Perf | Training time | per sample / epoch / round / run |
| 37 | Perf | Round time and upload/download time | seconds |
| 38 | Perf | Current or power | value, voltage, instrument, whole board or chip, radio on or off |
| 39 | Perf | Energy per inference or update | mJ or uJ |
| 40 | Perf | Memory | peak RAM, flash, KB |
| 41 | Perf | Jitter, deadline misses, worst-case time | value or not reported |
| 42 | Privacy | Privacy statement or attack | quote |

## Part 2: RAG prompt (run once per paper)

```
Use only my sources. Work on ONE paper: [PAPER NAME].
For each parameter below output a table with columns:
Parameter | Value | Page | Exact quote | Stated or Inferred.
Rules:
- Write NOT STATED if the paper does not give it. Write NOT APPLICABLE if it cannot apply (for example nodes in a single-device paper).
- Never guess and never fill from other papers.
- Stated means the value appears in the text, a table or a figure label. Inferred means you calculated or deduced it; say how.
- Keep the paper's own units and wording for the quote.
- If two places in the paper disagree, give both and the pages.
Parameters: [paste rows 1 to 42 from Part 1]
At the end, answer in one line each: (1) Is the NN trained on the microcontroller itself? (2) Do two or more physical nodes take part? (3) Is an RTOS named? (4) Is the input motion sensor data?
```

## Part 3: similarity score (decide which papers are close)

Score one point for each condition, taken only from Stated answers.

| # | Condition | Parameters used |
|---|---|---|
| S1 | Full network trained on the MCU | 17, 18 |
| S2 | Inference on the same MCU | 21 |
| S3 | ESP32 or other Xtensa chip | 13 |
| S4 | Small dense model, about 10,000 parameters or fewer | 10, 11 |
| S5 | Federated learning with at least 2 real nodes | 23, 25 |
| S6 | RTOS named | 16 |
| S7 | Motion sensor input (IMU, accelerometer) | 2 |
| S8 | Wi-Fi or HTTP transmission | 28 |

| Score | Use in the paper |
|---|---|
| 6 to 8 | Direct peer: compare accuracy, time, energy and bytes |
| 4 to 5 | Partial peer: compare only metrics whose conditions match |
| 0 to 3 | Method reference or background only |

Also record, per paper, which metric rows (32 to 41) are Stated, so we know which comparisons are possible.
