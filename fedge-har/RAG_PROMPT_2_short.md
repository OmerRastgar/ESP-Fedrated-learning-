# Concise round-2 prompt (for NotebookLM)

Paste one block at a time if NotebookLM truncates. Each block is self-contained.

## Block 1 - missing papers and metadata
```
Use only my sources. If a fact is absent, write NOT FOUND. Never guess. Cite source and page for every fact.

1. Do my sources include (a) Kalabakov et al. on FL activity recognition, (b) FEDge-HAR / Rehman et al. 2024? If so, summarise what each does and does not do (MCU? RTOS? real-time evaluation? privacy evaluation?).
2. List every source that uses FreeRTOS/Zephyr/RTOS or reports deadlines, jitter or worst-case timing on a microcontroller. For each: RTOS, tasks/priorities, timing numbers, trains or only infers.
3. Give exact printed metadata (authors, title, venue, volume, pages/article no., year, DOI/arXiv) as BibTeX for: Craighero (STM32 personalization), Ibrar (TinyCFL), Colombo (TIFeD), files 2401.14056v1 and 2407.14154v2, Kopparapu (TinyFedTL), Ren (TinyOL). Print only fields that appear.
```

## Block 2 - numbers
```
Use only my sources. Absent = NOT FOUND. Give value, unit, page/table.

1. Llisterri Gimenez: FL rounds, local epochs, parameter count, bytes per round, time per round, RAM/flash, final accuracy.
2. TinyFedTL, TIFeD, TinyCFL, Tanovic and Mezei: model size, bytes sent, time, memory, energy/current, accuracy, number of clients.
3. CBOR paper: payload size and latency vs JSON.
4. Schlonsak: per-task timing or stack sizes.
5. WISDM and MotionSense window length and overlap; HAR70+ sampling rate.
6. Sampling rate used by each MCU HAR paper, and any quoted statement on the minimum sampling rate needed for HAR.
```

## Block 3 - protocol and costs
```
Use only my sources. Absent = NOT FOUND. Cite source and page.

1. Table for FL-HAR papers: client definition | non-IID method (Dirichlet alpha, label skew, per-subject) | #clients | rounds | local epochs | seeds / confidence intervals | leave-one-subject-out | FedAvg weighting.
2. Numbers on update compression/quantisation, serialisation (JSON vs CBOR), TLS/HTTPS overhead on constrained devices, secure aggregation or homomorphic encryption cost, and differential-privacy noise vs accuracy on sensor/HAR data.
```

## Block 4 - verify my draft claims
```
For each claim, quote the exact supporting sentence with page, or reply NOT SUPPORTED.
1. Conv-ScaleNet: F1 98.65% WISDM, 96.41% UCI-HAR, FedAvg, 36 and 30 clients.
2. Haseeb: 30 clients, 50% pruning + float16, global F1 0.6699, personalised 0.9914.
3. Schlonsak: ESP32-S3, FreeRTOS, 54 ms inference, 554 ms worst-case end-to-end, 86 KB RAM, 304 KB flash, 92.8% LOSO.
4. Bock: label reconstruction above 90%; advice to remove final-layer bias terms; LDP does not stop leakage on single-activity batches.
5. Chen: membership inference up to 92% across five datasets; L2 and dropout as defences.
6. Llisterri: three Arduino Nano 33 BLE Sense, keyword spotting, high bandwidth and long training time.
7. TinyCFL: ESP32, FedAvg, F1 92.81% sensor / 88.01% image, UP-Fall.
8. Aouedi: limitations of FL on low-power, low-compute devices such as wearable sensors.
```
