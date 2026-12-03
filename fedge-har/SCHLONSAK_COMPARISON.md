# Schlonsak et al. (iWOAR 2025) vs FedEdge-HAR: format and measurement gaps

## How their paper is built (the format to follow)
1. Abstract with the full result chain (92.8% LOSO, 54 ms, 555 ms worst case, +2.24 mA, 2 h with zero frame loss, jitter < 2 ms).
2. Introduction: gap -> three numbered contributions, each tied to something measured ("timing-energy-accuracy triad").
3. Related work: three subsections (insoles, edge AI on MCUs, RTOS in wearables).
4. System design: hardware (exact board, clock, PSRAM, flash, sensors) + photos; data acquisition (subjects, activities, sampling rate with justification, window, stride, split); model (architecture figure, optimiser, quantisation, deployment pipeline); RTOS (algorithm box, task table with core/priority/rate, schedule figure).
5. Evaluation, always the same proof pattern:
   - accuracy: LOSO cross-validation + confusion matrix, then the same number measured ON the device with unseen participants (host vs device parity);
   - scheduling: verified from logs (20 Hz kept, window triggers after 10 readings, BLE only after inference);
   - latency: timestamps around the inference call; end-to-end = window + inference;
   - energy: Nordic PPK2, an incremental ladder of firmware configurations (baseline -> +FreeRTOS -> +model -> +display off), mean/max current, % change, current-trace screenshots, battery-life estimate;
   - memory: model size before/after quantisation, static RAM and flash of firmware as % of device (baseline vs final).
6. Discussion and limitations (honest list), conclusion with outlook.

## Their results and what we must measure to compare

| Their result | How they measured | Our status | What we need to measure |
|---|---|---|---|
| Sampling 20 Hz, jitter < 2 ms, 0 missed samples, 2 h continuous | serial-output logs | 5 Hz, vTaskDelay inside training task, no data | Same 2 h run with inference + FL training + Wi-Fi active; sampling at 20 Hz; jitter (mean, std, max) and missed-sample count; use logic analyser or esp_timer timestamps, which is stronger than serial logs |
| Inference 54 ms (mean) | timestamps around Invoke() | 70/450 us (MLP, repo notes say 0.2/0.3 ms) | Mean, p99, max inference latency over N runs, idle and while training/Wi-Fi active. Models differ in size, so compare the load effect, not the absolute value |
| End-to-end latency ~555 ms (500 ms window + 54 ms + queue) | derived, not measured | no window, single snapshot | Sensor-read to class-output latency measured on device; and FL-specific: time per round, time from aggregation to updated model on a node |
| Energy: 159.06 / 150.24 / 152.48 / 102.48 mA, PPK2, whole system, 10 s windows | PPK2, 3.3 V, BLE on | 85/95/90 mA, no method | PPK2 traces for the same ladder: sensing only, +RTOS, +inference, +training turn, +Wi-Fi poll/upload (mean and max current, % change); energy per round; battery-life estimate for a stated duty cycle. State supply voltage and radio state |
| Radio duty: BLE < 7% | stated | Wi-Fi poll every 3 s | Radio-on duty cycle and bytes per poll/upload |
| Memory: model 866->304 KB, static RAM 86.36 KB (44.7%), flash 1213.77 KB (93.3%), baseline 17.8% RAM / 70.8% flash | PlatformIO | table of three paths, 2/10/15 KB FL figures not reconciled | Same ladder with idf.py size: baseline, +RTOS, +TFLM, +training, +Wi-Fi/HTTP; plus heap and stack high-water per task |
| Accuracy 92.8% LOSO (8 subjects, 7 classes) + on-device 92.76% | LOSOCV, then device on unseen participants | 160 samples, 82/82/85%, no subjects | LOSO over >= 10 subjects; host vs on-device accuracy; confusion matrix; per-subject spread and confidence interval (they give none) |
| Task table with core, priority, rate; "WCET" | claimed, mean only | table has no deadlines | Per-task mean, p99 and max execution time (esp_timer) and CPU use per core (FreeRTOS run-time stats) |

## What we can add that they lack (our advantage)
- Bare-metal vs RTOS comparison: they claim polling loops slip deadlines but never measure it. We still have the Arduino monolithic version, so run the same jitter and missed-sample test on both.
- Federated cost: time per round, bytes per round, accuracy vs rounds, centralised vs local vs FedAvg.
- Privacy ladder: the same configuration ladder extended with TLS, clipping + noise, secure aggregation.
- Subject-level variance and confidence intervals.

## Weak spots in their paper (do not copy)
- Jitter and scheduling verified only from serial logs; no distribution shown although the contributions promise "per-task jitter distributions".
- "WCET" promised but only mean inference time is given; worst case is a sum.
- Inconsistent numbers: end-to-end 554 vs 555 ms; Fig. 6 shows 55 ms end-to-end; abstract says +2.24 mA over a "100 mA baseline" but the table baseline is 159.06 mA (2.24 mA is full system minus RTOS-only); current axes labelled mAh.
- Cloud and smartphone latency in Fig. 6 come from the literature, not measurements; Dropout figure labelled "2".
- No repetitions, no per-subject variance.

## Cross-check with our paper
- Same-row comparisons are only fair on energy (whole board, PPK2/INA219), memory (idf.py size vs PlatformIO), and jitter definitions. Model size and sensor count differ, so absolute inference latency and accuracy are not comparable; compare overhead under load instead.
- Their board is ESP32-S3 at 240 MHz; ours is an ESP32 dev module. State both clearly or also run on an S3.
