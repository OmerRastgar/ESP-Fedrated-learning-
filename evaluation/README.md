# Evaluation copies (S1, S2, S3)

Rule: every file here is a byte-identical copy of the tested code in the repository root. Do not edit these copies until the measurement approach is agreed. Verified with `cmp` after copying.

| Folder | System | Client firmware | Server | Source in repo root |
|---|---|---|---|---|
| S1 | Cloud (Edge Impulse) | `esp32_edgeimpulse/` | `edgeimpulse_serevr.py` | same names; `.env.example` for the API key placeholder |
| S2 | FL + TFLite, no RTOS tasks | `FL_client_esp32_V2/FL_client_esp32_V2.ino` (Arduino, runs the hand-written and the TFLite forward pass) | `fl_server 2.py` | `FL_client_esp32_V2/`, `fl_server 2.py` |
| S3 | FL + RTOS + gateway | `FL_client_esp32_tflite/` (ESP-IDF, three FreeRTOS tasks); `.pio` build folder left out | `fl_server.py`, `tflite_model_manager.py`, `tflite_models/` | same names |

Not copied: `FL_client_esp32/`, `FL_client_esp32_modular/`, `FL_client_esp8266/`, `fl_server 1.py`, `test.py` (older or auxiliary). `FL_client_esp32_modular/` is the alternative for S2 if V2 is not the right one.

## Measurement protocol (agreed so far)

- 5 subjects, 5 folds: each subject is the test set once, the other 4 are training. Per subject, each class is recorded for 60 s (300 samples at 5 Hz); 5 subjects x 4 classes x 300 = 6,000 rows.
- Accuracy and confusion matrices are computed on the host from the recorded raw data. Hardware is used for latency, memory and on-device parity on one fold.
- Latency, memory and timing come from the **serial output only**, captured by a PC logger into plain log files. No extra reporting code that sends measurements over Wi-Fi, so the device is not loaded or biased by the measurement. Later the logs are parsed into SQLite.
- Dry runs: every run is tagged `dry_run` or `official` in its file name and folder (`logs/dry_run/`, `logs/official/`). Dry runs are kept, then filtered out of the analysis so only the 5 official repeats count.
- Energy: estimated from state current x time for now; PPK2 later.

## Things to resolve before touching the code

1. S2 sends benchmark reports over Wi-Fi (`/benchmark_report`, every 20 inferences). This is the in-band reporting we want to avoid for the measurement runs. Decide whether to leave it as is and ignore it, or disable it in a separate copy.
2. Inventory what each firmware already prints to serial (inference time, epoch time, heap) before adding anything.
3. S1 and S3 hard-code or read credentials (`main.cpp` Wi-Fi and server IP; Edge Impulse key via `.env`). Keep keys out of shared logs and the database.
4. `requirements.txt` lists flask, requests and python-dotenv only. The servers also import numpy, matplotlib and (S3) tensorflow.
5. S1 needs the Edge Impulse project settings (input shape and window) to match what S2 and S3 feed their model.
