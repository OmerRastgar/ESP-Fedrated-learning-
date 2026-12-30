# Evaluation copies (S1, S2, S3)

These started as copies of the tested code in the repository root and were then changed to run under identical conditions. The originals in the root are unchanged, so `git diff --no-index` against them shows every change. See `PROTOCOL.md` for conditions, running and log format.

- `common/`: shared header and server log helper. Edit only here, then run `python tools/check_conditions.py --sync`.
- `tools/check_conditions.py`: checks that the three systems match.
- `tools/test_servers.py`: runs each server against two simulated nodes.

| Folder | System | Client firmware | Server | Source in repo root |
|---|---|---|---|---|
| S1 | Cloud (Edge Impulse) | `esp32_edgeimpulse/` | `edgeimpulse_serevr.py` | same names; `.env.example` for the API key placeholder |
| S2 | FL, weights only, no RTOS tasks | `FL_client_esp32_V2/FL_client_esp32_V2.ino` (Arduino, hand-written forward pass; TFLite compiled out by `EVAL_S2_TFLITE 0`) | `fl_server 2.py` | `FL_client_esp32_V2/`, `fl_server 2.py` |
| S3 | FL + RTOS + gateway | `FL_client_esp32_tflite/` (ESP-IDF, three FreeRTOS tasks); `.pio` build folder left out | `fl_server.py`, `tflite_model_manager.py`, `tflite_models/` | same names |

Not copied: `FL_client_esp32/`, `FL_client_esp32_modular/`, `FL_client_esp8266/`, `fl_server 1.py`, `test.py` (older or auxiliary). `FL_client_esp32_modular/` is the alternative for S2 if V2 is not the right one.

## Measurement protocol (agreed so far)

- 5 subjects, 5 folds: each subject is the test set once, the other 4 are training. Per subject, each class is recorded for 60 s (300 samples at 5 Hz); 5 subjects x 4 classes x 300 = 6,000 rows.
- Accuracy and confusion matrices are computed on the host from the recorded raw data. Hardware is used for latency, memory and on-device parity on one fold.
- Latency, memory and timing come from the **serial output only**, captured by a PC logger into plain log files. No extra reporting code that sends measurements over Wi-Fi, so the device is not loaded or biased by the measurement. Later the logs are parsed into SQLite.
- Dry runs: every run is tagged `dry` or `official` in its file name and folder (`logs/dry/`, `logs/official/`). Dry runs are kept, then filtered out of the analysis so only the 5 official repeats count.
- Energy: estimated from state current x time for now; PPK2 later.
