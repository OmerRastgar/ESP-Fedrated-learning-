# What each firmware prints to serial today (no code changed)

**Describes the original firmware, before the evaluation changes. The current log format is in `PROTOCOL.md`.**

Checked in the copies under `evaluation/`. Line numbers refer to those copies.
Yes = printed, no = not printed. "Partial" notes what is missing.

| Metric | S1 cloud (`main.cpp`) | S2 FL + TFLite (`V2.ino`) | S3 FL + RTOS (`main.cpp`) |
|---|---|---|---|
| Inference time per sample | Yes, TFLite only, us (805) | Yes, hand-written and TFLM, us (843, 854), plus speedup line (860) | Yes, TFLite and manual, us (1005, 1025, 1299, 1321) |
| Free heap at inference | Yes (805) | No | Yes (1005, 1025) |
| Task stack high-water | Yes: network 592, collect 701, inference 815 | No | Yes: network 1055, training 1145, inference 1329 |
| Free heap elsewhere | Yes, with stack lines | No | Yes, with stack lines |
| TFLM arena used | No (only model size 516, 551) | Yes (609, 860) | No (only model size 834, 869) |
| Training time per epoch | Not applicable | **No** (loss only, 812) | Yes, ms (941, 1210) |
| Total local training time | Not applicable (collection total ms, 757) | **No** | Yes, ms (974, 1249) |
| Upload latency | Yes, HTTP POST ms (366) | **No** | Yes (971, and POST ms 596) |
| Model download latency | Partial: HTTP GET ms (322); the `.tflite` fetch has no timer (475-516) | **No** (419, 575 print size only) | Yes (885, GET ms 552) |
| Bytes transferred | Yes for GET (322); model bytes (516) | Partial: model bytes only (575) | Yes for GET (552); model bytes (834) |
| Cloud build and train time | No: the server prints steps, no durations (edgeimpulse_serevr.py) | Not applicable | Not applicable |
| FL round or aggregation time | Not applicable | No (server prints heartbeat only) | No (server prints heartbeat and cooldown only) |
| Minimum free heap (`esp_get_minimum_free_heap_size`) | No | No | No |
| Sampling jitter or missed samples | No | No | No |
| Energy | No | No | No |
| Flash and static RAM | From the build output only | From the build output only | From the build output only |

## Corrections to what we assumed

- **S1 already prints heap and stack** (network, collect and inference tasks). S2 is the one that prints neither.
- S3 is the most complete and can be the reference for how the others should look.

## Other things found

- S2 sends a benchmark report to the server over Wi-Fi every 20 inferences (`BENCHMARK_REPORT_EVERY_N`, line 72; POST at 732). This in-band reporting is separate from serial and loads the device.
- Printed heap is the free heap at that moment, not the minimum seen. No firmware reports the minimum.
- Servers have no round duration, per-request timing or file logging; S1's server prints progress but no durations.

## Gaps to close, smallest change first (not started)

1. S2: add free heap and stack high-water to its existing log points.
2. S2: add epoch time, total training time, upload latency and model download latency, using `millis()` or `micros()` like S3.
3. S1 and S3: print TFLM arena used after init.
4. All: print minimum free heap with the heap lines.
5. S1 `.tflite` download: add a timer around the fetch.
6. Server side (all): add a timestamped log line per request and per round (this runs on the PC, so no device bias).
7. Later: sampling timestamps for jitter; energy.

Each step is a separate, small, print-only addition, checked on its own so behaviour does not change.
