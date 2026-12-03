# Peer papers for on-device training (from NotebookLM verification round)

Source: pasted RAG extraction. Every value below still needs a check against the PDF.

## Closest match per metric

| Our metric | Best peer | Their value | Our setup | Gap |
|---|---|---|---|---|
| FL on ESP32, current | TinyCFL (Ibrar) | 85.09 mA training, 56.24 mA baseline, INA219, whole board | ESP32, 2 clients, 5 rounds | They use 4 clients, 150 rounds, 2 classes (fall/not fall) |
| Round time, bytes per round, upload/download | Llisterri | 7.12-8.55 s per round, 130 kB per client, 1.8 s up / 5.5 s down, 3 boards, 120 samples per board | 2 nodes, 160 samples per node, about 332 floats per upload | They use USB serial, not Wi-Fi |
| Per-sample update and inference, energy per update | Kang 2024 | 1.93 ms update, 39.76 ms inference, 1346 uJ (STM32F7) | Per-sample SGD on 332 parameters | Their update is dense layer only, on a frozen CNN |
| Why a small model | Craighero | 7.9-48.1 s per batch of 32, CNN, full backprop, 80 MHz | MLP | Supports our model choice, does not compare numbers |

## Facts that change how we describe the peers
- TinyCFL: the IMU is on a separate Arduino Nano 33 BLE Sense; the ESP32 trains. It uses SSL (WiFiClientSecure), so there is precedent for TLS cost. 2 classes only.
- TinyCFL Table IV labels current "mAh" and power "mWh". Read as mA and mW. 425.67 mW / 85.09 mA = 5.0 V, so the supply is probably 5 V (our inference, not stated).
- Llisterri uses keyword spotting (microphone, 16 kHz), not motion. Its learning rate 0.6 with momentum 0.9 is the same as TinyOL; ours is 0.01 without momentum.
- None of the four reports jitter, deadline misses or RTOS scheduling. All are sequential. Our RTOS and concurrency contribution has no peer here.

## Do not use (values look wrong)
- TinyCFL "0.250 ms to transmit at 660 mW": too short for a parameter upload.
- Craighero "2.65 mW": too low for a whole board running at 80 MHz.

## Our own values to measure (placeholders in Table peers)
Per-sample SGD time, per-sample inference, energy per update, time per 160-sample local run, round time, bytes per round, upload/download time, training current.
