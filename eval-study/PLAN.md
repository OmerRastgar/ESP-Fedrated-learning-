# Evaluation study plan: cloud vs federated vs RTOS-gateway HAR on ESP32

Separate from the FedEdge-HAR framework paper (D:\latex\fedge-har). This study is a measurement paper: same data, same protocol, three systems, following the evidence style of Schlonsak et al. (LOSO accuracy, confusion matrix, latency, energy, memory).

## 1. The three systems

| ID | Name | What runs where | Code in repo | Status |
|---|---|---|---|---|
| S1 | Cloud baseline | Raw samples go to Edge Impulse, model trained and built in the cloud, `.tflite` downloaded to the ESP32, inference on device | `edgeimpulse_serevr.py`, `esp32_edgeimpulse/` | Exists |
| S2 | FL + TFLite | On-device training, FedAvg on a PC server, TFLite Micro inference | `FL_client_esp32_modular/` (Arduino), `generate_tflite_model.py` | Exists, confirm |
| S3 | FL + RTOS + local gateway | Same learning as S2, FreeRTOS tasks (network, training, inference), server moved to a local gateway | `FL_client_esp32_tflite/` (ESP-IDF), `fl_server.py` | Exists, gateway to set up |

Control for the accuracy comparison (not a deployed system):

| ID | Name | Purpose |
|---|---|---|
| H0 | Host centralised MLP | Same 9-16-8-4 MLP trained centrally on the PC. S1 uses Edge Impulse's own model, so S1 vs S2 mixes a model effect and an FL effect; H0 separates them. |

Key consequence: S2 and S3 run the same learning algorithm, so their accuracy should match. The S2 vs S3 accuracy comparison is a parity check; their real differences are latency, memory, energy and timing. Accuracy differences come from S1 vs S2/S3 (cloud vs FL) and H0 vs S2 (centralised vs FL).

## 2. Fixed conditions (standardisation)

- **Standard measurement window (SMW):** 60 s per phase per node, discard the first 10 s, run on both nodes, average, repeat 5 times on different occasions, report mean and std. At 5 Hz, 60 s is 300 samples per node.
- **Phases measured separately**, because training does not happen all the time:
  - P-idle: sensing and inference only.
  - P-train: one local training turn. From the constants: 160 samples at 200 ms is 32 s of collection, plus 3 class transitions of 5 s, so about 47 s plus compute (estimate, to be measured).
  - P-comm: one poll and weight upload or download.
  - S1 equivalent of P-comm: raw data upload, cloud train and build wait, model download.
- Same board model, supply, Wi-Fi access point, distance, firmware tick rate, sampling rate and class set for all systems.
- Raw logging at 20 Hz if the sensor-only logger sustains it, then decimate to the 5 Hz the firmware uses. Keeps the option to raise the rate later. 20 Hz overflowed with the network running, so check the logger separately.

## 3. Metrics and how each is obtained

| Metric | Definition | S1 | S2 / S3 | Reuse |
|---|---|---|---|---|
| Accuracy (LOSO) | Train on all subjects but one, test on the held-out one, repeat for every subject, report per-fold accuracy, macro-F1, mean, std, 95% CI | One Edge Impulse job per fold via the existing API script (VERIFY free-tier limits). Fallback: export the EI architecture and run on host. | Host FedAvg simulation with the firmware's exact settings (lr 0.01, 10 epochs, per-sample SGD, clip 1, weighted FedAvg, 5 rounds); training subjects split across 2 virtual clients | `fl_server.py` aggregation logic, `tflite_model_manager.py` |
| On-device parity | Same held-out windows replayed on the ESP32, compared with host predictions | Optional | One fold, via serial replay | `infer_manual` vs `infer_tflite` already exist |
| Confusion matrix | Sum of per-fold matrices, row-normalised, same class order for all systems; also a difference matrix (S2 minus S1) | EI model-test output | Host predictions plus device parity matrix | New script |
| Latency | (a) inference per sample, mean, p99, max; (b) time to updated model: S1 upload + cloud train + build + download; S2/S3 round time; (c) upload/download time per exchange | Server and EI job timestamps | `esp_timer` around inference and training step; server request log | Serial epoch times (`Epoch e/10 ... ms`) already printed |
| Energy (now) | Estimated: sum of state current x state time, with state durations from logs and state currents from the datasheet, labelled "estimated" | Same method | Same method | Later replaced by PPK2 traces |
| Energy (later) | Measured with PPK2, 10 s windows, mean and max current, supply voltage and radio state stated | Yes | Yes | New |
| Memory | Flash and static RAM from the build (`idf.py size` or Arduino build output), heap minimum free, per-task stack high-water, TFLite arena used | EI export size | Same, per firmware | Existing memory table in the framework paper; re-measure because its figures were unreconciled |

## 4. Data and database

One SQLite file (`eval.db`) plus CSV exports.

| Table | Columns |
|---|---|
| subjects | subject_id (pseudonym), notes, consent flag |
| sessions | session_id, subject_id, node_id, system, firmware_version, config_json, start_time |
| samples | session_id, t_ms, ax, ay, az, gx, gy, gz, label |
| events | session_id, system, node_id, round, type (infer, train_epoch, upload, download, heap, stack), duration_us, value, t_ms |
| predictions | fold, system, subject_id, true_label, pred_label, probs |
| metrics | system, metric, phase, node_id, window_id, value, unit |

Folders: `eval-study/data/` (db, raw exports), `collector/`, `analysis/`, `figures/`, `paper/`.

## 5. Work breakdown

| Phase | Tasks | Output | Done when |
|---|---|---|---|
| 0. Decisions | Settle the open decisions in section 7 | Frozen protocol | Written in this file |
| 1. Data infrastructure | Create SQLite schema; extend the Flask upload route to also write raw samples to `samples`; add a serial logger that timestamps and parses firmware log lines into `events`; add server-side request log (time, bytes) | `collector/` | A 60 s test session from one node lands in the DB with labels |
| 2. Firmware instrumentation | `esp_timer` around inference and train step; periodic heap and stack watermark logs; byte counters for upload/download; sample timestamps | Instrumented S1, S2, S3 builds | Log lines parse with no gaps |
| 3. Dataset collection | Protocol sheet; each subject records each class for 60 s on a node; subjects alternate between the 2 nodes; consent recorded; target 8 subjects, minimum 5 | Raw dataset in DB | 8 subjects x 4 classes = 32 recordings, about 9,600 rows at 5 Hz |
| 4. Accuracy | H0 LOSO; S2/S3 FedAvg simulation LOSO; S1 EI fold loop; confusion matrices; device parity on one fold | `analysis/loso.py`, matrices, per-fold table | Matrices for S1, S2, S3, H0 generated from DB |
| 5. Latency, memory, energy estimate | 60 s windows x 5, both nodes, per phase, per system; build size and heap numbers; estimated energy | `metrics` table filled | Mean +- std per cell of the results table |
| 6. Analysis | One script builds every table and figure from the DB | `figures/`, LaTeX tables | Regenerates from scratch with one command |
| 7. PPK2 (later) | Repeat energy with PPK2; replace estimates | Measured energy | Estimated and measured both reported |
| 8. Paper | New LaTeX project, see section 8 | `paper/` | Draft with real numbers |

## 6. What we can reuse now

- Loss plots `fl_loss_cycle0-5.png`, `fl_loss_cumulative.png` (convergence only).
- Serial epoch timing lines, server FSM, weight verification output.
- The Edge Impulse ingestion and build pipeline.
- Memory and task-budget tables from the framework paper (to re-measure).
- No raw data exists; that is the first thing to create.

## 7. Open decisions

1. Confirm S2 vs S3: Arduino modular + TFLite vs ESP-IDF + FreeRTOS + local gateway. Note the ESP-IDF client already runs FreeRTOS, so the difference must be defined clearly.
2. Class set: keep the 4 current classes, or extend.
3. Number of subjects: 8 to mirror Schlonsak, or fewer if volunteers are limited.
4. Edge Impulse input: single samples (as the FL model sees) or windows. Fairness needs the same input.
5. Which local gateway hardware (for S3).
6. Edge Impulse free-tier job limits for 8 folds.
7. Consent and ethics sign-off for recording volunteers.
8. Keep Wi-Fi credentials and API keys out of the DB and repo.

## 8. New paper (different from FedEdge-HAR)

- Question: what do cloud, federated, and RTOS-gateway architectures cost and gain on the same ESP32 and the same data?
- Skeleton, following Schlonsak: abstract with the result chain; contributions tied to accuracy, latency, energy and memory; related work (cloud HAR, FL on MCU, RTOS); the three systems and protocol; evaluation as LOSO plus confusion matrices, latency, energy, memory; limitations.
- No framework design, pseudocode or privacy-defence content; those stay in FedEdge-HAR. The two papers cite each other.
