# Evaluation protocol shared by S1, S2 and S3

Rule: the systems differ only in how the model is produced, deployed and executed. Sampling, classes, data amounts, rounds, test window and build settings are the same. They are set in one place, `common/eval_common.h`, and `python tools/check_conditions.py` checks them.

## 1. The three systems

| | S1 cloud | S2 FL, single loop | S3 FL + RTOS |
|---|---|---|---|
| Node sends | Raw samples | Weights | Weights |
| Node receives | `.tflite` | Averaged weights | Averaged weights, then `.tflite` after the last round |
| Training | Edge Impulse | On the node | On the node |
| Forward pass timed | TFLite | Hand-written | TFLite and hand-written |
| Code structure | ESP-IDF, FreeRTOS tasks | Arduino, one loop | ESP-IDF, FreeRTOS tasks |

S1 also uses FreeRTOS tasks, so "RTOS" alone does not separate S1 from S3.

## 2. Fixed conditions

| Item | Value |
|---|---|
| Sensor, input | MPU6050; ax, ay, az (g), gx, gy, gz (scaled by 131 and 250), three zeros |
| Sampling | 200 ms, fixed rate |
| Classes, order | STILL, WALKING, SHAKING, TAPPING |
| Data per class, node and round | 40 samples |
| Model | 9-16-8-4, float32 |
| Local training (S2, S3) | 10 epochs, SGD, learning rate 0.01, gradient clip 1.0 |
| Activity change | 5 s |
| Test window | 60 s per node: 15 s per class, 75 samples per class, 30 predictions per class per engine |
| Network traffic during the window | None |
| CPU, compiler, tick rate | 160 MHz, -Os, 1000 Hz |
| Flash, Wi-Fi | DIO 40 MHz; minimum modem sleep, 19.5 dBm |
| Server polling while waiting | 3 s |

## 3. Rounds

`EVAL_ROUNDS` is an environment variable read by every server.

1. **Pilot:** run S2 and S3 with `EVAL_ROUNDS=0`. Training runs until the average loss is below 0.01, with no round cap and no plateau stop. Take the larger round count as R.
2. **Official:** run S1, S2 and S3 with `EVAL_ROUNDS=R`. All three then use the same number of rounds and 40 x R samples per class per node. Report the final loss of each.

S1 has no loss-based stop in Edge Impulse. On round R its server retrains with 50, 100, 200, ... cycles until the training loss is below 0.01. `EI_MAX_CYCLES` (1600) protects the cloud quota; reaching it is logged as `not_converged`.

If a pilot never gets below 0.01, stop it by hand and report that. The loss of every round is in the server log.

## 4. Running

Set `EVAL_NODE` ("A" or "B") in `common/eval_common.h` and run `python tools/check_conditions.py --sync` before building each board. Set the server IP in each firmware. Then start the server, for example in PowerShell:

    $env:EVAL_ROUNDS="5"; $env:EVAL_TAG="dry"; python fl_server.py

- `EVAL_TAG` is `dry` or `official`. Server logs go to `logs/<tag>/` in the system's folder.
- One run per server start and board reset. There is no automatic retraining.
- S1 refuses an official run when the Edge Impulse project already holds training data.
- S2 board settings are in `sketch.yaml`: CPU 160 MHz, flash DIO, 40 MHz. Set the same in the Arduino IDE.

## 5. Serial log

Every line is `EVAL t=<ms since boot> <EVENT> key=value ...`.

| Event | Gives |
|---|---|
| `RUN`, `CONFIG` | System, node, and the CPU speed, tick rate and compiler setting actually in use |
| `INSTANCE_START`, `INSTANCE_END` | One round on this node |
| `COLLECT_START`, `COLLECT_END` | Collection time, missed reads |
| `SAMPLE` | Raw values, for host replay; `late_us` is the sampling jitter |
| `EPOCH`, `LOCAL_TRAIN` | Local training loss and time (S2, S3) |
| `UPLOAD`, `DOWNLOAD` | Bytes and time; `kind` is raw, weights or tflite |
| `CLOUD_WAIT_START`, `CLOUD_WAIT_END` | Time waiting for Edge Impulse (S1) |
| `MODEL_READY` | Model loaded, its size, TFLite arena actually used |
| `PRED` | Engine, prediction, probabilities, inference time |
| `MEM`, `STACK` | Free and minimum heap, stack left |
| `MODEL_REJECTED` | The model input is not 9 float32 values |

## 6. Comparing

- **Inference time:** compare the same engine. S1 against S3 with `engine=tflite`, S2 against S3 with `engine=manual`.
- **Model update time:** collection excluded. S1: `UPLOAD` + cloud wait + `DOWNLOAD`. S2 and S3: `LOCAL_TRAIN` + `UPLOAD` + aggregation (server log) + `DOWNLOAD`.
- **Do not compare total round time.** S2 and S3 nodes train one after the other; S1 nodes collect at the same time.
- **Memory:** lowest `heap_min` and `heap_total` over the run.

## 7. Differences that remain and must be reported

- S1 trains with Edge Impulse's optimiser (learning rate 0.0005, batch 16) on all rounds' data, using 80% of it. S2 and S3 use SGD on the newest round's data.
- The S1 loss is Edge Impulse's own training loss. The FL loss is measured on each sample right after its update.
- S2 uses the Arduino core (ESP-IDF 5.5), S1 and S3 use ESP-IDF 6.0.
- S1 waits are measured in steps of the 3 s polling interval.
- The window runs after training, so it does not show inference while training, which is what separate RTOS tasks would allow.

## 8. Open

1. 15 s per class is the default. For more data raise `EVAL_INFER_S_PER_CLASS`.
2. Number of official repeats.
