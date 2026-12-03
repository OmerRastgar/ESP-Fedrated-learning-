# Neural network: Schlonsak et al. vs FedEdge-HAR

Sources: Schlonsak Sec. 3.2-3.3, Fig. 3; our `main.cpp`, `tflite_model_manager.py`, `fl_server.py`.
Values marked (est.) are my own calculation, not stated in either paper.

| Item | Schlonsak | FedEdge-HAR now | Match? |
|---|---|---|---|
| Model type | 1D-CNN | MLP | No |
| Input shape | 10 steps x 12 channels = 120 values | 9 values (6 sensor + 3 zero pad), one snapshot | No |
| Sensor channels | 6 IMU (QMI8658) + 6 capacitive pressure | 6 IMU (MPU6050), 3 zeros | No |
| Sampling / window | 20 Hz, 0.5 s window, stride of 1 sample | 5 Hz, no window | No |
| Hidden layers | 3 x [Conv1D 64 filters, k=3, ReLU, MaxPool 2, Dropout 0.2] | Dense 16 (ReLU), Dense 8 (ReLU) | No |
| Head | Flatten, Dense 100 (ReLU), Dense 7 (softmax) | Dense 4 (softmax) | No |
| Outputs | 7 classes | 4 classes | No |
| Parameters | about 34,300 (est., same padding) | 332 | No |
| MACs per inference | about 116,000 (est.) | about 304 | No |
| Loss | sparse categorical cross-entropy | cross-entropy (one-hot) | Equivalent |
| Optimiser | Adam | per-sample SGD, lr 0.01, clip +-1 | No |
| Where trained | desktop PC (Keras) | on the device (federated) | No (by design) |
| Weights on device | int8 post-training quantisation, float32 input/output | float32, no quantisation | No |
| Input scaling | not stated | accel /16384 (+-2 g), gyro /131/250 | Unknown |
| Regularisation | Dropout 0.2 | none, 10 epochs | No |
| Runtime | TFLM, MicroMutableOpResolver (Conv1D, Dense, Softmax) | TFLM + manual C++ engine | Same runtime |

## Open points
- Their stated model size (866 KB to 304 KB) does not fit my parameter estimate (about 137 KB float32, about 34 KB int8). Either the padding or flatten size differs from Fig. 3, or the file includes more than weights. Check with the authors or their repository.
- Fig. 3 labels dropout "2" and a pool size under Flatten; the caption gives 0.2. Treat the caption as correct.

## Steps to make the forward pass comparable
1. Define a window input (10 x 6 at least; 10 x 12 only if pressure sensors are added).
2. Use the same layer stack as a reference model, trained centrally in Keras, to get a host baseline.
3. Run the same reference model on our ESP32 through TFLM (float32 first, then int8) to check the pipeline: host vs device output and accuracy.
4. Only then train the small MLP and the CNN under FedAvg and compare accuracy with the centralised results.
