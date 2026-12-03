# Findings from the code base (github.com/OmerRastgar/ESP-Fedrated-learning-, commit 8460e51)

## Confirms the technical paper
- Tasks: network (core 0, prio 5, 8 KB), training (core 1, prio 3, 8 KB), inference (core 1, prio 4, 4 KB).
- 9-16-8-4 MLP, 332 params; lr 0.01; 10 local epochs; 40 samples/class x 4 classes; 200 ms sampling; 500 ms inference; 3 s poll.
- Element-wise gradient clip to [-1,1]; NaN/Inf check on client and server (HTTP 400).
- FedAvg weighted by n_i (sample count). Flat->nested reshape in /update.
- Five server phases; esp-tflite-micro ^1.3.1; 32 KB tensor arena; MIN_CLIENTS = 2.
- Inputs: ax,ay,az,gx,gy,gz + 3 constant zeros -> effective input is 6-D.

## Contradicts or complicates the paper
1. Training is SEQUENTIAL by design (isolates each client's effect); concurrent client training is a planned extension.
2. CORRECTED after user review: inference and training DO overlap on a node in the first FL cycle (the first 'train' notification releases the inference task, which then keeps running; manual path uses xSemaphoreTake(weight_mutex,0)). In later cycles the 'train' notification (value 1) makes the inference task reset and block until inference mode returns, so that node's inference pauses during its own training turn. Waiting nodes keep inferring. Verify on hardware.
3. Training holds weight_mutex across all 10 epochs; TFLite path uses a different mutex whose zero-timeout result is ignored (and then given).
4. No sensor task: sampling is in training_task (vTaskDelay, drifts) and inference_task reads the sensor separately.
5. MAX_ROUNDS = 5 in code (README says 10); both 5 and 10 were tried; paper's ~15 rounds must be cumulative or another config.
6. Cooldown 420 s in code, docstring says 15 min, comment says 7 min.
7. Dropout out of scope (min 2 nodes assumed available). Client skips upload on NaN and server has no timeout -> round would stall.
8. Latency: KB says 0.2 ms vs 0.3 ms; paper says 70 us vs 450 us.
9. Samples are single instantaneous readings (no windows), collected fresh each turn.
10. Wi-Fi SSID/password and server IP are hard-coded in main.cpp and the repo is public: rotate the password.

## Still missing (not in repo)
- Exact board module, router, server hardware, TensorFlow version.
- Any experiment logs or measurement scripts (test.py not inspected).
