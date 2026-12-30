/*
 * eval_common.h - conditions shared by S1, S2 and S3.
 *
 * The master copy is evaluation/common/eval_common.h. The same file is copied
 * into each firmware folder (Arduino cannot include files outside the sketch).
 * Edit the master, then run:  python tools/check_conditions.py --sync
 *
 * Sampling, class order, the inference window and all EVAL log lines live here,
 * so every system runs the same code for them.
 */
#pragma once

#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "esp_heap_caps.h"
#include "esp_rom_sys.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

// ── Change per board: "A" or "B" ─────────────────────────────────────────────
#ifndef EVAL_NODE
#define EVAL_NODE "A"
#endif

// ── Fixed conditions ─────────────────────────────────────────────────────────
#define EVAL_NUM_CLASSES          4
#define EVAL_INPUT_DIM            9
#define EVAL_SAMPLE_INTERVAL_MS   200    // 5 Hz, fixed rate
#define EVAL_SAMPLES_PER_CLASS    40     // per class, per node, per round
#define EVAL_LOCAL_EPOCHS         10     // S2 and S3 only
#define EVAL_LEARNING_RATE        0.01f  // S2 and S3 only
#define EVAL_GRAD_CLIP            1.0f   // S2 and S3 only
#define EVAL_TRANSITION_MS        5000   // pause to change activity
#define EVAL_POLL_INTERVAL_MS     3000   // server polling while waiting
#define EVAL_INFER_INTERVAL_MS    500
#define EVAL_INFER_S_PER_CLASS    15     // 4 x 15 s = 60 s window
#define EVAL_CPU_MHZ              160

static const char* const EVAL_CLASS[EVAL_NUM_CLASSES] = {"STILL", "WALKING", "SHAKING", "TAPPING"};

// ── Logging: every line is "EVAL t=<ms since boot> <EVENT> key=value ..." ────
#ifdef ARDUINO
#include <Arduino.h>
#define EVAL_PRINTF Serial.printf
#else
#define EVAL_PRINTF printf
#endif
#define EVAL_LOG(fmt, ...) \
    EVAL_PRINTF("EVAL t=%lu " fmt "\n", (unsigned long)(esp_timer_get_time() / 1000), ##__VA_ARGS__)

// Implemented by each firmware.
bool read_sensors(float* out9);

static inline void evalLogBoot(const char* system) {
#ifdef __OPTIMIZE_SIZE__
    const char* opt = "Os";
#else
    const char* opt = "other";
#endif
    EVAL_LOG("RUN system=%s node=%s", system, EVAL_NODE);
    EVAL_LOG("CONFIG cpu_mhz=%d tick_hz=%d opt=%s sample_ms=%d n_per_class=%d infer_ms=%d window_s=%d",
             (int)esp_rom_get_cpu_ticks_per_us(), (int)configTICK_RATE_HZ, opt,
             EVAL_SAMPLE_INTERVAL_MS, EVAL_SAMPLES_PER_CLASS, EVAL_INFER_INTERVAL_MS,
             EVAL_INFER_S_PER_CLASS * EVAL_NUM_CLASSES);
}

// Heap figures cover the whole device. heap_total shrinks as static RAM grows.
static inline void evalLogMem(const char* point) {
    EVAL_LOG("MEM point=%s heap_free=%u heap_min=%u heap_total=%u task=%s stack_left=%u", point,
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_8BIT | MALLOC_CAP_INTERNAL),
             (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_8BIT | MALLOC_CAP_INTERNAL),
             (unsigned)heap_caps_get_total_size(MALLOC_CAP_8BIT | MALLOC_CAP_INTERNAL),
             pcTaskGetName(NULL), (unsigned)(uxTaskGetStackHighWaterMark(NULL) * sizeof(StackType_t)));
}

static inline void evalSleepUntil(int64_t target_us) {
    int64_t left = target_us - esp_timer_get_time();
    const int64_t tick_us = 1000000 / configTICK_RATE_HZ;
    if (left > 0) vTaskDelay((TickType_t)((left + tick_us - 1) / tick_us));
}

static inline void evalLogSample(const char* mode, int cls, int n, int late_us, const float* x) {
    EVAL_LOG("SAMPLE mode=%s class=%s n=%d late_us=%d v=%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.0f,%.0f,%.0f",
             mode, EVAL_CLASS[cls], n, late_us, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8]);
}

static inline void evalTransition(int next_cls) {
    EVAL_LOG("PREPARE class=%s ms=%d", EVAL_CLASS[next_cls], EVAL_TRANSITION_MS);
    vTaskDelay(pdMS_TO_TICKS(EVAL_TRANSITION_MS));
}

// Collect EVAL_SAMPLES_PER_CLASS samples of one class at a fixed rate.
// A failed sensor read is counted and its slot repeated, never stored.
static void evalCollectClass(int instance, int cls, float (*out)[EVAL_INPUT_DIM]) {
    if (cls > 0) evalTransition(cls);
    EVAL_LOG("COLLECT_START instance=%d class=%s", instance, EVAL_CLASS[cls]);
    const int64_t start = esp_timer_get_time();
    int64_t slot = start;
    int n = 0, missed = 0;
    while (n < EVAL_SAMPLES_PER_CLASS) {
        evalSleepUntil(slot);
        const int late = (int)(esp_timer_get_time() - slot);
        slot += EVAL_SAMPLE_INTERVAL_MS * 1000LL;
        float x[EVAL_INPUT_DIM];
        if (!read_sensors(x)) {
            if (++missed % 10 == 0) EVAL_LOG("SENSOR_FAIL missed=%d", missed);
            continue;
        }
        memcpy(out[n], x, sizeof(x));
        evalLogSample("train", cls, n, late, x);
        n++;
    }
    evalSleepUntil(slot);
    EVAL_LOG("COLLECT_END instance=%d class=%s n=%d missed=%d ms=%lu", instance, EVAL_CLASS[cls], n,
             missed, (unsigned long)((esp_timer_get_time() - start) / 1000));
}

struct EvalEngine {
    const char* name;                            // "tflite" or "manual"
    bool (*run)(const float* x, float* probs);   // one forward pass
};

// The test window: 15 s per class, a sample every 200 ms, a prediction every
// 500 ms on the newest sample. No network traffic is allowed while it runs.
static void evalInferenceWindow(const EvalEngine* engines, int n_engines) {
    const int STEP_MS = 100;   // divides both the sample and inference intervals
    const int steps = EVAL_INFER_S_PER_CLASS * 1000 / STEP_MS;
    evalLogMem("infer_start");
    EVAL_LOG("INFER_START s_per_class=%d", EVAL_INFER_S_PER_CLASS);
    for (int cls = 0; cls < EVAL_NUM_CLASSES; cls++) {
        evalTransition(cls);
        EVAL_LOG("INFER_CLASS class=%s", EVAL_CLASS[cls]);
        const int64_t start = esp_timer_get_time();
        float x[EVAL_INPUT_DIM];
        bool have = false;
        int n = -1, missed = 0;
        for (int s = 0; s < steps; s++) {
            const int64_t slot = start + (int64_t)s * STEP_MS * 1000;
            evalSleepUntil(slot);
            const int late = (int)(esp_timer_get_time() - slot);
            if (s % (EVAL_SAMPLE_INTERVAL_MS / STEP_MS) == 0) {
                float fresh[EVAL_INPUT_DIM];
                if (read_sensors(fresh)) {
                    memcpy(x, fresh, sizeof(x));
                    have = true;
                    n++;
                    evalLogSample("infer", cls, n, late, x);
                } else {
                    missed++;
                }
            }
            if (have && s % (EVAL_INFER_INTERVAL_MS / STEP_MS) == 0) {
                for (int e = 0; e < n_engines; e++) {
                    float p[EVAL_NUM_CLASSES] = {};
                    const int64_t t0 = esp_timer_get_time();
                    const bool ok = engines[e].run(x, p);
                    const int us = (int)(esp_timer_get_time() - t0);
                    int best = 0;
                    for (int j = 1; j < EVAL_NUM_CLASSES; j++)
                        if (p[j] > p[best]) best = j;
                    EVAL_LOG("PRED engine=%s class=%s pred=%s n=%d us=%d late_us=%d p=%.4f,%.4f,%.4f,%.4f",
                             engines[e].name, EVAL_CLASS[cls], ok ? EVAL_CLASS[best] : "ERROR", n, us,
                             late, p[0], p[1], p[2], p[3]);
                }
            }
        }
        evalSleepUntil(start + (int64_t)steps * STEP_MS * 1000);
        EVAL_LOG("INFER_CLASS_END class=%s n=%d missed=%d", EVAL_CLASS[cls], n + 1, missed);
    }
    EVAL_LOG("INFER_END");
    evalLogMem("infer_end");
}
