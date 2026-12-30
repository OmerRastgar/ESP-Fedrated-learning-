/*
 * Federated Learning Client — ESP32 (Arduino IDE)
 *
 * Activity classifier: STILL(0) | WALKING(1) | SHAKING(2) | TAPPING(3)
 * Sensor: MPU6050 — 6 real features (ax,ay,az,gx,gy,gz) + 3 zeros = INPUT_DIM 9
 *
 * Key design decisions vs previous revision:
 *   - Output layer uses SOFTMAX (not linear) → probability distribution over 4 classes
 *   - Loss is CROSS-ENTROPY (not MSE) → correct gradient for classification
 *   - SGD gradient = softmax_out - one_hot_label  (softmax+CE combined derivative)
 *   - Training cycles all 4 classes locally each round (no server involvement):
 *       STILL → WALKING → SHAKING → TAPPING, each with LOCAL_SAMPLES_PER_CLASS
 *       samples. All classes are trained before weights are uploaded once.
 *   - Xavier init from ESP32 hardware RNG (esp_random) used as fallback if
 *     server unreachable on boot
 *   - Inference calls infer() which returns argmax class index + name string
 *
 * ── TinyML addition (inference-only, training is UNCHANGED) ──────────────────
 *   On FL convergence the server converts final weights to an int8 .tflite
 *   model. This client downloads it, verifies its SHA256 hash against the
 *   server before trusting it, and during the inference phase runs BOTH:
 *     (a) the existing hand-written float32 forward pass, and
 *     (b) a TensorFlow Lite Micro (TFLM) interpreter on the same sample
 *   Latency, memory footprint, and confidence are logged for both and
 *   periodically uploaded to the server as a benchmark report.
 *
 * Server-managed round lifecycle (clients poll /status):
 *   wait            → stay idle, poll again after POLL_INTERVAL_MS
 *   train           → download model, train all 4 classes, upload weights  [UNCHANGED]
 *   download_model  → download .tflite + verify hash before inference starts [NEW]
 *   inference       → run dual inference (hand-written + TFLM), benchmark
 *
 * Change WIFI_SSID, WIFI_PASS, SERVER_IP, CLIENT_ID before flashing each node.
 *
 * EVALUATION COPY: S2 is the weights-only system. EVAL_S2_TFLITE is 0, so the
 * TFLite parts below are compiled out and only the hand-written forward pass
 * runs. With 1, install "TensorFlowLite_ESP32" and set EVAL_USE_TFLITE in the
 * server too. Sampling and the inference window come from eval_common.h.
 *
 * Board settings (also in sketch.yaml): CPU 160 MHz, flash DIO, flash 40 MHz.
 */

#include <Arduino.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <Wire.h>
#include <math.h>
#include <mbedtls/sha256.h>   // for SHA256 hash verification of .tflite
#include "esp_random.h"       // ESP32 hardware RNG for Xavier fallback init
#include "eval_common.h"      // shared conditions and EVAL log lines

#define EVAL_S2_TFLITE 0      // 0 = weights only, 1 = also run TFLite

// ── TensorFlow Lite Micro (TFLM) — inference-only, no training APIs used ──────
#if EVAL_S2_TFLITE
#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"
#endif

// ── Config ────────────────────────────────────────────────────────────────────
const char* WIFI_SSID   = "Cybergaar";
const char* WIFI_PASS   = "curedata4low";
const char* SERVER_IP   = "10.219.84.92";
const int   SERVER_PORT = 5000;
const char* CLIENT_ID             = "esp32-node-" EVAL_NODE;   // set EVAL_NODE in eval_common.h

// All values come from eval_common.h so the three systems cannot drift apart
const int   POLL_INTERVAL_MS          = EVAL_POLL_INTERVAL_MS;
const int   LOCAL_SAMPLES_PER_CLASS   = EVAL_SAMPLES_PER_CLASS;
const int   LOCAL_EPOCHS              = EVAL_LOCAL_EPOCHS;
const float LEARNING_RATE             = EVAL_LEARNING_RATE;
const int   ACTIVE_CLASSES            = EVAL_NUM_CLASSES;

// ── TinyML / TFLM config (inference-only) ──────────────────────────────────────
const int   TFLM_TENSOR_ARENA_SIZE   = 8 * 1024;   // 8KB arena — generous for this tiny model
const int   BENCHMARK_REPORT_EVERY_N = 20;          // upload a benchmark report every N inferences
const char* TFLITE_MODEL_URL_PATH    = "/model.tflite";

// ── Model dimensions ─────────────────────────────────────────────────────────
#define INPUT_DIM     9
#define HIDDEN1      16
#define HIDDEN2       8
#define OUTPUT_DIM    4    // one output neuron per activity class
#define TOTAL_WEIGHTS 332  // (9*16+16)+(16*8+8)+(8*4+4) = 160+136+36

// ── Activity class definitions ────────────────────────────────────────────────
// Index must match server CLASS_NAMES order
#define CLASS_STILL   0
#define CLASS_WALKING 1
#define CLASS_SHAKING 2
#define CLASS_TAPPING 3
const char* CLASS_NAMES[OUTPUT_DIM] = {"STILL", "WALKING", "SHAKING", "TAPPING"};

// One-hot label vectors for each class — used as training targets
const float ONE_HOT[OUTPUT_DIM][OUTPUT_DIM] = {
  {1, 0, 0, 0},   // STILL
  {0, 1, 0, 0},   // WALKING
  {0, 0, 1, 0},   // SHAKING
  {0, 0, 0, 1},   // TAPPING
};

// ── Network weights ───────────────────────────────────────────────────────────
float W1[INPUT_DIM][HIDDEN1], b1[HIDDEN1];
float W2[HIDDEN1][HIDDEN2],   b2[HIDDEN2];
float W3[HIDDEN2][OUTPUT_DIM],b3[OUTPUT_DIM];

// ── Client state ──────────────────────────────────────────────────────────────
enum ClientPhase { PHASE_IDLE, PHASE_TRAIN, PHASE_DOWNLOAD_MODEL, PHASE_INFERENCE };
ClientPhase clientPhase   = PHASE_IDLE;
int         currentRound  = 0;
bool        registered    = false;

// Per-epoch cross-entropy losses averaged across all classes, sent to server
float epochLosses[LOCAL_EPOCHS];

// ── TFLM state (inference-only) ────────────────────────────────────────────────
#if EVAL_S2_TFLITE
uint8_t  tfArena[TFLM_TENSOR_ARENA_SIZE];
uint8_t* tfliteModelBuffer   = nullptr;   // heap-allocated; holds raw .tflite bytes
size_t   tfliteModelSize     = 0;
bool     tfliteModelLoaded   = false;
String   serverTfliteHash    = "";        // hash announced by server in /status

tflite::MicroInterpreter* tfInterpreter = nullptr;
tflite::MicroMutableOpResolver<4>* tfResolver = nullptr;   // FC + ReLU + Softmax + Quantize/Dequantize
const tflite::Model* tfModel = nullptr;
TfLiteTensor* tfInputTensor  = nullptr;
TfLiteTensor* tfOutputTensor = nullptr;
#endif

// ── Xavier weight initialisation (ESP32 hardware RNG fallback) ────────────────
// Used if server is unreachable at boot. downloadModel() overwrites if successful.
void initWeightsLocal() {
  auto xav = [](int fan_in, int fan_out) -> float {
    float limit = sqrtf(6.0f / (fan_in + fan_out));
    // esp_random() returns uint32; map to [-1000, 1000] then scale
    return ((float)((int32_t)(esp_random() % 2001) - 1000) / 1000.0f) * limit;
  };
  for (int i = 0; i < INPUT_DIM; i++)
    for (int j = 0; j < HIDDEN1; j++) W1[i][j] = xav(INPUT_DIM, HIDDEN1);
  for (int j = 0; j < HIDDEN1; j++) b1[j] = 0.0f;
  for (int i = 0; i < HIDDEN1; i++)
    for (int j = 0; j < HIDDEN2; j++) W2[i][j] = xav(HIDDEN1, HIDDEN2);
  for (int j = 0; j < HIDDEN2; j++) b2[j] = 0.0f;
  for (int i = 0; i < HIDDEN2; i++)
    for (int j = 0; j < OUTPUT_DIM; j++) W3[i][j] = xav(HIDDEN2, OUTPUT_DIM);
  for (int j = 0; j < OUTPUT_DIM; j++) b3[j] = 0.0f;
  Serial.println("[FL] Weights initialised locally via Xavier + ESP32 RNG");
}

// ── Weight serialisation ──────────────────────────────────────────────────────
void flattenWeights(float* flat) {
  int idx = 0;
  for (int i = 0; i < INPUT_DIM; i++)
    for (int j = 0; j < HIDDEN1; j++) flat[idx++] = W1[i][j];
  for (int j = 0; j < HIDDEN1; j++) flat[idx++] = b1[j];
  for (int i = 0; i < HIDDEN1; i++)
    for (int j = 0; j < HIDDEN2; j++) flat[idx++] = W2[i][j];
  for (int j = 0; j < HIDDEN2; j++) flat[idx++] = b2[j];
  for (int i = 0; i < HIDDEN2; i++)
    for (int j = 0; j < OUTPUT_DIM; j++) flat[idx++] = W3[i][j];
  for (int j = 0; j < OUTPUT_DIM; j++) flat[idx++] = b3[j];
}

void unflattenWeights(const float* flat) {
  int idx = 0;
  for (int i = 0; i < INPUT_DIM; i++)
    for (int j = 0; j < HIDDEN1; j++) W1[i][j] = flat[idx++];
  for (int j = 0; j < HIDDEN1; j++) b1[j] = flat[idx++];
  for (int i = 0; i < HIDDEN1; i++)
    for (int j = 0; j < HIDDEN2; j++) W2[i][j] = flat[idx++];
  for (int j = 0; j < HIDDEN2; j++) b2[j] = flat[idx++];
  for (int i = 0; i < HIDDEN2; i++)
    for (int j = 0; j < OUTPUT_DIM; j++) W3[i][j] = flat[idx++];
  for (int j = 0; j < OUTPUT_DIM; j++) b3[j] = flat[idx++];
}

// ── JSON helpers ──────────────────────────────────────────────────────────────
// Parse 332 weights from a nested JSON array, plus optional "round" field.
bool parseWeightsFromJson(const String& payload, float* weights_out, int& round_out) {
  int ri = payload.indexOf("\"round\":");
  if (ri >= 0) round_out = payload.substring(ri + 8).toInt();

  int start = payload.indexOf("\"weights\":");
  if (start < 0) return false;
  start = payload.indexOf('[', start);
  if (start < 0) return false;

  int idx = 0, pos = start + 1, len = payload.length();
  while (idx < TOTAL_WEIGHTS && pos < len) {
    char c = payload[pos];
    if (c == '[' || c == ']' || c == ' ' || c == '\n' || c == '\r' || c == ',') {
      pos++; continue;
    }
    int end = pos;
    while (end < len && payload[end] != ',' && payload[end] != ']'
           && payload[end] != '[' && payload[end] != ' ') end++;
    String token = payload.substring(pos, end);
    token.trim();
    if (token.length() > 0) weights_out[idx++] = token.toFloat();
    pos = end;
  }
  return (idx == TOTAL_WEIGHTS);
}

// ── Neural network — forward pass with SOFTMAX output ────────────────────────
inline float relu(float x) { return x > 0.0f ? x : 0.0f; }

// h1_out[HIDDEN1], h2_out[HIDDEN2], out[OUTPUT_DIM] must be caller-allocated.
// out[] contains softmax probabilities summing to 1.0 after return.
void forward(const float* x, float* h1_out, float* h2_out, float* out) {
  // Hidden layer 1 — ReLU
  for (int j = 0; j < HIDDEN1; j++) {
    float s = b1[j];
    for (int i = 0; i < INPUT_DIM; i++) s += x[i] * W1[i][j];
    h1_out[j] = relu(s);
  }
  // Hidden layer 2 — ReLU
  for (int j = 0; j < HIDDEN2; j++) {
    float s = b2[j];
    for (int i = 0; i < HIDDEN1; i++) s += h1_out[i] * W2[i][j];
    h2_out[j] = relu(s);
  }
  // Output layer — Softmax
  // Subtract max logit for numerical stability before exp()
  float logits[OUTPUT_DIM];
  float max_logit = -1e9f;
  for (int j = 0; j < OUTPUT_DIM; j++) {
    float s = b3[j];
    for (int i = 0; i < HIDDEN2; i++) s += h2_out[i] * W3[i][j];
    logits[j] = s;
    if (s > max_logit) max_logit = s;
  }
  float sum_exp = 0.0f;
  for (int j = 0; j < OUTPUT_DIM; j++) {
    out[j] = expf(logits[j] - max_logit);
    sum_exp += out[j];
  }
  for (int j = 0; j < OUTPUT_DIM; j++) out[j] /= sum_exp;
}

// Run forward pass and return predicted class index (argmax of softmax output)
int infer(const float* x) {
  float h1[HIDDEN1], h2[HIDDEN2], out[OUTPUT_DIM];
  forward(x, h1, h2, out);
  int best = 0;
  for (int j = 1; j < OUTPUT_DIM; j++)
    if (out[j] > out[best]) best = j;
  return best;
}

// ── SGD step with CROSS-ENTROPY + SOFTMAX combined gradient ──────────────────
// The combined gradient simplifies to: dL/d(logit_j) = softmax_j - y_j
// where y_j is the one-hot label. No separate softmax backward needed.
#define GRAD_CLIP EVAL_GRAD_CLIP

inline float clip_grad(float g) {
  if (g > GRAD_CLIP) return GRAD_CLIP;
  if (g < -GRAD_CLIP) return -GRAD_CLIP;
  return g;
}

void sgd_step(const float* x, const float* one_hot_label) {
  float h1[HIDDEN1], h2[HIDDEN2], out[OUTPUT_DIM];
  forward(x, h1, h2, out);

  // Output gradient: softmax_j - y_j
  float dout[OUTPUT_DIM];
  for (int j = 0; j < OUTPUT_DIM; j++)
    dout[j] = clip_grad(out[j] - one_hot_label[j]);

  // W3, b3 gradients + propagate to h2
  float dh2[HIDDEN2] = {};
  for (int i = 0; i < HIDDEN2; i++) {
    for (int j = 0; j < OUTPUT_DIM; j++) {
      float grad = clip_grad(dout[j] * h2[i]);
      W3[i][j] -= LEARNING_RATE * grad;
      dh2[i]   += dout[j] * W3[i][j];
    }
  }
  for (int j = 0; j < OUTPUT_DIM; j++) b3[j] -= LEARNING_RATE * dout[j];

  // ReLU gate on h2
  for (int i = 0; i < HIDDEN2; i++) dh2[i] = (h2[i] > 0.0f) ? clip_grad(dh2[i]) : 0.0f;

  // W2, b2 gradients + propagate to h1
  float dh1[HIDDEN1] = {};
  for (int i = 0; i < HIDDEN1; i++) {
    for (int j = 0; j < HIDDEN2; j++) {
      float grad = clip_grad(dh2[j] * h1[i]);
      W2[i][j] -= LEARNING_RATE * grad;
      dh1[i]   += dh2[j] * W2[i][j];
    }
  }
  for (int j = 0; j < HIDDEN2; j++) b2[j] -= LEARNING_RATE * dh2[j];

  // ReLU gate on h1
  for (int i = 0; i < HIDDEN1; i++) dh1[i] = (h1[i] > 0.0f) ? clip_grad(dh1[i]) : 0.0f;

  // W1, b1 gradients
  for (int i = 0; i < INPUT_DIM; i++)
    for (int j = 0; j < HIDDEN1; j++) {
      float grad = clip_grad(dh1[j] * x[i]);
      W1[i][j] -= LEARNING_RATE * grad;
    }
  for (int j = 0; j < HIDDEN1; j++) b1[j] -= LEARNING_RATE * dh1[j];
}

// Cross-entropy loss for one sample: -log(softmax[true_class])
float cross_entropy(const float* x, int true_class) {
  float h1[HIDDEN1], h2[HIDDEN2], out[OUTPUT_DIM];
  forward(x, h1, h2, out);
  float p = out[true_class];
  if (p < 1e-7f) p = 1e-7f;   // clamp to avoid log(0)
  return -logf(p);
}

// ── MPU6050 sensor read ───────────────────────────────────────────────────────
// Returns 9-element feature vector:
//   [0-2] accelerometer (g)      normalised by ±2g range (16384 LSB/g)
//   [3-5] gyroscope (normalised) at ±250 deg/s range (131 LSB/deg/s)
//   [6-8] reserved zeros — node-A has no additional sensors
bool read_sensors(float* out9) {
  Wire.beginTransmission(0x68);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  Wire.requestFrom(0x68, 14);
  if (Wire.available() < 14) return false;

  int16_t ax = (Wire.read() << 8) | Wire.read();
  int16_t ay = (Wire.read() << 8) | Wire.read();
  int16_t az = (Wire.read() << 8) | Wire.read();
  Wire.read(); Wire.read();   // skip internal temperature bytes
  int16_t gx = (Wire.read() << 8) | Wire.read();
  int16_t gy = (Wire.read() << 8) | Wire.read();
  int16_t gz = (Wire.read() << 8) | Wire.read();

  out9[0] = ax / 16384.0f;          // accel X  (g)
  out9[1] = ay / 16384.0f;          // accel Y  (g)
  out9[2] = az / 16384.0f;          // accel Z  (g)
  out9[3] = gx / 131.0f / 250.0f;   // gyro  X  (normalised)
  out9[4] = gy / 131.0f / 250.0f;   // gyro  Y  (normalised)
  out9[5] = gz / 131.0f / 250.0f;   // gyro  Z  (normalised)
  out9[6] = 0.0f;                    // reserved
  out9[7] = 0.0f;                    // reserved
  out9[8] = 0.0f;                    // reserved
  return true;
}

// ── HTTP helpers ──────────────────────────────────────────────────────────────
String serverUrl(const char* path) {
  return String("http://") + SERVER_IP + ":" + SERVER_PORT + path;
}

bool httpRegister() {
  HTTPClient http;
  http.begin(serverUrl("/register"));
  http.addHeader("Content-Type", "application/json");
  String body = "{\"client_id\":\"";
  body += CLIENT_ID;
  body += "\"}";
  int code = http.POST(body);
  http.end();
  if (code == 200) {
    Serial.printf("[FL] Registered as %s\n", CLIENT_ID);
    return true;
  }
  Serial.printf("[FL] Registration failed HTTP %d — retrying\n", code);
  return false;
}

// Poll /status — fills weights_out and round_out if non-null.
String pollStatus(float* weights_out = nullptr, int* round_out = nullptr) {
  HTTPClient http;
  String url = serverUrl("/status");
  url += "?client_id=";
  url += CLIENT_ID;
  const int64_t httpStart = esp_timer_get_time();
  http.begin(url);
  int code = http.GET();
  if (code != 200) {
    http.end();
    Serial.printf("[FL] Poll failed HTTP %d\n", code);
    return "wait";
  }
  String payload = http.getString();
  http.end();
  const float httpMs = (esp_timer_get_time() - httpStart) / 1000.0f;

  // Extract instruction string
  int ii = payload.indexOf("\"instruction\":\"");
  if (ii < 0) return "wait";
  int is = ii + 15;
  int ie = payload.indexOf("\"", is);
  String instruction = payload.substring(is, ie);

  // Extract round number
  if (round_out) {
    int ri = payload.indexOf("\"round\":");
    if (ri >= 0) *round_out = payload.substring(ri + 8).toInt();
  }

#if EVAL_S2_TFLITE
  // Extract tflite_hash if present (sent during download_model / inference instructions)
  int th = payload.indexOf("\"tflite_hash\":\"");
  if (th >= 0) {
    int hs = th + 15;   // length of "tflite_hash":" (was 16, which dropped a digit)
    int he = payload.indexOf("\"", hs);
    serverTfliteHash = payload.substring(hs, he);
  }
#endif

  // Extract weights if caller wants them
  if (weights_out && payload.indexOf("\"weights\"") >= 0) {
    int dummy = 0;
    if (!parseWeightsFromJson(payload, weights_out, dummy)) {
      Serial.println("[FL] Weight parse failed");
      return "wait";   // never train on partial weights
    }
    EVAL_LOG("DOWNLOAD kind=weights bytes=%d ms=%.1f", (int)payload.length(), httpMs);
  }

  return instruction;
}

bool downloadModel() {
  HTTPClient http;
  http.begin(serverUrl("/model"));
  int code = http.GET();
  if (code != 200) {
    http.end();
    Serial.println("[FL] Model download failed — using local weights");
    return false;
  }
  String payload = http.getString();
  http.end();

  float flat[TOTAL_WEIGHTS];
  int round = 0;
  if (parseWeightsFromJson(payload, flat, round)) {
    unflattenWeights(flat);
    currentRound = round;
    Serial.printf("[FL] Model downloaded (round %d)\n", currentRound);
    return true;
  }
  Serial.println("[FL] Model parse failed");
  return false;
}

bool uploadWeights(int n_samples) {
  float flat[TOTAL_WEIGHTS];
  flattenWeights(flat);

  String body = "{\"client_id\":\"";
  body += CLIENT_ID;
  body += "\",\"round\":";
  body += String(currentRound);
  body += ",\"n_samples\":";
  body += String(n_samples);

  // Per-epoch cross-entropy losses
  body += ",\"epoch_losses\":[";
  for (int e = 0; e < LOCAL_EPOCHS; e++) {
    body += String(epochLosses[e], 5);
    if (e < LOCAL_EPOCHS - 1) body += ",";
  }
  body += "]";

  // Flattened weights
  body += ",\"weights\":[";
  for (int i = 0; i < TOTAL_WEIGHTS; i++) {
    body += String(flat[i], 6);
    if (i < TOTAL_WEIGHTS - 1) body += ",";
  }
  body += "]}";

  HTTPClient http;
  const int64_t httpStart = esp_timer_get_time();
  http.begin(serverUrl("/update"));
  http.addHeader("Content-Type", "application/json");
  http.setTimeout(15000);
  int code = http.POST(body);
  String resp = http.getString();
  http.end();
  EVAL_LOG("UPLOAD kind=weights bytes=%d ms=%.1f status=%d", (int)body.length(),
           (esp_timer_get_time() - httpStart) / 1000.0f, code);

  if (code == 200) {
    Serial.println("[FL] Upload OK ✓");
    return true;
  }
  Serial.printf("[FL] Upload FAILED HTTP %d — %s\n", code, resp.c_str());
  return false;
}

// ── Weight verification ───────────────────────────────────────────────────────
void verifyWeightsWithServer() {
  Serial.println("[FL] Verifying local weights == server global weights …");
  float flat[TOTAL_WEIGHTS];
  flattenWeights(flat);

  String body = "{\"client_id\":\"";
  body += CLIENT_ID;
  body += "\",\"weights\":[";
  for (int i = 0; i < TOTAL_WEIGHTS; i++) {
    body += String(flat[i], 6);
    if (i < TOTAL_WEIGHTS - 1) body += ",";
  }
  body += "]}";

  HTTPClient http;
  http.begin(serverUrl("/verify_weights"));
  http.addHeader("Content-Type", "application/json");
  http.setTimeout(10000);
  int code = http.POST(body);
  String resp = http.getString();
  http.end();

  if (code == 200) {
    bool matched = resp.indexOf("\"match\":true") >= 0;
    Serial.printf("[FL] Weight verification: %s\n",
                  matched ? "✓ PASSED — local == server" : "✗ FAILED — mismatch!");
  } else {
    Serial.printf("[FL] Verification request failed HTTP %d\n", code);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// TinyML (TFLM) — inference-only additions. Nothing above this point in the
// training pipeline is touched; these functions only run during the
// PHASE_DOWNLOAD_MODEL and PHASE_INFERENCE states.
// ════════════════════════════════════════════════════════════════════════════

#if EVAL_S2_TFLITE
// Compute SHA256 of a byte buffer, return as lowercase hex string
String sha256Hex(const uint8_t* data, size_t len) {
  unsigned char hash[32];
  mbedtls_sha256_context ctx;
  mbedtls_sha256_init(&ctx);
  mbedtls_sha256_starts(&ctx, 0);   // 0 = SHA-256 (not SHA-224)
  mbedtls_sha256_update(&ctx, data, len);
  mbedtls_sha256_finish(&ctx, hash);
  mbedtls_sha256_free(&ctx);

  char hexStr[65];
  for (int i = 0; i < 32; i++) sprintf(hexStr + i * 2, "%02x", hash[i]);
  hexStr[64] = '\0';
  return String(hexStr);
}

// Download the .tflite binary from the server into a heap buffer.
// Returns true on success; fills tfliteModelBuffer / tfliteModelSize.
bool downloadTfliteModel() {
  Serial.println("[TFLM] Downloading .tflite model …");
  HTTPClient http;
  http.begin(serverUrl(TFLITE_MODEL_URL_PATH));
  int code = http.GET();
  if (code != 200) {
    Serial.printf("[TFLM] Download failed HTTP %d\n", code);
    http.end();
    return false;
  }

  int len = http.getSize();
  if (len <= 0) {
    Serial.println("[TFLM] Invalid content length");
    http.end();
    return false;
  }

  // Free any previous buffer before allocating a new one
  if (tfliteModelBuffer != nullptr) {
    free(tfliteModelBuffer);
    tfliteModelBuffer = nullptr;
  }
  tfliteModelBuffer = (uint8_t*)malloc(len);
  if (tfliteModelBuffer == nullptr) {
    Serial.println("[TFLM] malloc failed — out of heap");
    http.end();
    return false;
  }

  WiFiClient* stream = http.getStreamPtr();
  int bytesRead = 0;
  unsigned long startMs = millis();
  while (bytesRead < len && (millis() - startMs) < 15000) {
    if (stream->available()) {
      int n = stream->readBytes(tfliteModelBuffer + bytesRead, len - bytesRead);
      bytesRead += n;
    }
    delay(1);
  }
  http.end();

  if (bytesRead != len) {
    Serial.printf("[TFLM] Incomplete download: %d / %d bytes\n", bytesRead, len);
    free(tfliteModelBuffer);
    tfliteModelBuffer = nullptr;
    return false;
  }

  tfliteModelSize = len;
  Serial.printf("[TFLM] Downloaded %d bytes\n", len);
  return true;
}

// Build the TFLM interpreter from the downloaded model buffer.
// Must be called once after a successful, hash-verified download.
bool setupTfliteInterpreter() {
  tfModel = tflite::GetModel(tfliteModelBuffer);
  if (tfModel->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("[TFLM] Schema version mismatch: model=%d expected=%d\n",
                  tfModel->version(), TFLITE_SCHEMA_VERSION);
    return false;
  }

  // Only register the ops this tiny model actually uses — keeps flash small
  static tflite::MicroMutableOpResolver<4> resolver;
  resolver.AddFullyConnected();
  resolver.AddRelu();
  resolver.AddSoftmax();
  resolver.AddQuantize();   // present if converter inserted quantize/dequantize ops

  static tflite::MicroInterpreter staticInterpreter(
      tfModel, resolver, tfArena, TFLM_TENSOR_ARENA_SIZE);
  tfInterpreter = &staticInterpreter;

  TfLiteStatus allocStatus = tfInterpreter->AllocateTensors();
  if (allocStatus != kTfLiteOk) {
    Serial.println("[TFLM] AllocateTensors() failed — arena too small?");
    return false;
  }

  tfInputTensor  = tfInterpreter->input(0);
  tfOutputTensor = tfInterpreter->output(0);

  Serial.printf("[TFLM] Interpreter ready — arena used: %d / %d bytes\n",
                tfInterpreter->arena_used_bytes(), TFLM_TENSOR_ARENA_SIZE);
  return true;
}

// Full pipeline: download .tflite, verify SHA256 against server hash,
// build interpreter, confirm with server via /confirm_model.
// Returns true only if EVERY step succeeds — this is the integrity gate
// that ensures this client uses the exact same model as the server.
bool acquireAndVerifyTfliteModel() {
  if (!downloadTfliteModel()) return false;

  String localHash = sha256Hex(tfliteModelBuffer, tfliteModelSize);
  Serial.printf("[TFLM] Local hash:  %s\n", localHash.c_str());
  Serial.printf("[TFLM] Server hash: %s\n", serverTfliteHash.c_str());

  bool hashMatch = localHash.equalsIgnoreCase(serverTfliteHash);
  if (!hashMatch) {
    Serial.println("[TFLM] ✗ HASH MISMATCH — refusing to load model");
  }

  // Report confirmation to server regardless of match — server tracks per-
  // client status and will not release "inference" until ALL clients match
  HTTPClient http;
  http.begin(serverUrl("/confirm_model"));
  http.addHeader("Content-Type", "application/json");
  String body = "{\"client_id\":\"";
  body += CLIENT_ID;
  body += "\",\"tflite_hash\":\"";
  body += localHash;
  body += "\"}";
  int code = http.POST(body);
  String resp = http.getString();
  http.end();

  if (code == 200) {
    Serial.printf("[TFLM] Confirmation sent — server response: %s\n", resp.c_str());
  } else {
    Serial.printf("[TFLM] Confirmation POST failed HTTP %d\n", code);
  }

  if (!hashMatch) return false;

  if (!setupTfliteInterpreter()) {
    Serial.println("[TFLM] Interpreter setup failed");
    return false;
  }

  tfliteModelLoaded = true;
  Serial.println("[TFLM] ✓ Model verified and loaded — ready for inference");
  return true;
}

// Run one TFLM forward pass. Fills outProbs[OUTPUT_DIM] (dequantized to
// float32 if the model is int8) and returns predicted class index.
// Also fills *latencyUs with wall-clock inference time in microseconds.
int tflmInfer(const float* x9, float* outProbs, unsigned long* latencyUs) {
  unsigned long t0 = micros();

  // Fill input tensor — supports both float32 and int8 quantized input
  if (tfInputTensor->type == kTfLiteFloat32) {
    for (int i = 0; i < INPUT_DIM; i++) tfInputTensor->data.f[i] = x9[i];
  } else if (tfInputTensor->type == kTfLiteInt8) {
    float scale      = tfInputTensor->params.scale;
    int   zeroPoint  = tfInputTensor->params.zero_point;
    for (int i = 0; i < INPUT_DIM; i++) {
      int32_t q = (int32_t)roundf(x9[i] / scale) + zeroPoint;
      tfInputTensor->data.int8[i] = (int8_t)constrain(q, -128, 127);
    }
  }

  TfLiteStatus invokeStatus = tfInterpreter->Invoke();
  *latencyUs = micros() - t0;

  if (invokeStatus != kTfLiteOk) {
    Serial.println("[TFLM] Invoke() failed");
    for (int j = 0; j < OUTPUT_DIM; j++) outProbs[j] = 0.0f;
    return -1;
  }

  // Read output tensor — dequantize if int8
  if (tfOutputTensor->type == kTfLiteFloat32) {
    for (int j = 0; j < OUTPUT_DIM; j++) outProbs[j] = tfOutputTensor->data.f[j];
  } else if (tfOutputTensor->type == kTfLiteInt8) {
    float scale     = tfOutputTensor->params.scale;
    int   zeroPoint = tfOutputTensor->params.zero_point;
    for (int j = 0; j < OUTPUT_DIM; j++)
      outProbs[j] = (tfOutputTensor->data.int8[j] - zeroPoint) * scale;
  }

  int best = 0;
  for (int j = 1; j < OUTPUT_DIM; j++)
    if (outProbs[j] > outProbs[best]) best = j;
  return best;
}

#endif  // EVAL_S2_TFLITE

// All class samples are collected first, then shuffled together so every epoch
// sees gradients from all classes, preventing the last class from overwriting.
// Static: 160 samples do not fit on the 8 KB loop stack.
static float samples[EVAL_NUM_CLASSES * EVAL_SAMPLES_PER_CLASS][INPUT_DIM];
static int   labels[EVAL_NUM_CLASSES * EVAL_SAMPLES_PER_CLASS];

void runLocalTraining() {
  EVAL_LOG("INSTANCE_START instance=%d", currentRound);
  const int TOTAL_SAMPLES = ACTIVE_CLASSES * LOCAL_SAMPLES_PER_CLASS;

  // 1. The global weights were loaded from the status reply that said "train"
  // 2. Collect samples per class (shared code, same as S1 and S3)
  for (int cls = 0; cls < ACTIVE_CLASSES; cls++) {
    evalCollectClass(currentRound, cls, &samples[cls * LOCAL_SAMPLES_PER_CLASS]);
    for (int i = 0; i < LOCAL_SAMPLES_PER_CLASS; i++) labels[cls * LOCAL_SAMPLES_PER_CLASS + i] = cls;
  }

  // 3. Fisher-Yates shuffle — mix all class samples together
  Serial.println("\n[FL] Shuffling samples …");
  for (int i = TOTAL_SAMPLES - 1; i > 0; i--) {
    int j = esp_random() % (i + 1);
    float temp[INPUT_DIM];
    memcpy(temp, samples[i], sizeof(temp));
    memcpy(samples[i], samples[j], sizeof(samples[i]));
    memcpy(samples[j], temp, sizeof(temp));
    int t = labels[i];
    labels[i] = labels[j];
    labels[j] = t;
  }

  // 4. Train — each epoch sees all classes interleaved
  const int64_t localStart = esp_timer_get_time();
  for (int e = 0; e < LOCAL_EPOCHS; e++) {
    const int64_t epochStart = esp_timer_get_time();
    float total_loss = 0.0f;
    for (int t = 0; t < TOTAL_SAMPLES; t++) {
      sgd_step(samples[t], ONE_HOT[labels[t]]);
      total_loss += cross_entropy(samples[t], labels[t]);
    }
    epochLosses[e] = total_loss / TOTAL_SAMPLES;
    EVAL_LOG("EPOCH instance=%d epoch=%d loss=%.5f ms=%.1f", currentRound, e + 1, epochLosses[e],
             (esp_timer_get_time() - epochStart) / 1000.0f);
  }
  EVAL_LOG("LOCAL_TRAIN instance=%d ms=%.1f", currentRound,
           (esp_timer_get_time() - localStart) / 1000.0f);
  evalLogMem("local_train");

  // 5. Upload final weights to server
  uploadWeights(TOTAL_SAMPLES);
  EVAL_LOG("INSTANCE_END instance=%d", currentRound);
  evalLogMem("instance_end");
}

// ── Inference engines timed in the shared test window ─────────────────────────
static bool engineManual(const float* x, float* probs) {
  float h1[HIDDEN1], h2[HIDDEN2];
  forward(x, h1, h2, probs);
  return true;
}

#if EVAL_S2_TFLITE
static bool engineTflite(const float* x, float* probs) {
  unsigned long us;
  return tfliteModelLoaded && tflmInfer(x, probs, &us) >= 0;
}
static const EvalEngine ENGINES[] = {{"manual", engineManual}, {"tflite", engineTflite}};
#else
static const EvalEngine ENGINES[] = {{"manual", engineManual}};
#endif

// ── Setup ─────────────────────────────────────────────────────────────────────
void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.println("\n[Boot] FL Activity Classifier — ESP32");
  setCpuFrequencyMhz(EVAL_CPU_MHZ);   // Arduino defaults to 240
  evalLogBoot("S2");

  // Initialise MPU6050
  Wire.begin(21, 22);
  Wire.beginTransmission(0x68);
  Wire.write(0x6B); Wire.write(0x00);   // wake from sleep
  Wire.endTransmission();
  Serial.println("[MPU] MPU6050 awake");

  // Local Xavier weight fallback — overwritten by server model if reachable
  initWeightsLocal();

  // Connect WiFi
  Serial.print("[WiFi] Connecting");
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  while (WiFi.status() != WL_CONNECTED) { delay(300); Serial.print("."); }
  Serial.printf("\n[WiFi] Connected: %s\n", WiFi.localIP().toString().c_str());
  WiFi.setSleep(WIFI_PS_MIN_MODEM);      // same in S1, S2 and S3
  WiFi.setTxPower(WIFI_POWER_19_5dBm);

  // Register with FL server — retry indefinitely
  while (!registered) {
    registered = httpRegister();
    if (!registered) delay(3000);
  }
  evalLogMem("ready");
}

// ── Main loop ─────────────────────────────────────────────────────────────────
void loop() {
  // WiFi watchdog
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("[WiFi] Reconnecting …");
    WiFi.reconnect();
    delay(3000);
    return;
  }

  switch (clientPhase) {

    // ── IDLE: poll server, wait for instruction ──────────────────────────────
    case PHASE_IDLE: {
      int serverRound = 0;
      float weights[TOTAL_WEIGHTS];
      String instr = pollStatus(weights, &serverRound);

      Serial.printf("[FL] IDLE — instruction=%s  round=%d\n",
                    instr.c_str(), serverRound);

      if (instr == "train") {
        unflattenWeights(weights);   // same source as S3: the status reply
        currentRound = serverRound;
        clientPhase = PHASE_TRAIN;

#if EVAL_S2_TFLITE
      } else if (instr == "download_model") {
        // FL converged; TFLite ready on server but THIS client hasn't
        // confirmed the hash yet — load hand-written weights as fallback,
        // then move to the dedicated download/verify phase
        unflattenWeights(weights);
        currentRound = serverRound;
        clientPhase = PHASE_DOWNLOAD_MODEL;

#endif
      } else if (instr == "inference") {
        // Training is over: load the final averaged weights
        unflattenWeights(weights);
        currentRound = serverRound;
#if EVAL_S2_TFLITE
        if (!tfliteModelLoaded) {
          // Edge case: client restarted after acking — reacquire model
          acquireAndVerifyTfliteModel();
        }
#endif
        EVAL_LOG("MODEL_READY instance=%d kind=weights bytes=%u arena=0", currentRound,
                 (unsigned)(TOTAL_WEIGHTS * sizeof(float)));
        EVAL_LOG("TRAIN_END rounds=%d", currentRound);
        clientPhase = PHASE_INFERENCE;

      } else {
        // "wait" — poll again after interval
        delay(POLL_INTERVAL_MS);
      }
      break;
    }

    // ── TRAIN: collect labelled samples, train, upload ───────────────────────
    case PHASE_TRAIN: {
      runLocalTraining();
      clientPhase = PHASE_IDLE;
      delay(1000);   // brief pause before next poll
      break;
    }

#if EVAL_S2_TFLITE
    // ── DOWNLOAD_MODEL: fetch .tflite, verify hash, confirm with server ──────
    case PHASE_DOWNLOAD_MODEL: {
      Serial.println("\n[FL] ── FL converged — acquiring TFLite model ──");
      bool ok = acquireAndVerifyTfliteModel();
      if (ok) {
        Serial.println("[FL] Model verified — waiting for other clients …");
      } else {
        Serial.println("[FL] Model verification failed — will retry on next poll");
      }
      // Either way, return to idle; server will re-send "download_model"
      // until this client's ack is recorded, then send "inference" once
      // ALL clients have acked
      clientPhase = PHASE_IDLE;
      delay(POLL_INTERVAL_MS);
      break;
    }

#endif
    // ── INFERENCE: run the shared test window once, then stop ────────────────
    case PHASE_INFERENCE: {
      evalInferenceWindow(ENGINES, sizeof(ENGINES) / sizeof(ENGINES[0]));
      EVAL_LOG("STACK loop=%u", (unsigned)uxTaskGetStackHighWaterMark(NULL));
      EVAL_LOG("RUN_END");
      while (true) delay(1000);   // one run per reset
      break;
    }
  }
}
