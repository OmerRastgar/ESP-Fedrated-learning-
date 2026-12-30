/*
 * Federated Learning Client — ESP32 (ESP-IDF + TFLite + Edge Impulse)
 *
 * Uploads sensor data to local server → forwarded to Edge Impulse.
 * Downloads TFLite model from local server for inference.
 * No manual forward pass — TFLite only.
 * No local SGD training — EI cloud handles training.
 *
 * Build: idf.py build
 * Flash: idf.py -p COM_PORT flash monitor
 */

#include <stdio.h>
#include <string.h>
#include <math.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/event_groups.h"
#include "freertos/semphr.h"
#include "freertos/queue.h"
#include "esp_system.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_http_client.h"
#include "nvs_flash.h"
#include "driver/i2c.h"
#include "esp_random.h"
#include "esp_timer.h"

// TFLite includes
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include <new>
#include "eval_common.h"   // shared conditions and EVAL log lines

static const char *TAG = "EI_CLIENT";

// ── Config ────────────────────────────────────────────────────────────────────
#define WIFI_SSID      "Cybergaar"
#define WIFI_PASS      "curedata4low"
#define SERVER_IP      "10.219.84.92"     // Local server (middleware)
#define SERVER_PORT    5000
#define CLIENT_ID      "esp32-node-" EVAL_NODE

// All values come from eval_common.h so the three systems cannot drift apart
#define POLL_INTERVAL_MS      EVAL_POLL_INTERVAL_MS
#define SAMPLE_INTERVAL_MS    EVAL_SAMPLE_INTERVAL_MS
#define LOCAL_SAMPLES_PER_CLASS EVAL_SAMPLES_PER_CLASS
#define ACTIVE_CLASSES        EVAL_NUM_CLASSES

// ── Model dimensions ─────────────────────────────────────────────────────────
#define INPUT_DIM     9
#define HIDDEN1      16
#define HIDDEN2       8
#define OUTPUT_DIM    4
#define TOTAL_WEIGHTS 332

// ── Activity classes ─────────────────────────────────────────────────────────
#define CLASS_STILL   0
#define CLASS_WALKING 1
#define CLASS_SHAKING 2
#define CLASS_TAPPING 3

const char* CLASS_NAMES[OUTPUT_DIM] = {"STILL", "WALKING", "SHAKING", "TAPPING"};

// ── TFLite globals ────────────────────────────────────────────────────────────
#define TFLITE_ARENA_SIZE (32 * 1024)
static uint8_t tensor_arena[TFLITE_ARENA_SIZE] __attribute__((aligned(32)));

static const tflite::Model* tflite_model = nullptr;
static tflite::MicroInterpreter* tflite_interpreter = nullptr;
static TfLiteTensor* tflite_input = nullptr;
static TfLiteTensor* tflite_output = nullptr;
static bool tflite_initialized = false;
static bool tflite_model_downloaded = false;

#define MAX_MODEL_SIZE 10240
static uint8_t tflite_model_buffer[MAX_MODEL_SIZE];
static size_t tflite_model_size = 0;

// ── HTTP response buffer ──────────────────
#define HTTP_RESPONSE_MAX 8192

static char net_http_response[HTTP_RESPONSE_MAX] __attribute__((aligned(4)));

// ── WiFi event group ──────────────────────────────────────────────────────────
static EventGroupHandle_t s_wifi_event_group;
#define WIFI_CONNECTED_BIT BIT0
#define WIFI_FAIL_BIT      BIT1
static int s_retry_num = 0;
#define MAXIMUM_RETRY 10

// ── FreeRTOS synchronization primitives ───────────────────────────────────────
SemaphoreHandle_t tflite_mutex = NULL;

// ── Inter-task communication ──────────────────────────────────────────────────
enum CommandType { CMD_COLLECT, CMD_STOP };
struct Command {
    CommandType type;
    int instance;
};

struct CollectResult {
    int n_samples;
    bool success;
};

QueueHandle_t command_queue = NULL;
QueueHandle_t result_queue = NULL;

// ── Task handles ──────────────────────────────────────────────────────────────
TaskHandle_t network_task_handle = NULL;
TaskHandle_t collect_task_handle = NULL;
TaskHandle_t inference_task_handle = NULL;

// ── String helper (replaces Arduino String) ───────────────────────────────────
class SimpleString {
public:
    char* data;
    int len;
    int capacity;
    
    SimpleString(int cap = 512) : len(0), capacity(cap) {
        data = (char*)malloc(cap);
        data[0] = '\0';
    }
    
    ~SimpleString() { free(data); }
    
    void clear() { len = 0; data[0] = '\0'; }
    
    void append(const char* s) {
        int slen = strlen(s);
        while (len + slen + 1 > capacity) {
            capacity *= 2;
            data = (char*)realloc(data, capacity);
        }
        memcpy(data + len, s, slen + 1);
        len += slen;
    }
    
    void append(float f, int decimals = 6) {
        char buf[32];
        snprintf(buf, sizeof(buf), "%.*f", decimals, f);
        append(buf);
    }
    
    void append(int i) {
        char buf[16];
        snprintf(buf, sizeof(buf), "%d", i);
        append(buf);
    }
};

// ── WiFi event handler ────────────────────────────────────────────────────────
static void event_handler(void* arg, esp_event_base_t event_base,
                          int32_t event_id, void* event_data) {
    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_DISCONNECTED) {
        if (s_retry_num < MAXIMUM_RETRY) {
            esp_wifi_connect();
            s_retry_num++;
            ESP_LOGI(TAG, "Retry to connect to the AP");
        } else {
            xEventGroupSetBits(s_wifi_event_group, WIFI_FAIL_BIT);
        }
    } else if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t* event = (ip_event_got_ip_t*) event_data;
        ESP_LOGI(TAG, "Got IP:" IPSTR, IP2STR(&event->ip_info.ip));
        s_retry_num = 0;
        xEventGroupSetBits(s_wifi_event_group, WIFI_CONNECTED_BIT);
    }
}

// ── WiFi init ─────────────────────────────────────────────────────────────────
void wifi_init_sta(void) {
    s_wifi_event_group = xEventGroupCreate();

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));

    esp_event_handler_instance_t instance_any_id;
    esp_event_handler_instance_t instance_got_ip;
    ESP_ERROR_CHECK(esp_event_handler_instance_register(WIFI_EVENT,
                                                        ESP_EVENT_ANY_ID,
                                                        &event_handler,
                                                        NULL,
                                                        &instance_any_id));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(IP_EVENT,
                                                        IP_EVENT_STA_GOT_IP,
                                                        &event_handler,
                                                        NULL,
                                                        &instance_got_ip));

    wifi_config_t wifi_config = {};
    strncpy((char*)wifi_config.sta.ssid, WIFI_SSID, sizeof(wifi_config.sta.ssid) - 1);
    strncpy((char*)wifi_config.sta.password, WIFI_PASS, sizeof(wifi_config.sta.password) - 1);
    
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_config));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_MIN_MODEM));   // same in S1, S2 and S3
    ESP_ERROR_CHECK(esp_wifi_set_max_tx_power(78));        // 19.5 dBm

    EventBits_t bits = xEventGroupWaitBits(s_wifi_event_group,
                                           WIFI_CONNECTED_BIT | WIFI_FAIL_BIT,
                                           pdFALSE,
                                           pdFALSE,
                                           portMAX_DELAY);

    if (bits & WIFI_CONNECTED_BIT) {
        ESP_LOGI(TAG, "Connected to SSID:%s", WIFI_SSID);
    } else if (bits & WIFI_FAIL_BIT) {
        ESP_LOGI(TAG, "Failed to connect to SSID:%s", WIFI_SSID);
    }
}

// ── I2C init (legacy driver) ───────────────────────────────────────────────────
void i2c_master_init() {
    i2c_config_t conf;
    conf.mode = I2C_MODE_MASTER;
    conf.sda_io_num = (gpio_num_t)21;
    conf.scl_io_num = (gpio_num_t)22;
    conf.sda_pullup_en = GPIO_PULLUP_ENABLE;
    conf.scl_pullup_en = GPIO_PULLUP_ENABLE;
    conf.master.clk_speed = 100000;
    conf.clk_flags = 0;
    
    i2c_param_config(I2C_NUM_0, &conf);
    i2c_driver_install(I2C_NUM_0, I2C_MODE_MASTER, 0, 0, 0);
    ESP_LOGI(TAG, "I2C initialized");
}

// ── MPU6050 read ──────────────────────────────────────────────────────────────
bool read_sensors(float* out9) {
    uint8_t reg = 0x3B;
    uint8_t data[14];
    
    i2c_cmd_handle_t cmd = i2c_cmd_link_create();
    i2c_master_start(cmd);
    i2c_master_write_byte(cmd, (0x68 << 1) | I2C_MASTER_WRITE, true);
    i2c_master_write(cmd, &reg, 1, true);
    i2c_master_start(cmd);
    i2c_master_write_byte(cmd, (0x68 << 1) | I2C_MASTER_READ, true);
    i2c_master_read(cmd, data, 14, I2C_MASTER_LAST_NACK);
    i2c_master_stop(cmd);
    esp_err_t ret = i2c_master_cmd_begin(I2C_NUM_0, cmd, pdMS_TO_TICKS(100));
    i2c_cmd_link_delete(cmd);
    
    if (ret != ESP_OK) return false;
    
    int16_t ax = (data[0] << 8) | data[1];
    int16_t ay = (data[2] << 8) | data[3];
    int16_t az = (data[4] << 8) | data[5];
    int16_t gx = (data[8] << 8) | data[9];
    int16_t gy = (data[10] << 8) | data[11];
    int16_t gz = (data[12] << 8) | data[13];
    
    out9[0] = ax / 16384.0f;
    out9[1] = ay / 16384.0f;
    out9[2] = az / 16384.0f;
    out9[3] = gx / 131.0f / 250.0f;
    out9[4] = gy / 131.0f / 250.0f;
    out9[5] = gz / 131.0f / 250.0f;
    out9[6] = 0.0f;
    out9[7] = 0.0f;
    out9[8] = 0.0f;
    
    return true;
}

// ── HTTP helper ───────────────────────────────────────────────────────────────
const char* serverUrl(const char* path, char* url_buf, int buf_size, const char* ip, int port) {
    snprintf(url_buf, buf_size, "http://%s:%d%s", ip, port, path);
    return url_buf;
}

// Size and duration of the latest HTTP transfer, for the EVAL lines
static int http_bytes = 0;
static float http_ms = 0;

// ── HTTP GET helper ───────────────────────────────────────────────────────────
bool httpGet(const char* url, char* response, int max_len) {
    int64_t http_start = esp_timer_get_time();
    esp_http_client_config_t config = {};
    config.url = url;
    config.timeout_ms = 10000;
    config.method = HTTP_METHOD_GET;
    
    esp_http_client_handle_t client = esp_http_client_init(&config);
    
    esp_err_t err = esp_http_client_open(client, 0);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "HTTP GET open failed: %s", esp_err_to_name(err));
        esp_http_client_cleanup(client);
        return false;
    }
    
    esp_http_client_fetch_headers(client);
    
    int total_read = 0;
    while (total_read < max_len - 1) {
        int read_len = esp_http_client_read(client, response + total_read, max_len - 1 - total_read);
        if (read_len <= 0) break;
        total_read += read_len;
    }
    response[total_read] = '\0';
    
    esp_http_client_close(client);
    esp_http_client_cleanup(client);
    
    int64_t http_end = esp_timer_get_time();
    http_bytes = total_read;
    http_ms = (http_end - http_start) / 1000.0f;
    ESP_LOGI(TAG, "HTTP GET %d bytes from %s (%lld ms)", total_read, url, (http_end - http_start) / 1000);
    return true;
}

// ── HTTP POST helper ──────────────────────────────────────────────────────────
int httpPost(const char* url, const char* body, char* response, int max_len) {
    int64_t http_start = esp_timer_get_time();
    esp_http_client_config_t config = {};
    config.url = url;
    config.timeout_ms = 15000;
    config.method = HTTP_METHOD_POST;
    
    esp_http_client_handle_t client = esp_http_client_init(&config);
    esp_http_client_set_header(client, "Content-Type", "application/json");
    esp_http_client_set_post_field(client, body, strlen(body));
    
    esp_err_t err = esp_http_client_open(client, strlen(body));
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "HTTP POST open failed: %s", esp_err_to_name(err));
        esp_http_client_cleanup(client);
        return -1;
    }
    
    int written = esp_http_client_write(client, body, strlen(body));
    if (written < 0) {
        ESP_LOGE(TAG, "HTTP POST write failed");
        esp_http_client_close(client);
        esp_http_client_cleanup(client);
        return -1;
    }
    
    esp_http_client_fetch_headers(client);
    
    if (response && max_len > 0) {
        int read_len = esp_http_client_read(client, response, max_len - 1);
        if (read_len < 0) read_len = 0;
        response[read_len] = '\0';
    }
    
    int status = esp_http_client_get_status_code(client);
    esp_http_client_close(client);
    esp_http_client_cleanup(client);
    
    int64_t http_end = esp_timer_get_time();
    http_bytes = strlen(body);
    http_ms = (http_end - http_start) / 1000.0f;
    ESP_LOGI(TAG, "HTTP POST %s status=%d (%lld ms)", url, status, (http_end - http_start) / 1000);
    return status;
}

// ── Upload sensor data to local server (for Edge Impulse) ─────────────────────
bool uploadSensorData(int instance, const char* label, float samples[][INPUT_DIM], int num_samples) {
    SimpleString body(8192);
    
    // Build EI-compatible JSON payload matching test.py format
    // Wrapped with protected/signature as required by EI ingestion API
    body.append("{\"protected\":{\"ver\":\"v1\",\"alg\":\"none\",\"apiKey\":\"placeholder_handled_by_server\"},");
    body.append("\"signature\":\"empty\",");
    body.append("\"payload\":{\"device_name\":\"");
    body.append(CLIENT_ID);
    body.append("\",\"device_type\":\"ESP32-MPU6050\",\"interval_ms\":");
    body.append(SAMPLE_INTERVAL_MS);
    body.append(",\"sensors\":[");
    body.append("{\"name\":\"ax\",\"units\":\"m/s2\"},");
    body.append("{\"name\":\"ay\",\"units\":\"m/s2\"},");
    body.append("{\"name\":\"az\",\"units\":\"m/s2\"},");
    body.append("{\"name\":\"gx\",\"units\":\"deg/s\"},");
    body.append("{\"name\":\"gy\",\"units\":\"deg/s\"},");
    body.append("{\"name\":\"gz\",\"units\":\"deg/s\"},");
    body.append("{\"name\":\"mx\",\"units\":\"uT\"},");
    body.append("{\"name\":\"my\",\"units\":\"uT\"},");
    body.append("{\"name\":\"mz\",\"units\":\"uT\"}");
    body.append("],\"values\":[");
    
    for (int i = 0; i < num_samples; i++) {
        body.append("[");
        for (int j = 0; j < INPUT_DIM; j++) {
            body.append(samples[i][j], 4);
            if (j < INPUT_DIM - 1) body.append(",");
        }
        body.append("]");
        if (i < num_samples - 1) body.append(",");
    }
    body.append("]}}");
    
    char url[192];
    snprintf(url, sizeof(url), "http://%s:%d/upload-data?label=%s&client=%s&instance=%d",
             SERVER_IP, SERVER_PORT, label, CLIENT_ID, instance);
    
    char response[512];
    int status = httpPost(url, body.data, response, sizeof(response));
    EVAL_LOG("UPLOAD kind=raw instance=%d class=%s bytes=%d ms=%.1f status=%d", instance, label,
             http_bytes, http_ms, status);
    
    if (status == 200) {
        ESP_LOGI(TAG, "Upload OK: %s (%d samples)", label, num_samples);
        return true;
    }
    ESP_LOGW(TAG, "Upload FAILED HTTP %d — %s", status, response);
    return false;
}

// ── Poll server for status ────────────────────────────────────────────────────
struct ServerStatus {
    int model_instance;   // newest instance with a finished model, 0 = none
    bool training_done;   // that model is the final one
    bool failed;          // the last pipeline run failed
};

static bool jsonTrue(const char* json, const char* key) {
    const char* p = strstr(json, key);
    if (!p) return false;
    p += strlen(key);
    while (*p == ' ') p++;
    return strncmp(p, "true", 4) == 0;
}

bool pollStatus(ServerStatus* st) {
    char url[128];
    snprintf(url, sizeof(url), "http://%s:%d/status", SERVER_IP, SERVER_PORT);
    if (!httpGet(url, net_http_response, sizeof(net_http_response))) return false;
    
    const char* mi = strstr(net_http_response, "\"model_instance\":");
    if (!mi) return false;
    st->model_instance = atoi(mi + strlen("\"model_instance\":"));
    st->training_done = jsonTrue(net_http_response, "\"training_done\":");
    st->failed = jsonTrue(net_http_response, "\"failed\":");
    return true;
}

// ── Tell the server this node has uploaded everything for an instance ─────────
// The server starts the pipeline once every node has reported.
bool triggerBuild(int instance) {
    char url[160];
    snprintf(url, sizeof(url), "http://%s:%d/build-and-extract?client=%s&instance=%d",
             SERVER_IP, SERVER_PORT, CLIENT_ID, instance);
    char response[512];
    int status = httpPost(url, "", response, sizeof(response));
    if (status == 200) return true;
    ESP_LOGW(TAG, "Build trigger failed HTTP %d — %s", status, response);
    return false;
}

// ── Download TFLite model from local server ───────────────────────────────────
bool downloadModelFromServer() {
    ESP_LOGI(TAG, "Downloading TFLite model from server...");
    
    char url[128];
    snprintf(url, sizeof(url), "http://%s:%d/models/model.tflite", SERVER_IP, SERVER_PORT);
    
    const int64_t dl_start = esp_timer_get_time();
    esp_http_client_config_t config = {};
    config.url = url;
    config.timeout_ms = 10000;
    
    esp_http_client_handle_t client = esp_http_client_init(&config);
    esp_err_t err = esp_http_client_open(client, 0);
    
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "HTTP open failed: %s", esp_err_to_name(err));
        esp_http_client_cleanup(client);
        return false;
    }
    
    int content_length = esp_http_client_fetch_headers(client);
    if (content_length <= 0 || content_length > MAX_MODEL_SIZE) {
        ESP_LOGE(TAG, "Invalid content length: %d", content_length);
        esp_http_client_close(client);
        esp_http_client_cleanup(client);
        return false;
    }
    
    int read_len = esp_http_client_read(client, (char*)tflite_model_buffer, content_length);
    esp_http_client_close(client);
    esp_http_client_cleanup(client);
    const int64_t dl_end = esp_timer_get_time();
    
    if (read_len != content_length) {
        ESP_LOGE(TAG, "Download incomplete: %d/%d", read_len, content_length);
        return false;
    }
    
    if (read_len < 2000 || tflite_model_buffer[0] != 0x1c) {
        ESP_LOGE(TAG, "Invalid model: %d bytes, first byte=0x%02x", read_len, tflite_model_buffer[0]);
        return false;
    }
    
    EVAL_LOG("DOWNLOAD kind=tflite bytes=%d ms=%.1f", read_len, (dl_end - dl_start) / 1000.0f);
    tflite_model_size = read_len;
    tflite_model_downloaded = true;
    tflite_initialized = false;
    
    ESP_LOGI(TAG, "TFLite model downloaded: %d bytes", tflite_model_size);
    return true;
}

// ── Initialize TFLite ────────────────────────────────────────────────────────
bool initTFLite() {
    if (!tflite_model_downloaded || tflite_model_size == 0) {
        ESP_LOGE(TAG, "No model downloaded");
        return false;
    }
    
    tflite_model = tflite::GetModel(tflite_model_buffer);
    if (tflite_model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "Model schema version mismatch");
        return false;
    }
    
    static tflite::MicroMutableOpResolver<10> resolver;
    static bool ops_added = false;
    if (!ops_added) {
        resolver.AddFullyConnected();
        resolver.AddRelu();
        resolver.AddSoftmax();
        resolver.AddReshape();
        ops_added = true;
    }
    
    // Rebuild the interpreter for every model, so a new model never reuses the
    // tensors that were allocated for the previous one.
    alignas(tflite::MicroInterpreter) static uint8_t interpreter_mem[sizeof(tflite::MicroInterpreter)];
    if (tflite_interpreter) tflite_interpreter->~MicroInterpreter();
    tflite_interpreter = new (interpreter_mem) tflite::MicroInterpreter(
        tflite_model, resolver, tensor_arena, TFLITE_ARENA_SIZE);
    
    if (tflite_interpreter->AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(TAG, "AllocateTensors failed");
        return false;
    }
    
    tflite_input = tflite_interpreter->input(0);
    tflite_output = tflite_interpreter->output(0);
    
    // The forward pass copies floats in and out, so refuse any other model.
    if (tflite_input->type != kTfLiteFloat32 || tflite_input->bytes != INPUT_DIM * sizeof(float) ||
        tflite_output->type != kTfLiteFloat32 || tflite_output->bytes != OUTPUT_DIM * sizeof(float)) {
        EVAL_LOG("MODEL_REJECTED in_type=%d in_bytes=%u out_type=%d out_bytes=%u",
                 (int)tflite_input->type, (unsigned)tflite_input->bytes,
                 (int)tflite_output->type, (unsigned)tflite_output->bytes);
        return false;
    }
    
    ESP_LOGI(TAG, "TFLite model initialized successfully (%d bytes)", tflite_model_size);
    tflite_initialized = true;
    return true;
}

// ── TFLite forward pass ───────────────────────────────────────────────────────
void forward_tflite(const float* x, float* out) {
    if (!tflite_initialized) {
        memset(out, 0, OUTPUT_DIM * sizeof(float));
        return;
    }
    
    memcpy(tflite_input->data.f, x, INPUT_DIM * sizeof(float));
    
    if (tflite_interpreter->Invoke() != kTfLiteOk) {
        ESP_LOGE(TAG, "TFLite Invoke failed");
        return;
    }
    
    memcpy(out, tflite_output->data.f, OUTPUT_DIM * sizeof(float));
}

// ═══════════════════════════════════════════════════════════════════════════════
// NETWORK TASK — Core 0, Priority 5
// Runs the training instances, then starts the single inference window
// ═══════════════════════════════════════════════════════════════════════════════
void network_task(void *pvParameters) {
    ServerStatus st = {};
    for (int instance = 1; !st.training_done; instance++) {
        EVAL_LOG("INSTANCE_START instance=%d", instance);
        
        // 1. Collect every class and upload the raw samples
        Command cmd = {CMD_COLLECT, instance};
        CollectResult result;
        xQueueSend(command_queue, &cmd, portMAX_DELAY);
        xQueueReceive(result_queue, &result, portMAX_DELAY);
        
        // 2. Ask for training, then wait until this instance's model exists
        while (!triggerBuild(instance)) vTaskDelay(pdMS_TO_TICKS(POLL_INTERVAL_MS));
        EVAL_LOG("CLOUD_WAIT_START instance=%d", instance);
        while (1) {
            if (pollStatus(&st)) {
                if (st.model_instance >= instance) break;
                if (st.failed) {
                    EVAL_LOG("CLOUD_FAILED instance=%d", instance);
                    triggerBuild(instance);
                }
            }
            vTaskDelay(pdMS_TO_TICKS(POLL_INTERVAL_MS));
        }
        EVAL_LOG("CLOUD_WAIT_END instance=%d", instance);
        
        // 3. Download and load it
        while (!(downloadModelFromServer() && initTFLite())) {
            ESP_LOGW(TAG, "Network: TFLite model not usable, retrying in 3s...");
            vTaskDelay(pdMS_TO_TICKS(POLL_INTERVAL_MS));
        }
        EVAL_LOG("MODEL_READY instance=%d kind=tflite bytes=%u arena=%u", instance,
                 (unsigned)tflite_model_size, (unsigned)tflite_interpreter->arena_used_bytes());
        EVAL_LOG("INSTANCE_END instance=%d", instance);
        evalLogMem("instance_end");
        if (st.training_done) EVAL_LOG("TRAIN_END rounds=%d", instance);
    }
    
    // Run the test window once. This task stays silent while it runs.
    xTaskNotifyGive(inference_task_handle);
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    EVAL_LOG("STACK network=%u collect=%u inference=%u",
             (unsigned)uxTaskGetStackHighWaterMark(NULL),
             (unsigned)uxTaskGetStackHighWaterMark(collect_task_handle),
             (unsigned)uxTaskGetStackHighWaterMark(inference_task_handle));
    EVAL_LOG("RUN_END");
    while (1) vTaskDelay(portMAX_DELAY);
}

// ═══════════════════════════════════════════════════════════════════════════════
// COLLECT TASK — Core 1, Priority 3
// Collects sensor data per class and uploads to local server
// ═══════════════════════════════════════════════════════════════════════════════
void collect_task(void *pvParameters) {
    static float class_samples[LOCAL_SAMPLES_PER_CLASS][INPUT_DIM];
    while (1) {
        Command cmd;
        if (xQueueReceive(command_queue, &cmd, portMAX_DELAY) != pdTRUE) continue;
        
        for (int cls = 0; cls < ACTIVE_CLASSES; cls++) {
            evalCollectClass(cmd.instance, cls, class_samples);
            // The server ignores a repeat it already forwarded, so retrying is safe
            while (!uploadSensorData(cmd.instance, CLASS_NAMES[cls], class_samples, LOCAL_SAMPLES_PER_CLASS))
                vTaskDelay(pdMS_TO_TICKS(POLL_INTERVAL_MS));
        }
        
        CollectResult result = {ACTIVE_CLASSES * LOCAL_SAMPLES_PER_CLASS, true};
        xQueueSend(result_queue, &result, portMAX_DELAY);
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// INFERENCE TASK — Core 1, Priority 4
// Runs the shared test window once the final model is loaded
// ═══════════════════════════════════════════════════════════════════════════════
static bool engine_tflite(const float* x, float* probs) {
    forward_tflite(x, probs);
    return tflite_initialized;
}

void inference_task(void *pvParameters) {
    static const EvalEngine engines[] = {{"tflite", engine_tflite}};
    while (1) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        evalInferenceWindow(engines, 1);
        xTaskNotifyGive(network_task_handle);
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// MAIN — Initialization and task creation
// ═══════════════════════════════════════════════════════════════════════════════
extern "C" void app_main(void) {
    // Suppress verbose logs
    esp_log_level_set("*", ESP_LOG_WARN);
    esp_log_level_set("EI_CLIENT", ESP_LOG_INFO);
    
    ESP_LOGI(TAG, "FL Client — ESP32 (ESP-IDF + TFLite + Edge Impulse)");
    evalLogBoot("S1");
    
    // Initialize NVS
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);
    
    // Initialize I2C
    i2c_master_init();
    
    // Wake MPU6050
    uint8_t wake_cmd[] = {0x6B, 0x00};
    i2c_cmd_handle_t cmd = i2c_cmd_link_create();
    i2c_master_start(cmd);
    i2c_master_write_byte(cmd, (0x68 << 1) | I2C_MASTER_WRITE, true);
    i2c_master_write(cmd, wake_cmd, 2, true);
    i2c_master_stop(cmd);
    i2c_master_cmd_begin(I2C_NUM_0, cmd, pdMS_TO_TICKS(100));
    i2c_cmd_link_delete(cmd);
    ESP_LOGI(TAG, "MPU6050 awake");
    
    // Create mutexes
    tflite_mutex = xSemaphoreCreateMutex();
    if (tflite_mutex == NULL) {
        ESP_LOGE(TAG, "Failed to create mutex");
        return;
    }
    
    // Create queues
    command_queue = xQueueCreate(1, sizeof(Command));
    result_queue = xQueueCreate(1, sizeof(CollectResult));
    
    if (command_queue == NULL || result_queue == NULL) {
        ESP_LOGE(TAG, "Failed to create queues");
        return;
    }
    
    ESP_LOGI(TAG, "FreeRTOS primitives created");
    
    // Initialize WiFi
    wifi_init_sta();
    ESP_LOGI(TAG, "WiFi initialized");
    
    // Create tasks
    xTaskCreatePinnedToCore(network_task, "network", 8192, NULL, 5, &network_task_handle, 0);
    xTaskCreatePinnedToCore(collect_task, "collect", 8192, NULL, 3, &collect_task_handle, 1);
    xTaskCreatePinnedToCore(inference_task, "inference", 4096, NULL, 4, &inference_task_handle, 1);
    
    ESP_LOGI(TAG, "All tasks created");
    evalLogMem("ready");
    
    // Block forever
    while (1) {
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}
