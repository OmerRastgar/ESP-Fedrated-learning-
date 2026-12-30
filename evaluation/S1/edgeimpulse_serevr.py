import traceback
import json
import os
import io
import re
import threading
import time
import zipfile
import requests
from flask import Flask, request, jsonify, send_from_directory
from dotenv import load_dotenv

load_dotenv()

import eval_server_log as eval_log

app = Flask(__name__)

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
EI_STUDIO_URL = "https://studio.edgeimpulse.com/v1"
EI_INGESTION_URL = "https://ingestion.edgeimpulse.com/api/training/data"

PROJECT_ID = int(os.getenv("EDGE_IMPULSE_PROJECT_ID", "0"))
API_KEY = os.getenv("EDGE_IMPULSE_API_KEY", "")

STATIC_MODEL_DIR = "./static_bin"
os.makedirs(STATIC_MODEL_DIR, exist_ok=True)

EXPECTED_CLASSES = {"STILL", "WALKING", "SHAKING", "TAPPING"}

# Edge Impulse has no "stop at this loss" setting. On the last instance the
# server retrains with more cycles until the training loss is below the target.
EI_START_CYCLES = 50
EI_MAX_CYCLES = int(os.getenv("EI_MAX_CYCLES", "1600"))   # protects the cloud quota

lock = threading.Lock()
uploads = {}          # (instance, client) -> set of labels accepted by Edge Impulse
reported = {}         # instance -> set of clients that finished uploading
failures = {}         # instance -> failed pipeline runs
MAX_FAILURES = 3      # then wait for the operator instead of using more cloud time
state = {
    "building": False,
    "model_instance": 0,      # newest instance with a finished model
    "training_done": False,
    "failed": False,
    "error": None,
    "message": "Waiting for data",
}

# ── HELPER: JOB POLLING LOGIC ──────────────────────────────────────────────────
def wait_for_job(job_id, job_name):
    """Polls the Edge Impulse API with network resilience and error logging."""
    headers = {"x-api-key": API_KEY}
    status_url = f"{EI_STUDIO_URL}/api/{PROJECT_ID}/jobs/{job_id}/status"
    
    while True:
        try:
            res = requests.get(status_url, headers=headers, timeout=10)
            if res.status_code != 200:
                raise Exception(f"Failed to poll {job_name} job status. HTTP {res.status_code}")
                
            job_status = res.json().get("job", {})
            
            if job_status.get("finishedSuccessful"):
                print(f"  ✅ {job_name} complete!")
                return True
                
            elif job_status.get("finished"):
                # Job failed on the cloud side, let's fetch the logs
                log_url = f"{EI_STUDIO_URL}/api/{PROJECT_ID}/jobs/{job_id}/stdout"
                try:
                    log_res = requests.get(log_url, headers=headers, timeout=10)
                    error_details = log_res.text if log_res.status_code == 200 else "Could not retrieve logs."
                    print(f"\n❌ {job_name} FAILED ON CLOUD!")
                    print("--- BEGIN CLOUD LOG ---")
                    print(error_details[-1500:]) 
                    print("--- END CLOUD LOG ---\n")
                except requests.exceptions.RequestException:
                    print(f"\n❌ {job_name} FAILED ON CLOUD! (Could not fetch logs due to network error)")
                
                raise Exception(f"{job_name} job failed on the cloud platform.")
                
            print(f"  ...{job_name} processing, waiting 3 seconds...")
            time.sleep(3)
            
        # Catch momentary internet drops or DNS failures and just try again
        except requests.exceptions.RequestException as e:
            print(f"  ⚠️ Network glitch while polling: {str(e)[:50]}... Retrying in 3s...")
            time.sleep(3)
            continue

def ei(method, path, **kwargs):
    """One Edge Impulse Studio call. Raises unless it succeeded."""
    res = requests.request(method, f"{EI_STUDIO_URL}/api/{PROJECT_ID}{path}",
                           headers={"x-api-key": API_KEY}, timeout=60, **kwargs)
    if res.status_code != 200:
        raise RuntimeError(f"{method} {path}: HTTP {res.status_code} {res.text[:300]}")
    body = res.json()
    if not body.get("success", True):
        raise RuntimeError(f"{method} {path}: {body.get('error')}")
    return body


def timed_job(step, instance, start_job):
    """Start a cloud job, wait for it, log how long it took. Returns its id."""
    t0 = time.perf_counter()
    job_id = start_job()["id"]
    wait_for_job(job_id, step)
    eval_log.event("CLOUD_STEP", instance=instance, step=step,
                   ms=round((time.perf_counter() - t0) * 1000))
    return job_id


def last_training_loss(text):
    """Training loss of the last epoch in a Keras log, or None."""
    found = re.findall(r"(?<![A-Za-z_])loss:\s*([0-9.]+(?:[eE][-+]?\d+)?)", text)
    return float(found[-1]) if found else None

# ── 1. DATA INGESTION POINT FROM ESP32 ─────────────────────────────────────────
@app.route('/upload-data', methods=['POST'])
def handle_esp32_data():
    esp_payload = request.get_json()
    if not esp_payload:
        return jsonify({"error": "Missing JSON payload"}), 400

    label = request.args.get("label", "UNKNOWN").upper()
    client = request.args.get("client", "unknown")
    instance = request.args.get("instance", type=int)
    if label not in EXPECTED_CLASSES or not instance:
        return jsonify({"error": "label and instance are required"}), 400

    # A node repeats an upload when the reply got lost. Do not store it twice.
    with lock:
        if label in uploads.get((instance, client), set()):
            return jsonify({"status": "Already received"}), 200

    name = f"{label}_i{instance}_{client}_{int(time.time())}.json"
    raw_dir = os.path.join(eval_log.run_dir(), "S1_raw")
    os.makedirs(raw_dir, exist_ok=True)
    with open(os.path.join(raw_dir, name), "w", encoding="utf-8") as f:
        json.dump(esp_payload, f)

    t0 = time.perf_counter()
    try:
        ei_response = requests.post(EI_INGESTION_URL, json=esp_payload, timeout=30, headers={
            "x-api-key": API_KEY, "x-label": label, "x-file-name": name})
    except requests.exceptions.RequestException as e:
        return jsonify({"error": "Failed to proxy data", "details": str(e)}), 502
    ms = round((time.perf_counter() - t0) * 1000, 1)
    eval_log.event("INGEST", instance=instance, client=client, label=label,
                   bytes=request.content_length, ei_ms=ms, status=ei_response.status_code)
    if ei_response.status_code not in (200, 201):
        print(f"❌ Edge Impulse rejected {name}: {ei_response.text[:300]}")
        return jsonify({"error": "Edge Impulse rejected data"}), 502

    with lock:
        uploads.setdefault((instance, client), set()).add(label)
    print(f"  Stored {label} from {client}, instance {instance}")
    return jsonify({"status": "Success"}), 200

# ── 2. STATUS ENDPOINT FOR ESP32 POLLING ─────────────────────────────────────
@app.route('/status', methods=['GET'])
def get_status():
    with lock:
        return jsonify(state), 200

# ── 3. PIPELINE (FEATURES -> TRAIN -> BUILD -> EXTRACT) ────────────────────────
@app.route('/build-and-extract', methods=['POST'])
def request_build():
    """A node reports that it uploaded everything. Starts once all nodes have."""
    client = request.args.get("client", "unknown")
    instance = request.args.get("instance", type=int)
    with lock:
        missing = EXPECTED_CLASSES - uploads.get((instance, client), set())
        if missing:
            return jsonify({"error": "Missing class data", "missing": sorted(missing)}), 400
        reported.setdefault(instance, set()).add(client)
        waiting = eval_log.MIN_CLIENTS - len(reported[instance])
        if (waiting <= 0 and not state["building"] and state["model_instance"] < instance
                and failures.get(instance, 0) < MAX_FAILURES):
            state.update(building=True, failed=False, error=None,
                         message=f"Instance {instance}: pipeline started")
            threading.Thread(target=run_pipeline, args=(instance,), daemon=True).start()
    return jsonify({"status": "Accepted", "waiting_for_nodes": max(0, waiting)}), 200


def run_pipeline(instance):
    t0 = time.perf_counter()
    try:
        final = instance >= eval_log.EVAL_ROUNDS
        loss, cycles = build_model(instance, final)
        reached = loss is not None and loss < eval_log.CONVERGENCE_LOSS
        eval_log.event("INSTANCE_MODEL", instance=instance, loss=loss, cycles=cycles,
                       ms=round((time.perf_counter() - t0) * 1000))
        if final:
            eval_log.event("TRAINING_DONE", rounds=instance, loss=loss,
                           reason="target loss reached" if reached else "not_converged")
            if not reached:
                print(f"⚠️  Not converged: training loss {loss} after {cycles} cycles")
        with lock:
            state.update(building=False, model_instance=instance, training_done=final,
                         message=f"Model {instance} ready")
        print(f"🎉 Instance {instance} model ready (loss {loss}, {cycles} cycles)")
    except Exception as e:
        traceback.print_exc()
        eval_log.event("CLOUD_ERROR", instance=instance, error=str(e))
        with lock:
            reported.pop(instance, None)      # nodes report again to retry
            failures[instance] = failures.get(instance, 0) + 1
            if failures[instance] >= MAX_FAILURES:
                print(f"❌ Instance {instance} failed {MAX_FAILURES} times. Fix it and restart the run.")
            state.update(building=False, failed=True, error=str(e), message="Pipeline failed")


def train(instance, learn_id, cycles):
    config = {
        "mode": "visual",
        "trainingCycles": cycles,
        "learningRate": 0.0005,
        "batchSize": 16,
        "trainTestSplit": 0.8,
        # Force this exact architecture
        "visualLayers": [
            {"type": "dense", "neurons": 16},
            {"type": "dense", "neurons": 8}
        ]
    }
    # Save the settings first, otherwise the API answers "Not updated configuration"
    ei("POST", f"/training/keras/{learn_id}", json=config)
    job = timed_job("train", instance, lambda: ei("POST", f"/jobs/train/keras/{learn_id}", json=config))

    items = ei("GET", f"/jobs/{job}/stdout", params={"limit": 1000}).get("stdout", [])
    text = "".join(i.get("data", "") for i in sorted(items, key=lambda i: i.get("created", "")))
    log_file = os.path.join(eval_log.run_dir(), f"S1_train_i{instance}_c{cycles}_{job}.txt")
    with open(log_file, "w", encoding="utf-8") as f:
        f.write(text)
    loss = last_training_loss(text)
    if loss is None:
        raise RuntimeError(f"No training loss found in the Edge Impulse log, see {log_file}")
    eval_log.event("CLOUD_TRAIN", instance=instance, cycles=cycles, loss=loss)
    print(f"  Training loss after {cycles} cycles: {loss}")
    return loss


def build_model(instance, final):
    """Train on all data uploaded so far and store the .tflite. Returns (loss, cycles)."""
    print(f"\n🔍 Instance {instance}: reading the impulse...")
    impulse = ei("GET", "/impulse").get("impulse", {})
    dsp_blocks = impulse.get("dspBlocks", [])
    learn_blocks = impulse.get("learnBlocks", [])
    if not dsp_blocks or not learn_blocks:
        raise RuntimeError("Impulse blocks not found. Save your impulse in Studio first.")
    eval_log.event("IMPULSE", inputs=impulse.get("inputBlocks"), dsp=dsp_blocks)
    dsp_id, learn_id = dsp_blocks[0]["id"], learn_blocks[0]["id"]

    timed_job("features", instance,
              lambda: ei("POST", "/jobs/generate-features", json={"dspId": dsp_id}))

    cycles = EI_START_CYCLES
    loss = train(instance, learn_id, cycles)
    # Every training starts from scratch, so the cycle count grows instead of adding up.
    while final and loss >= eval_log.CONVERGENCE_LOSS and cycles * 2 <= EI_MAX_CYCLES:
        cycles *= 2
        loss = train(instance, learn_id, cycles)

    # "tflite" keeps the model as a plain TFLite array. float32 is what the
    # firmware feeds it, and is the same number format as S2 and S3.
    timed_job("build", instance, lambda: ei("POST", "/jobs/build-ondevice-model?type=zip",
                                            json={"engine": "tflite", "modelType": "float32"}))

    t0 = time.perf_counter()
    download = requests.get(f"{EI_STUDIO_URL}/api/{PROJECT_ID}/deployment/download",
                            params={"type": "zip", "modelType": "float32", "engine": "tflite"},
                            headers={"x-api-key": API_KEY}, timeout=120)
    if download.status_code != 200:
        raise RuntimeError(f"Model download failed: HTTP {download.status_code}")
    model = extract_tflite(download.content)
    with open(os.path.join(STATIC_MODEL_DIR, "model.tflite"), "wb") as f:
        f.write(model)
    eval_log.event("CLOUD_STEP", instance=instance, step="download_zip",
                   ms=round((time.perf_counter() - t0) * 1000), model_bytes=len(model))
    return loss, cycles


def extract_tflite(zip_content):
    with zipfile.ZipFile(io.BytesIO(zip_content)) as z:
        names = z.namelist()
        plain = next((n for n in names if n.endswith(".tflite")), None)
        if plain:
            model = z.read(plain)
        else:
            cpp = next((n for n in names if n.endswith((".cpp", ".h")) and "tflite_learn_" in n), None)
            if not cpp:
                raise RuntimeError("No .tflite file or C++ model array in the archive")
            array = re.search(r"=\s*\{([\s\S]*?)\};", z.read(cpp).decode("utf-8"))
            if not array:
                raise RuntimeError(f"Could not read the model array in {cpp}")
            model = bytes(int(x, 16) for x in array.group(1).split(",") if x.strip())
    if model[4:8] != b"TFL3":
        raise RuntimeError("The extracted file is not a TFLite model")
    return model


def check_start():
    """Refuse to start a run whose conditions would not match S2 and S3."""
    if not eval_log.EVAL_ROUNDS:
        raise SystemExit("Set EVAL_ROUNDS to the number of rounds the S2/S3 run used.")
    if not PROJECT_ID or not API_KEY:
        raise SystemExit("Set EDGE_IMPULSE_PROJECT_ID and EDGE_IMPULSE_API_KEY in .env")
    impulse = ei("GET", "/impulse").get("impulse", {})
    window = (impulse.get("inputBlocks") or [{}])[0].get("windowSizeMs")
    dsp = [b.get("type") for b in impulse.get("dspBlocks", [])]
    print(f"[EVAL] Impulse: window {window} ms, processing {dsp}")
    if window != 200 or dsp != ["raw"]:
        print("⚠️  S2 and S3 feed one raw sample (9 values) to the model. That needs a 200 ms window "
              "and the Raw data block. The firmware rejects a model with any other input size.")
    count = ei("GET", "/raw-data/count", params={"category": "training"})["count"]
    if count:
        text = f"The Edge Impulse project already holds {count} training samples."
        if eval_log.EVAL_TAG == "official":
            raise SystemExit(text + " Empty it in Studio before an official run.")
        print("⚠️  " + text + " They will be part of this dry run.")

# ── 4. STATIC FILE ENDPOINT FOR ESP32 ──────────────────────────────────────────
@app.route('/models/model.tflite', methods=['GET'])
def serve_model_to_esp32():
    return send_from_directory(STATIC_MODEL_DIR, "model.tflite", as_attachment=True)

if __name__ == '__main__':
    check_start()
    eval_log.start("S1")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)