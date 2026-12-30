"""Run each evaluation server against two simulated nodes. No hardware, no cloud.

python tools/test_servers.py
"""
import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import time
import types
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NODES = ["esp32-node-A", "esp32-node-B"]
CASES = [("S2", 0), ("S2", 3), ("S3", 0), ("S3", 3), ("S1", 3)]


def load(folder, filename):
    sys.path.insert(0, str(ROOT / folder))
    spec = importlib.util.spec_from_file_location("server", ROOT / folder / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def wait_until(condition):
    end = time.time() + 20
    while not condition():
        assert time.time() < end, "timed out"
        time.sleep(0.02)


def test_fl(system, rounds):
    import numpy as np
    if system == "S3":   # TensorFlow is not needed to test the round logic
        converted = []
        fake = types.ModuleType("tflite_model_manager")
        fake.update_tflite_model = lambda w: converted.append(np.shape(w[0]))
        fake.get_tflite_model_path = lambda: str(ROOT / "S3/tflite_models/fl_model.tflite")
        fake.get_model_data_header = lambda: ""
        sys.modules["tflite_model_manager"] = fake
    s = load(system, "fl_server.py" if system == "S3" else "fl_server 2.py")
    s.save_plots = lambda: None
    http = s.app.test_client()
    for n in NODES:
        assert http.post("/register", json={"client_id": n}).status_code == 200

    # Loss is flat for 7 rounds (the old plateau stop), then drops below 0.01 in
    # round 13 (past both old round caps).
    losses = [0.5] * 7 + [0.4, 0.3, 0.2, 0.1, 0.05, 0.009]
    rng = np.random.default_rng(1)
    expected = rounds or 13
    for r in range(1, expected + 1):
        sent = []
        for n in NODES:
            wait_until(lambda: s.state.phase == "training" and s.state.round_number == r)
            other = NODES[1 - NODES.index(n)]
            assert http.get(f"/status?client_id={other}").json["instruction"] == "wait"
            reply = http.get(f"/status?client_id={n}")
            assert reply.json["instruction"] == "train" and reply.json["round"] == r
            assert len(reply.data) < 8191, f"reply of {len(reply.data)} bytes overflows the S3 buffer"
            flat = [round(float(v), 6) for v in rng.normal(size=332)]
            sent.append(flat)
            ok = http.post("/update", json={"client_id": n, "n_samples": 160, "weights": flat,
                                            "epoch_losses": [1.0, losses[r - 1]]})
            assert ok.status_code == 200, ok.data
    wait_until(lambda: s.state.phase == "converged")
    mean = np.mean(sent, axis=0)
    for _ in range(3):
        for n in NODES:
            reply = http.get(f"/status?client_id={n}").json
            assert reply["instruction"] == "inference" and reply["round"] == expected
            got = np.concatenate([np.ravel(layer) for layer in reply["weights"]])
            assert np.allclose(got, mean)
    if system == "S3":
        done = len(converted)
        assert http.get("/download_tflite").status_code == 200
        assert len(converted) == done == expected, "download converted the model again"


def test_s1(rounds):
    os.environ.update(EDGE_IMPULSE_PROJECT_ID="1", EDGE_IMPULSE_API_KEY="test")
    s = load("S1", "edgeimpulse_serevr.py")
    model = (ROOT / "S3/tflite_models/fl_model.tflite").read_bytes()
    calls, stored = [], []
    # Final instance: 50 and 100 cycles miss the target, 200 reaches it.
    loss_for = {50: 0.2, 100: 0.05, 200: 0.008}

    class Reply:
        status_code, text = 200, ""

        def __init__(self, body=None, content=b""):
            self.body, self.content = body or {}, content

        def json(self):
            return {"success": True, **self.body}

    def studio(method, url, **kw):
        path = url.split("/api/1")[1]
        calls.append((path, kw.get("json")))
        if path == "/impulse":
            return Reply({"impulse": {"inputBlocks": [{"windowSizeMs": 200}],
                                      "dspBlocks": [{"id": 2, "type": "raw"}], "learnBlocks": [{"id": 3}]}})
        if path == "/raw-data/count":
            return Reply({"count": len(stored)})
        if path.endswith("/stdout"):
            cycles = [c[1]["trainingCycles"] for c in calls if "/jobs/train" in c[0]][-1]
            # newest line first, to check that the lines are put in order
            return Reply({"stdout": [
                {"created": "2026-01-01T00:00:02Z",
                 "data": f"Epoch {cycles}/{cycles}\n16/16 - 0s - loss: {loss_for[cycles]} - val_loss: 0.9\n"},
                {"created": "2026-01-01T00:00:01Z", "data": "16/16 - 0s - loss: 1.3 - val_loss: 1.5\n"}]})
        return Reply({"id": len(calls)})

    def get(url, **kw):
        if url.endswith("/status"):
            return Reply({"job": {"finishedSuccessful": True}})
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("tflite-model/tflite_learn_3.cpp",
                       "const unsigned char m[] = {" + ", ".join(hex(b) for b in model) + "};")
        return Reply(content=buf.getvalue())

    def post(url, **kw):
        assert "ingestion" in url
        stored.append(kw["headers"]["x-file-name"])
        return Reply()

    s.requests.request, s.requests.get, s.requests.post = studio, get, post
    s.STATIC_MODEL_DIR = str(s.eval_log.run_dir())
    s.check_start()
    http = s.app.test_client()
    assert http.get("/status").json["model_instance"] == 0, "leftover model offered"
    for k in range(1, rounds + 1):
        for n in NODES:
            early = http.post(f"/build-and-extract?client={n}&instance={k}")
            assert early.status_code == 400, "build accepted without data"
            for label in ("STILL", "WALKING", "SHAKING", "TAPPING"):
                url = f"/upload-data?label={label}&client={n}&instance={k}"
                assert http.post(url, json={"payload": 1}).status_code == 200
                assert http.post(url, json={"payload": 1}).json["status"] == "Already received"
            assert http.post(f"/build-and-extract?client={n}&instance={k}").status_code == 200
            if n == NODES[0]:
                assert not http.get("/status").json["building"], "started before node B finished"
        wait_until(lambda: not http.get("/status").json["building"])
        st = http.get("/status").json
        assert st["model_instance"] == k and st["training_done"] == (k == rounds) and not st["failed"], st
    assert len(stored) == rounds * 8 and len(set(stored)) == len(stored)
    cycles = [c[1]["trainingCycles"] for c in calls if "/jobs/train" in c[0]]
    assert cycles == [50] * rounds + [100, 200], cycles
    builds = [c[1] for c in calls if "build-ondevice" in c[0]]
    assert all(b["modelType"] == "float32" for b in builds)
    assert (Path(s.STATIC_MODEL_DIR) / "model.tflite").read_bytes() == model
    s.eval_log.EVAL_TAG = "official"
    try:
        s.check_start()
    except SystemExit:
        return
    raise AssertionError("official run started on a non-empty project")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        import tempfile
        system, rounds = sys.argv[1], int(sys.argv[2])
        with tempfile.TemporaryDirectory() as tmp:
            sys.path.insert(0, str(ROOT / system))
            import eval_server_log
            eval_server_log.run_dir = lambda: tmp
            eval_server_log.start(system)
            os.chdir(tmp)
            with contextlib.redirect_stdout(io.StringIO()):
                test_s1(rounds) if system == "S1" else test_fl(system, rounds)
            log = [json.loads(l) for l in open(eval_server_log._path)]
            assert sum(e["event"] == "TRAINING_DONE" for e in log) == 1
            os.chdir(ROOT)
        sys.exit(0)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
    procs = [(c, subprocess.Popen([sys.executable, __file__, c[0], str(c[1])], stderr=subprocess.PIPE,
                                  stdout=subprocess.DEVNULL, text=True, encoding="utf-8",
                                  env={**env, "EVAL_ROUNDS": str(c[1]), "EVAL_TAG": "dry"})) for c in CASES]
    failed = 0
    for (system, rounds), p in procs:
        err = p.communicate(timeout=60)[1]
        rule = f"exactly {rounds} rounds" if rounds else "until loss < 0.01"
        print(f"{'FAIL' if p.returncode else 'ok  '} {system} {rule}")
        if p.returncode:
            failed += 1
            print(err[-1500:])
    sys.exit(bool(failed))
