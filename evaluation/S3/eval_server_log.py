"""Timestamped event log for the S1, S2 and S3 servers (runs on the PC only).

Master copy: evaluation/common/eval_server_log.py. Sync with
python tools/check_conditions.py --sync
"""
import json
import os
import threading
import time

CONVERGENCE_LOSS = 0.01
MIN_CLIENTS = 2

# 0 = train until loss < CONVERGENCE_LOSS. N = run exactly N rounds.
EVAL_ROUNDS = int(os.getenv("EVAL_ROUNDS", "0"))
EVAL_TAG = os.getenv("EVAL_TAG", "dry")
if EVAL_TAG not in ("dry", "official"):
    raise SystemExit("EVAL_TAG must be 'dry' or 'official'")
if EVAL_ROUNDS < 0:
    raise SystemExit("EVAL_ROUNDS must be 0 or more")

_lock = threading.Lock()
_path = None


def run_dir():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", EVAL_TAG)


def start(system):
    """Open a new log file for this server run."""
    global _path
    os.makedirs(run_dir(), exist_ok=True)
    _path = os.path.join(run_dir(), f"{system}_server_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")
    event("RUN", system=system, tag=EVAL_TAG, rounds=EVAL_ROUNDS, target_loss=CONVERGENCE_LOSS)
    print(f"[EVAL] Server log: {_path}")


def event(name, **fields):
    if _path is None:
        return
    line = json.dumps({"time": round(time.time(), 3), "event": name, **fields})
    with _lock, open(_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def training_done(round_number, loss):
    """The one stop rule used by S2 and S3. Returns (done, reason)."""
    if EVAL_ROUNDS:
        return round_number >= EVAL_ROUNDS, f"fixed {EVAL_ROUNDS} rounds, loss {loss:.5f}"
    return loss < CONVERGENCE_LOSS, f"loss {loss:.5f} < {CONVERGENCE_LOSS}"
