"""Check that S1, S2 and S3 run under the same conditions.

python tools/check_conditions.py          check only
python tools/check_conditions.py --sync   copy the shared files first
"""
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
S1 = ROOT / "S1/esp32_edgeimpulse"
S2 = ROOT / "S2/FL_client_esp32_V2"
S3 = ROOT / "S3/FL_client_esp32_tflite"
COPIES = {
    "eval_common.h": [S1 / "main", S2, S3 / "main"],
    "eval_server_log.py": [ROOT / "S1", ROOT / "S2", ROOT / "S3"],
}
SDK = ["CONFIG_COMPILER_OPTIMIZATION_SIZE=y", "CONFIG_FREERTOS_HZ=1000",
       "CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ=160", "CONFIG_ESPTOOLPY_FLASHMODE=\"dio\"",
       "CONFIG_ESPTOOLPY_FLASHFREQ=\"40m\"", "CONFIG_ESP_WIFI_STATIC_RX_BUFFER_NUM=8",
       "CONFIG_ESP_CONSOLE_UART_BAUDRATE=115200"]
problems = []


def body(path, name):
    """Source of one C++ function, without comments and whitespace."""
    text = path.read_text(encoding="utf-8")
    m = re.search(r"^[\w ]+\b" + name + r"\([^;{]*\)\s*\{", text, re.M)
    if not m:
        problems.append(f"{path.name}: function {name} not found")
        return ""
    depth, i = 1, m.end()
    while depth:
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        i += 1
    code = re.sub(r"//.*", "", text[m.end():i])
    return re.sub(r"\s+", "", code).replace("forward_manual", "forward")


for name, folders in COPIES.items():
    master = ROOT / "common" / name
    for folder in folders:
        if "--sync" in sys.argv:
            shutil.copyfile(master, folder / name)
        copy = folder / name
        if not copy.exists() or copy.read_bytes() != master.read_bytes():
            problems.append(f"{copy.relative_to(ROOT)} differs from common/{name}")

for project in (S1, S3):
    lines = set((project / "sdkconfig").read_text(encoding="utf-8").splitlines())
    problems += [f"{project.name}/sdkconfig: missing {s}" for s in SDK if s not in lines]

fqbn = (S2 / "sketch.yaml").read_text() if (S2 / "sketch.yaml").exists() else ""
problems += [f"S2 sketch.yaml: missing {o}" for o in ("CPUFreq=160", "FlashMode=dio", "FlashFreq=40")
             if o not in fqbn]

s2_ino, s3_cpp = S2 / "FL_client_esp32_V2.ino", S3 / "main/main.cpp"
for fn in ("forward", "sgd_step", "cross_entropy"):
    if body(s2_ino, fn) != body(s3_cpp, "forward_manual" if fn == "forward" else fn):
        problems.append(f"S2 and S3 use a different {fn}()")

print("\n".join("DIFFERENT: " + p for p in problems) or "All checked conditions match.")
sys.exit(bool(problems))
