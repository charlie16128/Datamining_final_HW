from pathlib import Path
import hashlib
import json
import tomllib

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["ticker", "signal_date"]
FEATURES = [f"F{i}" for i in range(1, 11)]
LABELS = [1, 0, -1]
LABEL_NAMES = {1: "大漲", 0: "盤整", -1: "大跌"}
METHODS = ["baseline", "association", "anomaly"]
METHOD_NAMES = dict(zip(METHODS, ["相似度基準法", "A 關聯規則", "D 異常偵測"]))


def config(path=None):
    with Path(path or ROOT / "config/experiment.toml").open("rb") as f:
        return tomllib.load(f)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_csv(path, frame):
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, lineterminator="\n")
    temporary.replace(path)
