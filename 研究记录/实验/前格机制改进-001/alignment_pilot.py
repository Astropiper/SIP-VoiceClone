#!/usr/bin/env python3
"""Alignment pilot: Qwen3-ForcedAligner CPU run on existing weights.

Produces per-pronunciation-slot frame allocation aligned to HuBERT 12.47ms/20ms grid.
"""

import argparse
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

# Remote server config
REMOTE_HOST = "5090-1"
REMOTE_WORK_ROOT = Path("/data/wsl/语音信息合成/实验")
DOCKER_IMAGE = "verl-0.7:latest"
ALIGNER_MODEL = "/data/wsl/docker-runs/voice_short_c67_c_x6/models/Qwen3-ForcedAligner-0.6B"
VENV_SITE = "/data/wsl/docker-runs/voice_short_c67_c_x6/venv/lib/python3.12/site-packages"
PYPINYIN_PKG = "/data/wsl/语音信息合成/实验/扩量短训-001/packages/pypinyin"
SIP_TTS = "/data/wsl/语音信息合成/程序/SIP-VoiceClone/tts"
TTSPKYIN = "/data/wsl/语音信息合成/程序/SIP-VoiceClone/venv-cu121/lib/python3.12/site-packages/pypinyin"
# Data manifests (remote paths)
TRAIN_MANIFEST = "/data/wsl/语音信息合成/实验/字音扩量-task21-ncZLmW/training-private.jsonl"
DEV_MANIFEST = "/data/wsl/语音信息合成/实验/整句续练对照-001/cases.jsonl"
EVAL_PRIVATE = "/data/wsl/语音信息合成/实验/字音扩量-task21-ncZLmW/eval-private.json"
ALLOCATION_JSON = "/data/wsl/语音信息合成/实验/字音扩量-task21-ncZLmW/allocation.json"
TARGETS_PT = "/data/wsl/语音信息合成/实验/字音扩量-task21-ncZLmW/targets.pt"

# HuBERT frame constants (from project CONTRACT)
HUBERT_FIRST_FRAME_S = 199.5 / 16000  # 12.46875 ms = 12.47 ms
HUBERT_FRAME_STEP_S = 320 / 16000     # 20 ms
RECEPTIVE_FIELD = 400
FRAME_STRIDE = 320
SAMPLE_RATE = 16000

# Pilot config
N_TRAIN = 2
N_DEV = 2
MAX_THREADS = 5

PLACEHOLDER = "{PLACEHOLDER}"


def ssh_run(cmd, capture=True, check=True, timeout=600):
    """Run command on remote host via SSH."""
    full = ["ssh", "-o", "ConnectTimeout=10", "-o", "BatchMode=yes", REMOTE_HOST, cmd]
    return subprocess.run(full, capture_output=capture, text=True, check=check, timeout=timeout)


def ssh_write(path, content):
    """Write file on remote via stdin cat."""
    escaped = content.replace("'", "'\\''")
    cmd = f"cat > {path} << 'EOF'\n{content}\nEOF"
    return ssh_run(cmd, check=True)


def remote_pilot_dir(pilot_name):
    """Create and return new private pilot directory on remote."""
    dir_path = str(REMOTE_WORK_ROOT / pilot_name)
    ssh_run(f"mkdir -p -m 0700 {dir_path}")
    return dir_path


def worker_template():
    return r'''
#!/usr/bin/env python3
import json
import os
import sys
import tempfile
import hashlib
import traceback
from pathlib import Path

# Ensure offline mode and CPU
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import torch
torch.set_num_threads({{NUM_THREADS}})
torch.set_num_interop_threads(1)

sys.path.insert(0, {{VENV_SITE}})
sys.path.insert(0, '/srv')

from qwen_asr.inference.qwen3_forced_aligner import Qwen3ForcedAligner
import soundfile as sf
import librosa
import numpy as np

FIRST_FRAME_S = {{HUBERT_FIRST_FRAME_S}}
FRAME_STEP_S = {{HUBERT_FRAME_STEP_S}}
RECEPTIVE_FIELD = {{RECEPTIVE_FIELD_INT}}
FRAME_STRIDE = {{FRAME_STRIDE_INT}}
SAMPLE_RATE = {{SAMPLE_RATE_INT}}

print("[pilot] Loading Qwen3-ForcedAligner...", flush=True)
aligner = Qwen3ForcedAligner.from_pretrained(
    {{ALIGNER_MODEL}},
    device_map="cpu",
    dtype=torch.float32,
)
print("[pilot] Aligner loaded", flush=True)

with open({{TRAIN_MANIFEST}}, encoding="utf-8") as f:
    train_rows = [json.loads(line) for line in f if line.strip()]
with open({{DEV_MANIFEST}}, encoding="utf-8") as f:
    dev_rows = [json.loads(line) for line in f if line.strip()]
with open({{EVAL_PRIVATE}}, encoding="utf-8") as f:
    eval_rows = json.load(f)

for i, (dev, eval_row) in enumerate(zip(dev_rows[:{{N_DEV_COUNT}}], eval_rows[:{{N_DEV_COUNT}}])):
    assert dev["text"] == eval_row["text"], f"Dev text mismatch at index {i}"

train_pick = [train_rows[i] for i in {{TRAIN_INDICES}}]
dev_pick = [dev_rows[i] for i in {{DEV_INDICES}}]
pilot_rows = [("train", r) for r in train_pick] + [("dev", r) for r in dev_pick]

# Rewrite absolute audio paths to docker-mounted paths
AUDIO_PREFIX = "/data/wsl/语音信息合成/实验/"
for _, r in pilot_rows:
    if r["audio"].startswith(AUDIO_PREFIX):
        r["audio"] = "/srv/exp/" + r["audio"][len(AUDIO_PREFIX):]
    elif r["audio"].startswith("/data/wsl/"):
        r["audio"] = "/srv/wsl/" + r["audio"][len("/data/wsl/"):]

import unicodedata
import re
_PUNCTUATION = str.maketrans({"。": ".", "、": ",", "’": "'", "‘": "'", "—": "-", "–": "-"})
_NUMBER = re.compile(
    r"(?P<sign>(?<![a-z0-9])[+-])?"
    r"(?P<whole>[0-9]{1,3}(?:,[0-9]{3})+(?![0-9])|[0-9]+)"
    r"(?:\.(?P<fraction>[0-9]+))?(?P<percent>%)?"
)
_NON_HAN_TOKEN = re.compile(r"[a-z]|[,.!?;:'-]|(?<=[a-z])\s+(?=[a-z])")
_DIGIT_TABLE = str.maketrans("0123456789", "零一二三四五六七八九")


def _cardinal_words(digits):
    digits = digits.zfill(12)
    parts = []
    needs_zero = False
    for start, group_unit in zip(range(0, 12, 4), ("亿", "万", "")):
        group = digits[start:start + 4]
        if group == "0000":
            needs_zero = bool(parts)
            continue
        for digit, place in zip(group, ("千", "百", "十", "")):
            if digit == "0":
                needs_zero = bool(parts)
                continue
            if needs_zero:
                parts.append("零")
            if parts or digit != "1" or place != "十":
                parts.append(digit.translate(_DIGIT_TABLE))
            parts.append(place)
            needs_zero = False
        parts.append(group_unit)
    return "".join(parts) or "零"


def _number_words(match):
    digits = match["whole"].replace(",", "")
    fraction = match["fraction"]
    following = match.string[match.end(): match.end() + 1]
    read_year = len(digits) == 4 and fraction is None and following == "年"
    read_digits = read_year or len(digits) > 12 or (len(digits) > 1 and digits.startswith("0"))
    number = digits.translate(_DIGIT_TABLE) if read_digits else _cardinal_words(digits)
    if fraction is not None:
        number += "点" + fraction.translate(_DIGIT_TABLE)
    if match["percent"]:
        number = "百分之" + number
    sign = {"+": "正", "-": "负", None: ""}[match["sign"]]
    return sign + number


def _non_han_tokens(text):
    tokens = []
    for match in _NON_HAN_TOKEN.finditer(text):
        token = match.group()
        if token.isalpha():
            token = f"en:{token}"
        elif token.isspace():
            token = "<space>"
        tokens.append(token)
    return tokens


def tokenize_text(text):
    try:
        from pypinyin import Style, lazy_pinyin
    except ModuleNotFoundError as exc:
        if exc.name != "pypinyin":
            raise
        raise RuntimeError("pypinyin not available") from exc
    normalized = unicodedata.normalize("NFKC", text).lower().translate(_PUNCTUATION)
    normalized = _NUMBER.sub(_number_words, normalized)
    tokens = lazy_pinyin(
        normalized,
        style=Style.TONE3,
        neutral_tone_with_five=True,
        tone_sandhi=True,
        errors=_non_han_tokens,
    )
    return tokens


with open({{ALLOCATION_JSON}}, encoding="utf-8") as f:
    alloc = json.load(f)
old_counts = alloc["counts"]

results = {
    "pilot_dir": {{PILOT_DIR}},
    "train_indices": {{TRAIN_INDICES}},
    "dev_indices": {{DEV_INDICES}},
    "sentences": [],
    "summary": {},
    "status": "running",
    "errors": []
}


def is_cjk(ch):
    c = ord(ch)
    return (0x4E00 <= c <= 0x9FFF or 0x3400 <= c <= 0x4DBF or
            0x20000 <= c <= 0x2A6DF or 0x2A700 <= c <= 0x2B73F or
            0x2B740 <= c <= 0x2B81F or 0x2B820 <= c <= 0x2CEAF or
            0xF900 <= c <= 0xFAFF)


for kind, row in pilot_rows:
    audio_path = row["audio"]
    text = row["text"]
    duration_s = row.get("duration_s", 0)

    print(f"[pilot] Processing {kind}: {text[:40]}...", flush=True)

    if not os.path.exists(audio_path):
        err = f"Audio not found: {audio_path}"
        print(f"[pilot] ERROR: {err}", flush=True)
        results["errors"].append({
            "kind": kind,
            "text_hash": hashlib.md5(text.encode()).hexdigest()[:8],
            "error": err
        })
        continue
    try:
        info = sf.info(audio_path)
        if info.channels != 1 or info.samplerate != SAMPLE_RATE:
            print(f"[pilot] WARNING: audio {audio_path} not mono/16k, will resample", flush=True)
    except Exception as e:
        print(f"[pilot] WARNING: cannot probe audio: {e}", flush=True)

    try:
        align_result = aligner.align(
            audio=audio_path,
            text=text,
            language="Chinese"
        )[0]
        items = [(it.text, float(it.start_time), float(it.end_time)) for it in align_result]
    except Exception as e:
        err = f"Alignment failed: {e}"
        print(f"[pilot] ERROR: {err}", flush=True)
        results["errors"].append({
            "kind": kind,
            "text_hash": hashlib.md5(text.encode()).hexdigest()[:8],
            "error": err
        })
        continue

    # Full text match: concatenate aligner tokens vs text CJK chars
    text_cjk = "".join(ch for ch in text if is_cjk(ch))
    aligner_text = "".join(it[0] for it in items)
    full_text_match = (text_cjk == aligner_text)

    # Verify non-overlapping, positive duration, reasonable range, total consistent
    valid_spans = True
    prev_end = 0.0
    total_audio_s = duration_s
    for _, start, end in items:
        if not (start >= prev_end - 1e-6):
            valid_spans = False
            break
        if not (end > start + 1e-6):
            valid_spans = False
            break
        if start < -0.1 or end > total_audio_s + 0.1:
            valid_spans = False
            break
        prev_end = end
    total_aligned_duration = sum(end - start for _, start, end in items)
    duration_reasonable = total_aligned_duration <= total_audio_s * 1.5

    cjk_indices = [i for i, ch in enumerate(text) if is_cjk(ch)]
    cjk_count_match = len(cjk_indices) == len(items)

    pinyin_tokens = tokenize_text(text)

    token_frames = []
    aligner_idx = 0
    for tok in pinyin_tokens:
        is_cjk_token = tok[-1].isdigit() if tok else False
        if is_cjk_token and aligner_idx < len(items):
            _, start_s, end_s = items[aligner_idx]
            first_i = int(np.ceil((start_s - FIRST_FRAME_S) / FRAME_STEP_S))
            last_i = int(np.floor((end_s - FIRST_FRAME_S) / FRAME_STEP_S))
            first_i = max(0, first_i)
            last_i = max(first_i, last_i)
            frame_count = last_i - first_i + 1
            token_frames.append({
                "token": tok,
                "frames": list(range(first_i, last_i + 1)),
                "frame_count": frame_count,
                "start_s": round(start_s, 3),
                "end_s": round(end_s, 3),
                "aligner_text": items[aligner_idx][0],
                "mapped": True
            })
            aligner_idx += 1
        else:
            token_frames.append({
                "token": tok,
                "frames": [],
                "frame_count": 0,
                "start_s": None,
                "end_s": None,
                "aligner_text": None,
                "mapped": False,
                "note": "no_aligner_timestamp"
            })

    min_frame_ok = all(tf["frame_count"] >= 1 for tf in token_frames if tf["mapped"])

    audio_samples = int(duration_s * SAMPLE_RATE)
    expected_frames = 1 + max(0, (audio_samples - RECEPTIVE_FIELD)) // FRAME_STRIDE
    allocated_frames = sum(tf["frame_count"] for tf in token_frames)
    frame_consistency = allocated_frames <= expected_frames

    sent_result = {
        "kind": kind,
        "text_hash": hashlib.md5(text.encode()).hexdigest()[:8],
        "duration_s": round(duration_s, 3),
        "n_pinyin": len(pinyin_tokens),
        "n_cjk_chars": len(text_cjk),
        "n_aligner_items": len(items),
        "full_text_match": full_text_match,
        "cjk_count_match": cjk_count_match,
        "non_overlapping": valid_spans,
        "positive_durations": all(end > start for _, start, end in items),
        "duration_reasonable": duration_reasonable,
        "total_aligned_s": round(total_aligned_duration, 3),
        "min_frame_ok": min_frame_ok,
        "frame_consistency": frame_consistency,
        "allocated_frames": allocated_frames,
        "expected_frames": expected_frames,
        "token_frames": token_frames,
        "aligner_items": [
            {"text": it[0], "start_s": round(it[1], 3), "end_s": round(it[2], 3)}
            for it in items
        ]
    }
    results["sentences"].append(sent_result)
    print(f"[pilot] {kind} done: frames={allocated_frames}/{expected_frames}, match={full_text_match}", flush=True)

ok = len(results["errors"]) == 0
per_case = []
for s in results["sentences"]:
    mapped = [t for t in s["token_frames"] if t["mapped"]]
    counts = [t["frame_count"] for t in mapped]
    gaps = []
    for a, b in zip(mapped, mapped[1:]):
        if a["frames"] and b["frames"]:
            gaps.append(b["frames"][0] - a["frames"][-1] - 1)
    per_case.append({
        "kind": s["kind"],
        "full_text_match": s["full_text_match"],
        "non_overlapping": s["non_overlapping"],
        "positive_durations": s["positive_durations"],
        "duration_reasonable": s["duration_reasonable"],
        "min_frame_ok": s["min_frame_ok"],
        "frame_consistency": s["frame_consistency"],
        "n_pinyin": s["n_pinyin"],
        "n_cjk_chars": s["n_cjk_chars"],
        "n_aligner_items": s["n_aligner_items"],
        "allocated_frames": s["allocated_frames"],
        "expected_frames": s["expected_frames"],
        "concentration": round(max(counts) / max(1, sum(counts)), 4),
        "max_slot_frames": max(counts),
        "boundary_gaps_positive": sum(1 for g in gaps if g > 0),
        "boundary_gap_frames": sum(g for g in gaps if g > 0),
    })
results["summary"] = {
    "total_sentences": len(results["sentences"]),
    "successful": sum(1 for s in results["sentences"]
                      if s["full_text_match"] and s["non_overlapping"]
                      and s["positive_durations"] and s["min_frame_ok"]),
    "full_text_match_all": all(s["full_text_match"] for s in results["sentences"]),
    "non_overlapping_all": all(s["non_overlapping"] for s in results["sentences"]),
    "positive_durations_all": all(s["positive_durations"] for s in results["sentences"]),
    "min_frame_ok_all": all(s["min_frame_ok"] for s in results["sentences"]),
    "errors": len(results["errors"]),
    "per_case": per_case,
}

pilot_path = Path({{PILOT_DIR}})
pilot_path.mkdir(parents=True, exist_ok=True, mode=0o700)
with open(pilot_path / "labels.json", "w", encoding="utf-8") as f:
    json.dump(results["sentences"], f, ensure_ascii=False, indent=2)
with open(pilot_path / "summary.json", "w", encoding="utf-8") as f:
    json.dump(results["summary"], f, ensure_ascii=False, indent=2)

public = {
    "status": "completed" if ok else "failed",
    "aligner_model_sha256": hashlib.sha256(open("/model/model.safetensors", "rb").read()).hexdigest(),
    "exit_code": 0 if ok else 1,
    "frame_grid": {"first_frame_s": FIRST_FRAME_S, "frame_step_s": FRAME_STEP_S},
    "summary": results["summary"],
}
with open(pilot_path / "public-summary.json", "w", encoding="utf-8") as f:
    json.dump(public, f, ensure_ascii=False, indent=2)
with open(pilot_path / "exit.json", "w", encoding="utf-8") as f:
    json.dump({"status": public["status"], "errors": results["errors"]},
              f, ensure_ascii=False, indent=2)
print("[PUBLIC_SUMMARY]", json.dumps(public, ensure_ascii=False))

sys.exit(0 if ok else 1)
'''


def build_worker_script(pilot_dir, train_indices, dev_indices):
    tmpl = worker_template()
    replacements = {
        "NUM_THREADS": str(MAX_THREADS),
        "VENV_SITE": repr("/srv/sp"),
        "PYPINYIN_PKG": repr("/srv"),
                        "ALIGNER_MODEL": repr("/model"),
        "HUBERT_FIRST_FRAME_S": repr(HUBERT_FIRST_FRAME_S),
        "HUBERT_FRAME_STEP_S": repr(HUBERT_FRAME_STEP_S),
        "RECEPTIVE_FIELD_INT": str(RECEPTIVE_FIELD),
        "FRAME_STRIDE_INT": str(FRAME_STRIDE),
        "SAMPLE_RATE_INT": str(SAMPLE_RATE),
        "TRAIN_MANIFEST": repr("/srv/exp/字音扩量-task21-ncZLmW/training-private.jsonl"),
        "DEV_MANIFEST": repr("/srv/exp/整句续练对照-001/cases.jsonl"),
        "EVAL_PRIVATE": repr("/srv/exp/字音扩量-task21-ncZLmW/eval-private.json"),
        "ALLOCATION_JSON": repr("/srv/exp/字音扩量-task21-ncZLmW/allocation.json"),
        "N_DEV_COUNT": str(N_DEV),
        "TRAIN_INDICES": json.dumps(train_indices),
        "DEV_INDICES": json.dumps(dev_indices),
        "PILOT_DIR": repr("/srv/work"),
    }
    for key, val in replacements.items():
        tmpl = tmpl.replace(f"{{{{{key}}}}}", val)
    return tmpl


def main():
    parser = argparse.ArgumentParser(description="Alignment pilot: Qwen3-ForcedAligner CPU run")
    parser.add_argument("--pilot-name", default="alignment-pilot-task21", help="Remote pilot subdir name")
    parser.add_argument("--train-idx", type=int, nargs="+", default=[0, 1], help="Training row indices")
    parser.add_argument("--dev-idx", type=int, nargs="+", default=[0, 1], help="Dev row indices")
    parser.add_argument("--public-out", default="alignment_pilot_summary.json", help="Local public summary JSON output")
    args = parser.parse_args()

    if len(args.train_idx) < 2 or len(args.dev_idx) < 2:
        print("Need at least 2 train and 2 dev indices", file=sys.stderr)
        sys.exit(1)

    print(f"[main] Creating remote pilot dir: {args.pilot_name}")
    pilot_dir = remote_pilot_dir(args.pilot_name)

    print("[main] Building worker script...")
    worker_src = build_worker_script(pilot_dir, args.train_idx, args.dev_idx)

    remote_worker = os.path.join(pilot_dir, "worker.py")
    print(f"[main] Writing worker to {remote_worker}")
    ssh_write(remote_worker, worker_src)

    print("[main] Running worker in docker on remote (CPU only)...")
    docker_cmd = (
        f"docker run --rm --pull=never --network none "
        f"-e CUDA_VISIBLE_DEVICES= -e PYTHONPATH=/srv/sp "
        f"-e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 "
        f"-v {VENV_SITE}:/srv/sp:ro "
        f"-v {ALIGNER_MODEL}:/model:ro "
        f"-v {PYPINYIN_PKG}:/srv/pypinyin:ro "
                        f"-v /data/wsl/语音信息合成/实验:/srv/exp:ro -v /data/wsl:/srv/wsl:ro "
        f"-v {pilot_dir}:/srv/work:rw "
        f"--workdir /srv/work "
        f"{DOCKER_IMAGE} "
        f"/usr/bin/python3 -u /srv/work/worker.py"
    )
    result = ssh_run(docker_cmd, capture=True, check=False, timeout=1200)
    print(f"[main] Docker exit code: {result.returncode}")
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(f"[main] stderr: {result.stderr[:2000]}", file=sys.stderr)

    remote_summary = os.path.join(pilot_dir, "public-summary.json")
    local_public = Path(args.public_out)
    try:
        subprocess.run(
            ["scp", "-o", "ConnectTimeout=10", "-o", "BatchMode=yes",
             f"{REMOTE_HOST}:{remote_summary}", str(local_public)],
            capture_output=True, text=True, check=True, timeout=60
        )
        print(f"[main] Copied public summary to {local_public}")
    except subprocess.CalledProcessError as e:
        print(f"[main] Failed to copy summary: {e}", file=sys.stderr)

    remote_exit = os.path.join(pilot_dir, "exit.json")
    local_exit = local_public.with_name("exit.json")
    try:
        subprocess.run(
            ["scp", "-o", "ConnectTimeout=10", "-o", "BatchMode=yes",
             f"{REMOTE_HOST}:{remote_exit}", str(local_exit)],
            capture_output=True, text=True, check=True, timeout=60
        )
        print(f"[main] Copied exit log to {local_exit}")
    except subprocess.CalledProcessError as e:
        print(f"[main] Failed to copy exit log: {e}", file=sys.stderr)

    print(f"[main] Pilot source: {Path(__file__).resolve()}")
    print(f"[main] Remote pilot dir: {pilot_dir}")
    print("[main] Done.")


if __name__ == "__main__":
    main()