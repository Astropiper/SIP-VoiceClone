#!/usr/bin/env python3
"""生成单文件试听包：九段真人原音 + 第③步真实特征还原，音频内嵌为 data URI。

输入：tracks.json（服务器同目录复制）、audio/*-original.wav、audio/*-reference.wav
输出：听评-第3步还原-九段.html（双击即用，无需服务器、无需联网）
"""

from __future__ import annotations

import base64
import json
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
BARS = 64

LABELS = {
    "clarity": ["清楚", "个别字含糊", "听不清"],
    "timbre": ["像本人", "一般", "不像"],
    "artifact": ["没有", "轻微", "明显"],
}


def peaks(path: Path) -> list[int]:
    with wave.open(str(path), "rb") as handle:
        if handle.getnchannels() != 1 or handle.getsampwidth() != 2:
            raise SystemExit(f"unexpected wav layout: {path}")
        rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
    import array

    samples = array.array("h")
    samples.frombytes(frames)
    total = len(samples)
    step = max(1, total // BARS)
    out: list[int] = []
    for index in range(BARS):
        chunk = samples[index * step : (index + 1) * step]
        if not chunk:
            out.append(2)
            continue
        peak = max(abs(value) for value in chunk) / 32768.0
        out.append(max(2, min(100, int(round((peak ** 0.6) * 100)))))
    return out


def data_uri(path: Path) -> str:
    return "data:audio/wav;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> int:
    tracks = json.loads((HERE / "tracks.json").read_text(encoding="utf-8"))
    segments = []
    mapping = {}
    for number, case in enumerate(tracks["cases"], start=1):
        stem = case["id"]
        ref = HERE / "audio" / f"{stem}-reference.wav"
        orig = HERE / "audio" / f"{stem}-original.wav"
        for path in (ref, orig):
            if not path.is_file():
                raise SystemExit(f"missing audio: {path}")
        with wave.open(str(ref), "rb") as handle:
            seconds = handle.getnframes() / handle.getframerate()
        segments.append(
            {
                "n": number,
                "id": stem.split("-")[0],
                "text": case["text"],
                "dur": round(seconds, 2),
                "bars": peaks(ref),
                "ref": data_uri(ref),
                "orig": data_uri(orig),
            }
        )
        mapping[f"{number:02d}"] = stem

    template = (HERE / "template.html").read_text(encoding="utf-8")
    total = sum(item["dur"] for item in segments)
    html = (
        template.replace("@@DATA@@", json.dumps(segments, ensure_ascii=False))
        .replace("@@TOTAL@@", f"{total:.1f}")
        .replace("@@COUNT@@", str(len(segments)))
        .replace("@@LABELS@@", json.dumps(LABELS, ensure_ascii=False))
    )
    out = HERE / "听评-第3步还原-九段.html"
    out.write_text(html, encoding="utf-8")
    (HERE / "mapping.json").write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {out} ({out.stat().st_size / 1024 / 1024:.2f} MiB), {len(segments)} segments")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
