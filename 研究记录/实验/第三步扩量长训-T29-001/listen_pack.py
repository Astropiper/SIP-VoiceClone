#!/usr/bin/env python3
"""Single-file listening page generator for diagnostic arm outputs.

Generates a self-contained HTML page with one ``<audio>`` player and track
selectors for the 32 diagnostic cases (or a configurable subset).

Usage:
    python listen_pack.py --experiment-root PATH --output PATH [--limit N]

The three arm directories are expected under the experiment root:
  <root>/baseline-diagnostic/  +  {key}-original.wav + {key}-reference.wav + {key}-prediction.wav
  <root>/final-diagnostic/    +  same
  <root>/fusion-diagnostic/   +  same

Audio is embedded as base64 WAV (no MP3/Opus dependency); each track is
normalized to -20 dBFS RMS with a -1 dBFS peak ceiling so only timbre is
compared, not loudness.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf



# ---------------------------------------------------------------------------
# RMS normalization + base64 encoding
# ---------------------------------------------------------------------------


def normalize_rms_b64(wav_path: Path) -> str:
    """Read wav, normalize RMS to -20 dBFS (peak <= -1 dBFS), write as 24k PCM16,
    return data:audio/wav;base64 URI."""
    data, rate = sf.read(str(wav_path), dtype="float32")
    if data.ndim == 2:
        data = data.mean(axis=1)
    rms = float(np.sqrt(np.mean(data ** 2)))
    peak = float(np.max(np.abs(data)))
    if rms >= 1e-8 and peak >= 1e-8:
        gain_rms = 10.0 ** (-20.0 / 20.0) / rms
        gain_peak = 10.0 ** (-1.0 / 20.0) / peak
        gain = min(gain_rms, gain_peak)
        data = data * gain
    import io as _io

    buf = _io.BytesIO()
    sf.write(buf, data, 24_000, subtype="PCM_16", format="WAV")
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("ascii")
    return f"data:audio/wav;base64,{b64}"


# ---------------------------------------------------------------------------
# HTML template (minimal single-player layout; reuses existing page patterns)
# ---------------------------------------------------------------------------

HTML_HEAD = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>第三步扩量长训 · 单文件试听</title>
<style>
:root { --bg:#f6f7f9; --card:#fff; --ink:#1d2330; --muted:#687083; --line:#dfe3ea; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.6 -apple-system,BlinkMacSystemFont,"Noto Sans SC",sans-serif; padding:20px; }
h1 { font-size:24px; margin:0 0 12px; }
.note { color:var(--muted); margin:0 0 20px; }
.controls { display:flex; flex-wrap:wrap; gap:8px; margin:0 0 16px; }
button { border:1px solid var(--line); background:#fff; color:var(--ink); border-radius:6px; padding:6px 12px; font-size:14px; cursor:pointer; }
button:hover { background:#f3f4f6; }
button.active { background:#1f6feb; border-color:#1f6feb; color:#fff; }
.player { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:16px; margin:0 0 20px; }
audio { width:100%; max-width:600px; }
.list { margin:0; padding:0; list-style:none; }
.list li { margin:8px 0; padding:8px 10px; background:var(--card); border:1px solid var(--line); border-radius:6px; }
.tracks { display:flex; flex-wrap:wrap; gap:6px; margin-top:6px; }
.legend { font-size:12px; color:var(--muted); margin:12px 0 0; }
</style>
</head>
<body>
<h1>第三步扩量长训 · 单文件试听</h1>
<p class="note">嵌入式试听，仅供个人私密使用；音频按目标响度调整，但峰值限制可能使个别轨更轻。保持播放音量不变，不用更响判断更好。
总计 __TOTAL__ 段，本页面内嵌选取的 __SHOWN__ 段；全部 __TOTAL__ 段在远端实验目录。
点击任一轨道按钮切换播放。</p>
"""

HTML_FOOTER = """<p class="legend">轨道说明：original=原音；reference=真实声音信息重发声；baseline=旧模型；final=甲，仅第12层输入长训；fusion=乙，第6+12层输入长训。每次点击从句首重播。
本页面为本地私有试听交付，含用户录音与模型输出，请勿上传外部服务。</p>
</body>
</html>
"""


def render_html(
    cases_data: list[dict],
    total_cases: int,
    shown_cases: int,
) -> str:
    """Render the full HTML page with embedded audio data URIs."""
    items = []
    for cd in cases_data:
        cid = cd["case_id"]
        buttons = []
        for role in ["original", "reference", "baseline", "final", "fusion"]:
            uri = cd["tracks"].get(role, "")
            active = " active" if role == "original" and not items else ""
            buttons.append(
                f'<button class="track-btn{active}" data-track="{role}" '
                f'data-case="{cid}"{" disabled" if not uri else ""}>{role}</button>'
            )
        src = cd.get("source", "")
        src_short = src[:30] + ("..." if len(src) > 30 else "")
        dur = cd.get("duration_s", 0.0)
        items.append(
            f'<li><strong>{cid}</strong> '
            f'(源: {src_short}, 时长: {dur:.2f}s)'
            f'<div class="tracks">{" ".join(buttons)}</div></li>'
        )

    role_uris = {cd["case_id"]: cd["tracks"] for cd in cases_data}
    first_case = cases_data[0]["case_id"] if cases_data else ""
    first_uri = cases_data[0]["tracks"].get("original", "") if cases_data else ""

    parts = [
        HTML_HEAD.replace("__TOTAL__", str(total_cases)).replace(
            "__SHOWN__", str(shown_cases)
        ),
        '<ul class="list" id="case-list">\n',
        "\n".join(items),
        "\n</ul>\n",
        '<div class="player">\n',
        f'  <p>当前片段: <span id="clip-id">{first_case}</span></p>\n',
        '  <audio id="player" controls preload="metadata">\n',
        f'    <source id="audio-src" src="{first_uri}" type="audio/wav">\n',
        "    Your browser does not support the audio element.\n",
        "  </audio>\n",
        "</div>\n",
        "<script>\n",
        f"const CASE_ROLE_URIS = {json.dumps(role_uris, ensure_ascii=False)};\n",
        """
document.addEventListener('DOMContentLoaded', function() {
  const trackButtons = document.querySelectorAll('.track-btn');
  const srcEl = document.getElementById('audio-src');
  const clipId = document.getElementById('clip-id');
  trackButtons.forEach(function(btn) {
    btn.addEventListener('click', function() {
      const role = this.getAttribute('data-track');
      const caseId = this.getAttribute('data-case');
      const uris = CASE_ROLE_URIS[caseId];
      if (!uris || !uris[role]) return;
      srcEl.src = uris[role];
      document.getElementById('player').load();
      document.getElementById('player').play().catch(function() {});
      clipId.textContent = caseId;
      trackButtons.forEach(function(b) { b.classList.remove('active'); });
      this.classList.add('active');
    });
  });
});
""",
        "</script>\n",
        HTML_FOOTER,
    ]
    return "".join(parts)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate a single-file listening HTML page"
    )
    parser.add_argument(
        "--experiment-root", type=Path, required=True,
        help="Path to the experiment directory (third-step扩量长训-T29-001/)",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Output HTML file path"
    )
    parser.add_argument(
        "--limit", type=int, default=12,
        help="Maximum number of cases to embed (0=all, default 12)",
    )
    parser.add_argument(
        "--balanced", action="store_true",
        help="Pick an equal number from each duration bin instead of the first N",
    )
    parser.add_argument(
        "--labels", nargs=3,
        default=["baseline-diagnostic", "final-diagnostic", "fusion-diagnostic"],
        help="Three label directories (default: baseline-diagnostic final-diagnostic fusion-diagnostic)",
    )
    args = parser.parse_args()

    experiment_root = args.experiment_root.resolve()
    limit = args.limit

    diag_path = experiment_root / "split" / "diagnostic.jsonl"
    if not diag_path.is_file():
        raise FileNotFoundError(f"Diagnostic manifest not found: {diag_path}")
    diag = [
        json.loads(line)
        for line in diag_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if args.balanced and limit <= 0:
        cases_to_do = diag
    elif args.balanced:
        bins = ((0, 3), (3, 5), (5, 8), (8, 99))
        per_bin = max(1, limit // len(bins))
        chosen = []
        for low, high in bins:
            group = [r for r in diag if low <= float(r.get("duration_s", 0)) < high]
            chosen.extend(group[:per_bin])
        cases_to_do = chosen[:limit]
    else:
        cases_to_do = diag if limit <= 0 else diag[:limit]

    cases_data = []
    for row in cases_to_do:
        audio_path = row["audio"]
        case_key = hashlib.sha256(
            str(Path(audio_path).resolve()).encode()
        ).hexdigest()
        source = row.get("source", "")
        duration_s = row.get("duration_s", 0.0)
        case_id = str(row.get("segment_id") or case_key[:12])

        tracks = {
            "original": None,
            "reference": None,
            "baseline": None,
            "final": None,
            "fusion": None,
        }
        first = True
        for label in args.labels:
            wdir = experiment_root / "score" / label
            if first:
                tracks["original"] = str(wdir / f"{case_key}-original.wav")
                tracks["reference"] = str(wdir / f"{case_key}-reference.wav")
                first = False
            if label == args.labels[0]:
                tracks["baseline"] = str(wdir / f"{case_key}-prediction.wav")
            elif label == args.labels[1]:
                tracks["final"] = str(wdir / f"{case_key}-prediction.wav")
            elif label == args.labels[2]:
                tracks["fusion"] = str(wdir / f"{case_key}-prediction.wav")

        track_uris = {}
        for role, wav_str in tracks.items():
            if wav_str is None or not Path(wav_str).is_file():
                track_uris[role] = ""
                continue
            track_uris[role] = normalize_rms_b64(Path(wav_str))

        cases_data.append(
            {
                "case_id": case_id,
                "source": source,
                "duration_s": duration_s,
                "tracks": track_uris,
            }
        )

    html = render_html(cases_data, len(diag), len(cases_to_do))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html, encoding="utf-8")
    print(
        f"Wrote listening page to {args.output} "
        f"({len(cases_data)}/{len(diag)} cases embedded)",
        flush=True,
    )


if __name__ == "__main__":
    main()