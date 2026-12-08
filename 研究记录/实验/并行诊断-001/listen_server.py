#!/usr/bin/env python3
"""Local-only blind listening page for the two short-time-detail interventions.

Serves only the known WAV files, never blind-key.json / result.json / protocol.
Binds 127.0.0.1 by default; use an SSH tunnel to view it from the local machine.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import html
import json
import os
import random
import re
import sys
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path("/data/wsl/语音信息合成")
GROUPS = [
    {
        "id": "amplitude",
        "title": "组 1 · 幅度干预",
        "dir": ROOT / "实验/短时起伏对照-qkYXiV",
        "segments": [
            {"id": "0002", "duration_hint": "约 11.18 秒", "letters": ["A", "B"]},
            {"id": "0009", "duration_hint": "约 1.79 秒", "letters": ["A", "B"]},
        ],
    },
    {
        "id": "timing",
        "title": "组 2 · 时序干预",
        "dir": ROOT / "实验/短时起伏时序对照-rrb6ro",
        "segments": [
            {"id": "0002", "duration_hint": "约 11.18 秒", "letters": ["A", "B", "C"]},
            {"id": "0009", "duration_hint": "约 1.79 秒", "letters": ["A", "B", "C"]},
        ],
    },
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def wav_info(path: Path) -> tuple[float, int]:
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes() / handle.getframerate(), handle.getframerate()


def build_catalog() -> dict[tuple[str, str, str], dict[str, Any]]:
    catalog: dict[tuple[str, str, str], dict[str, Any]] = {}
    for group in GROUPS:
        for segment in group["segments"]:
            for letter in segment["letters"]:
                path = group["dir"] / f"{segment['id']}-{letter}.wav"
                if not path.is_file():
                    raise SystemExit(f"missing audio: {path}")
                seconds, rate = wav_info(path)
                catalog[(group["id"], segment["id"], letter)] = {
                    "path": path,
                    "seconds": round(seconds, 4),
                    "samplerate": rate,
                    "sha256": sha256_file(path),
                    "url": f"/audio/{group['id']}/{segment['id']}-{letter}.wav",
                }
    return catalog


CATALOG = build_catalog()
OUT_DEFAULT = ROOT / "实验/盲听页面-001/listening.jsonl"


def render_page() -> str:
    rng = random.SystemRandom()
    sections = []
    for group in GROUPS:
        cards = []
        for segment in group["segments"]:
            order = list(segment["letters"])
            rng.shuffle(order)
            clips = []
            for letter in order:
                info = CATALOG[(group["id"], segment["id"], letter)]
                clips.append(f"""
                <div class="clip">
                  <div class="clip-head"><span class="letter">{html.escape(letter)}</span>
                    <span class="meta">{info['seconds']:.2f} 秒 · {info['samplerate']} Hz</span></div>
                  <audio controls preload="metadata" src="{info['url']}" data-letter="{html.escape(letter)}"></audio>
                </div>""")
            letters = " / ".join(segment["letters"])
            cards.append(f"""
            <article class="segment" data-group="{group['id']}" data-segment="{segment['id']}"
                     data-order="{','.join(order)}">
              <header><h3>片段 {html.escape(segment['id'])}</h3>
                <span class="hint">{html.escape(segment['duration_hint'])} · 标签 {letters}</span></header>
              <div class="clips">{''.join(clips)}</div>
              <div class="vote">
                <label>更像主播 / 更自然： 
                  <select name="pref-{group['id']}-{segment['id']}">
                    <option value="">请选择</option>
                    {''.join(f'<option value="{l}">{l}</option>' for l in segment['letters'])}
                    <option value="tie">差不多 / 无法判断</option>
                  </select>
                </label>
                <label>把握： 
                  <select name="conf-{group['id']}-{segment['id']}">
                    <option value="3">3</option><option value="1">1</option><option value="2">2</option>
                    <option value="4">4</option><option value="5">5</option>
                  </select>
                </label>
              </div>
              <textarea name="note-{group['id']}-{segment['id']}" rows="2"
                        placeholder="可选：闷、电音、起伏、尾音、停顿、齿音等具体位置"></textarea>
            </article>""")
        sections.append(f"""
        <section>
          <h2>{html.escape(group['title'])}</h2>
          <p class="group-note">同一片段内比较；页面每次加载会打乱播放位置，字母是固定标签，不是排名。</p>
          {''.join(cards)}
        </section>""")

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>直连 HuBERT · 短时细节盲听</title>
<style>
  :root {{ color-scheme: light dark; --bg:#111418; --card:#1b2026; --line:#333b45; --text:#e8edf2; --muted:#9aa7b4; --accent:#7cc4ff; }}
  @media (prefers-color-scheme: light) {{ :root {{ --bg:#f4f6f8; --card:#fff; --line:#d8dee5; --text:#1e242b; --muted:#5d6a77; --accent:#0b6bcb; }} }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--text); font: 15px/1.55 system-ui, -apple-system, "Segoe UI", "Noto Sans SC", sans-serif; }}
  main {{ max-width: 980px; margin: 0 auto; padding: 24px 18px 80px; }}
  h1 {{ font-size: 24px; margin: 0 0 8px; }}
  h2 {{ font-size: 19px; margin: 28px 0 6px; border-top: 1px solid var(--line); padding-top: 18px; }}
  h3 {{ font-size: 16px; margin: 0; }}
  .intro {{ color: var(--muted); margin: 0 0 16px; }}
  .intro strong {{ color: var(--text); }}
  .group-note {{ color: var(--muted); font-size: 13px; margin: 0 0 10px; }}
  .segment {{ background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 14px; margin: 12px 0; }}
  .segment header {{ display:flex; justify-content:space-between; gap:12px; align-items:baseline; flex-wrap:wrap; }}
  .hint {{ color: var(--muted); font-size: 13px; }}
  .clips {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 10px; margin: 10px 0; }}
  .clip {{ border: 1px solid var(--line); border-radius: 9px; padding: 9px; }}
  .clip-head {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; }}
  .letter {{ display:inline-grid; place-items:center; width:26px; height:26px; border-radius:50%; background:var(--accent); color:#fff; font-weight:700; }}
  audio {{ width: 100%; }}
  .meta {{ color: var(--muted); font-size: 12px; }}
  .vote {{ display:flex; gap:14px; flex-wrap:wrap; margin: 8px 0; }}
  label {{ color: var(--muted); font-size: 13px; }}
  select, textarea {{ background: var(--bg); color: var(--text); border: 1px solid var(--line); border-radius: 6px; padding: 5px 7px; font: inherit; }}
  textarea {{ width: 100%; resize: vertical; margin-top: 4px; }}
  .actions {{ position: sticky; bottom: 0; background: linear-gradient(transparent, var(--bg) 28%); padding: 18px 0 8px; display:flex; gap:12px; align-items:center; flex-wrap:wrap; }}
  button {{ background: var(--accent); color:#fff; border:0; border-radius: 8px; padding: 10px 18px; font: inherit; font-weight: 600; cursor:pointer; }}
  button.secondary {{ background: transparent; color: var(--text); border:1px solid var(--line); }}
  #status {{ color: var(--muted); font-size: 13px; }}
  .warn {{ color:#ffb86b; }}
  .done {{ color:#7ddc9a; }}
</style>
</head>
<body>
<main>
  <h1>直连 HuBERT · 短时细节盲听</h1>
  <p class="intro">
    两组独立干预，每组两个片段。请用<strong>耳机</strong>、固定同一音量，先听同一片段的所有字母，再选更像主播 / 更自然的一条。
    文件已做等响度处理；<strong>不要只凭响度判断</strong>。顺序不代表优劣，字母也不代表条件。
  </p>
  <p class="intro warn">建议：先完整听组 1，再听组 2；每条可循环。提交后盲听密钥仍未揭晓；可以多次提交，服务器逐次追加记录。</p>
  {''.join(sections)}
  <div class="actions">
    <button id="submit">提交听评</button>
    <button id="reset" class="secondary" type="button">清空本页选择</button>
    <span id="status"></span>
  </div>
  <p class="intro" style="margin-top:18px;">页面只读取这 10 个 WAV；不提供目录列表，也不包含 <code>blind-key.json</code>、<code>result.json</code> 或条件名称。</p>
</main>
<script>
const segments = [...document.querySelectorAll('.segment')];
const statusEl = document.getElementById('status');

// Solo playback: starting one clip pauses the others.
for (const audio of document.querySelectorAll('audio')) {{
  audio.addEventListener('play', () => {{
    for (const other of document.querySelectorAll('audio')) {{
      if (other !== audio && !other.paused) other.pause();
    }}
  }});
}}

document.getElementById('reset').addEventListener('click', () => {{
  for (const seg of segments) {{
    const g = seg.dataset.group, s = seg.dataset.segment;
    seg.querySelector(`select[name="pref-${{g}}-${{s}}"]`).value = '';
    seg.querySelector(`select[name="conf-${{g}}-${{s}}"]`).value = '3';
    seg.querySelector(`textarea[name="note-${{g}}-${{s}}"]`).value = '';
  }}
  statusEl.textContent = '已清空本页选择（未提交）。';
  statusEl.className = '';
}});

document.getElementById('submit').addEventListener('click', async () => {{
  const responses = segments.map(seg => {{
    const g = seg.dataset.group, s = seg.dataset.segment;
    return {{
      group: g,
      segment: s,
      display_order: seg.dataset.order.split(','),
      preference: seg.querySelector(`select[name="pref-${{g}}-${{s}}"]`).value,
      confidence: Number(seg.querySelector(`select[name="conf-${{g}}-${{s}}"]`).value),
      notes: seg.querySelector(`textarea[name="note-${{g}}-${{s}}"]`).value.trim()
    }};
  }});
  const answered = responses.filter(r => r.preference !== '').length;
  if (answered === 0) {{
    statusEl.textContent = '还没有选择任何片段。';
    statusEl.className = 'warn';
    return;
  }}
  statusEl.textContent = '正在保存…';
  statusEl.className = '';
  try {{
    const res = await fetch('/submit', {{
      method: 'POST',
      headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify({{
        session: (crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + '-' + Math.random()),
        submitted_at: new Date().toISOString(),
        responses
      }})
    }});
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const data = await res.json();
    statusEl.textContent = `已保存 ${{answered}}/4 条；记录编号 ${{data.id}}。可以关闭页面。`;
    statusEl.className = 'done';
  }} catch (err) {{
    statusEl.textContent = '保存失败：' + err.message + '。可以把选择直接告诉助手。';
    statusEl.className = 'warn';
  }}
}});
</script>
</body>
</html>"""


class Handler(BaseHTTPRequestHandler):
    server_version = "BlindListen/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _send(self, code: int, body: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        if extra:
            for key, value in extra.items():
                self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _serve_audio(self, path: Path) -> None:
        size = path.stat().st_size
        start, end = 0, size - 1
        range_header = self.headers.get("Range")
        partial = False
        if range_header:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
            if match:
                left, right = match.groups()
                if left:
                    start = int(left)
                if right:
                    end = min(int(right), size - 1)
                if not left and right:
                    start = max(0, size - int(right))
                if start <= end:
                    partial = True
        length = end - start + 1
        self.send_response(206 if partial else 200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        self.send_header("Content-Disposition", "inline")
        self.send_header("Cache-Control", "private, max-age=3600")
        if partial:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return
        with path.open("rb") as stream:
            stream.seek(start)
            remaining = length
            while remaining > 0:
                chunk = stream.read(min(256 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            body = render_page().encode("utf-8")
            self._send(200, body, "text/html; charset=utf-8", {"Cache-Control": "no-store"})
            return
        if self.path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
            return
        match = re.fullmatch(r"/audio/([a-z]+)/([0-9]{4})-([A-C])\.wav", self.path)
        if match:
            key = (match.group(1), match.group(2), match.group(3))
            info = CATALOG.get(key)
            if info is None:
                self._send(404, b"not found", "text/plain; charset=utf-8")
                return
            self._serve_audio(info["path"])
            return
        self._send(404, b"not found", "text/plain; charset=utf-8")

    def do_POST(self) -> None:
        if self.path != "/submit":
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 1_000_000:
                raise ValueError("invalid body size")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            responses = payload.get("responses")
            if not isinstance(responses, list) or not responses:
                raise ValueError("responses must be a non-empty list")
            allowed = {(g["id"], s["id"], l) for g in GROUPS for s in g["segments"] for l in s["letters"]}
            for item in responses:
                if not isinstance(item, dict):
                    raise ValueError("response must be an object")
                key = (str(item.get("group")), str(item.get("segment")), str(item.get("preference")))
                if key[0] == "" or key[1] == "":
                    continue
                if item.get("preference") not in ("", "tie") and key not in allowed:
                    raise ValueError(f"unknown choice: {key}")
            record = {
                "id": dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"),
                "received_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "remote": self.client_address[0],
                "payload": payload,
                "audio_sha256": {f"{g['id']}/{s['id']}-{l}": CATALOG[(g['id'], s['id'], l)]["sha256"]
                                 for g in GROUPS for s in g["segments"] for l in s["letters"]},
            }
            OUT.parent.mkdir(parents=True, exist_ok=True)
            with OUT.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            body = json.dumps({"ok": True, "id": record["id"]}).encode("utf-8")
            self._send(200, body, "application/json; charset=utf-8", {"Cache-Control": "no-store"})
        except Exception as exc:  # noqa: BLE001 - return a useful client error
            body = json.dumps({"ok": False, "error": str(exc)}).encode("utf-8")
            self._send(400, body, "application/json; charset=utf-8", {"Cache-Control": "no-store"})


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()
    global OUT
    OUT = args.out
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        backup = OUT.with_suffix(OUT.suffix + f".bak-{dt.datetime.now().strftime('%Y%m%dT%H%M%S')}")
        OUT.rename(backup)
        print(f"existing listening log moved to {backup}", file=sys.stderr)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"serving on http://{args.host}:{args.port}/ -> {OUT}", file=sys.stderr)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
