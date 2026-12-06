#!/usr/bin/env python3
"""Render old vs new stage-3 decoders on the same clips and build a compare page."""
from __future__ import annotations

import argparse
import html
import json
import random
from pathlib import Path

import soundfile
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = Path("/data/wsl/语音信息合成")
HUBERT = ROOT / "模型/chinese-hubert-base-fce03754"
SPLIT = HERE / "split"
OLD = ROOT / "实验/还原全量直连-001/model/best.pt"
BINS = ((0.0, 3.0, "1–3 s"), (3.0, 5.0, "3–5 s"),
        (5.0, 8.0, "5–8 s"), (8.0, 12.0, "8–12 s"))


def select(rows: list[dict], count: int, seed: int) -> list[dict]:
    if count >= len(rows):
        return list(rows)
    return random.Random(seed).sample(rows, count)


def aggregate(rows: list[dict], key: str) -> dict:
    frames = sum(row["mel_frames"] for row in rows)
    values = sorted(row[key] for row in rows)
    return {
        "clips": len(rows),
        "frame_weighted": round(sum(row[key] * row["mel_frames"] for row in rows) / frames, 6),
        "median": values[len(values) // 2],
        "p90": values[int(0.9 * (len(values) - 1))],
    }


def bins_of(rows: list[dict]) -> list[dict]:
    result = []
    for low, high, name in BINS:
        group = [row for row in rows if low <= row["duration_s"] < high]
        if not group:
            continue
        frames = sum(row["mel_frames"] for row in group)
        result.append({
            "name": name,
            "clips": len(group),
            "old": round(sum(row["old_l1"] * row["mel_frames"] for row in group) / frames, 6),
            "new": round(sum(row["new_l1"] * row["mel_frames"] for row in group) / frames, 6),
        })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new-checkpoint", type=Path,
                        default=HERE / "runs/full/model/best.pt")
    parser.add_argument("--old-checkpoint", type=Path, default=OLD)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=HERE / "render/full")
    args = parser.parse_args()

    from tts.data import load_clean_waveforms, read_manifest
    from tts.hubert import load_hubert
    from tts.mel import MelDecoder, MelDecoderConfig, load_vocos
    from tts.train import load_checkpoint

    device = torch.device(args.device)
    encoder = load_hubert(HUBERT, device)
    vocoder = load_vocos()

    def build(path: Path) -> MelDecoder:
        checkpoint = load_checkpoint(path, "train-mel")
        if checkpoint["encoder_sha256"] != encoder.content_id:
            raise ValueError(f"{path} was trained with a different encoder")
        decoder = MelDecoder(MelDecoderConfig(**checkpoint["model_config"])).to(device).eval()
        decoder.load_state_dict(checkpoint["model"])
        print(json.dumps({"decoder": str(path), "update": checkpoint["update"]}), flush=True)
        return decoder

    old = build(args.old_checkpoint)
    new = build(args.new_checkpoint)
    output = args.output

    selections = {
        "train": select(read_manifest(SPLIT / "full-train.jsonl"), 8, 20261206),
        "valid": select(read_manifest(SPLIT / "full-valid.jsonl"), 12, 20261206),
        "test": read_manifest(SPLIT / "full-test.jsonl"),
    }
    existing = {row["id"]: row for row in
                (json.loads(line) for line in
                 (output / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())}

    rows = []
    for split, clips in selections.items():
        directory = output / split
        for index, clip in enumerate(clips, 1):
            encoder_waveform, mel_waveform = load_clean_waveforms(clip.path)
            with torch.no_grad():
                features, lengths = encoder(
                    encoder_waveform.unsqueeze(0).to(device),
                    torch.tensor([encoder_waveform.numel()]),
                )
                reference = vocoder.feature_extractor(mel_waveform.unsqueeze(0)).transpose(1, 2)
                mel_lengths = torch.tensor([reference.size(1)], device=device)
                reference_device = reference.to(device)
                old_prediction = old(features, lengths, mel_lengths)
                new_prediction = new(features, lengths, mel_lengths)
                old_l1 = float(F.l1_loss(old_prediction, reference_device).item())
                new_l1 = float(F.l1_loss(new_prediction, reference_device).item())

            stem = f"{index:04d}-{clip.path.stem}"
            old_wave = vocoder.decode(old_prediction.transpose(1, 2).contiguous().cpu()).squeeze(0).clamp(-1, 1)
            soundfile.write(directory / f"{stem}-old.wav", old_wave.numpy(), 24_000)
            if not (directory / f"{stem}-prediction.wav").is_file():
                new_wave = vocoder.decode(new_prediction.transpose(1, 2).contiguous().cpu()).squeeze(0).clamp(-1, 1)
                soundfile.write(directory / f"{stem}-prediction.wav", new_wave.numpy(), 24_000)

            row = {
                "split": split, "id": stem, "source": clip.source,
                "duration_s": round(encoder_waveform.numel() / 16_000, 3),
                "mel_frames": int(reference.size(1)),
                "old_l1": round(old_l1, 6), "new_l1": round(new_l1, 6),
                "delta": round(new_l1 - old_l1, 6),
                "delta_pct": round((new_l1 - old_l1) / old_l1 * 100, 3),
                "text": clip.text,
            }
            if stem in existing:
                row["render_l1"] = existing[stem]["mel_l1"]
            rows.append(row)
            if index % 25 == 0:
                print(f"{split} {index}/{len(clips)}", flush=True)

    with (output / "compare-metrics.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {}
    for split in ("train", "valid", "test"):
        group = [row for row in rows if row["split"] == split]
        summary[split] = {
            "old": aggregate(group, "old_l1"),
            "new": aggregate(group, "new_l1"),
            "bins": bins_of(group),
        }
    drift = [abs(row["new_l1"] - row["render_l1"]) for row in rows if "render_l1" in row]
    summary["max_abs_new_l1_drift_vs_render"] = max(drift) if drift else None
    (output / "compare-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    page = build_page(summary, rows)
    (output / "compare.html").write_text(page, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def build_page(summary: dict, rows: list[dict]) -> str:
    def summary_rows() -> str:
        names = {"train": "训练 8 条", "valid": "验证 12 条", "test": "测试 569 条"}
        out = []
        for split in ("train", "valid", "test"):
            old = summary[split]["old"]
            new = summary[split]["new"]
            change = (new["frame_weighted"] - old["frame_weighted"]) / old["frame_weighted"] * 100
            out.append(
                "<tr>"
                f"<td>{names[split]}</td><td>{old['clips']}</td>"
                f"<td>{old['frame_weighted']:.6f}</td><td>{new['frame_weighted']:.6f}</td>"
                f"<td class='{'better' if change < 0 else 'worse'}'>{change:+.2f}%</td>"
                f"<td>{old['median']:.6f}</td><td>{new['median']:.6f}</td>"
                f"<td>{old['p90']:.6f}</td><td>{new['p90']:.6f}</td>"
                "</tr>"
            )
        return "".join(out)

    def bin_rows() -> str:
        out = []
        for split in ("train", "valid", "test"):
            for item in summary[split]["bins"]:
                change = (item["new"] - item["old"]) / item["old"] * 100
                out.append(
                    "<tr>"
                    f"<td>{'训练' if split == 'train' else '验证' if split == 'valid' else '测试'}</td>"
                    f"<td>{item['name']}</td><td>{item['clips']}</td>"
                    f"<td>{item['old']:.6f}</td><td>{item['new']:.6f}</td>"
                    f"<td class='{'better' if change < 0 else 'worse'}'>{change:+.2f}%</td>"
                    "</tr>"
                )
        return "".join(out)

    def clip_rows() -> str:
        out = []
        for number, row in enumerate(rows, 1):
            change = row["delta_pct"]
            out.append(
                f"<tr data-index='{number}' data-split='{row['split']}' data-duration='{row['duration_s']}' "
                f"data-old='{row['old_l1']}' data-new='{row['new_l1']}' data-delta='{row['delta']}'>"
                f"<td>{number}</td><td>{row['split']}</td>"
                f"<td class='text' title='{html.escape(row['source'])}'>{html.escape(row['text'] or '')}</td>"
                f"<td>{row['duration_s']:.2f}</td>"
                f"<td>{row['old_l1']:.4f}</td><td>{row['new_l1']:.4f}</td>"
                f"<td class='{'better' if change < 0 else 'worse'}'>{change:+.2f}%</td>"
                f"<td><audio controls preload='none' src='{row['split']}/{row['id']}-original.wav'></audio></td>"
                f"<td><audio controls preload='none' src='{row['split']}/{row['id']}-reference.wav'></audio></td>"
                f"<td><audio controls preload='none' src='{row['split']}/{row['id']}-old.wav'></audio></td>"
                f"<td><audio controls preload='none' src='{row['split']}/{row['id']}-prediction.wav'></audio></td>"
                "</tr>"
            )
        return "".join(out)

    drift = summary["max_abs_new_l1_drift_vs_render"]
    drift_note = "" if drift is None else f"新版重算 L1 与既有渲染记录的最大差 {drift:.6f}。"
    return f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<title>第三步 旧版 vs 新版：同句对比</title>
<style>
body{{font-family:system-ui,sans-serif;margin:1.5rem;color:#222}}
table{{border-collapse:collapse;width:100%;margin:.6rem 0 1.4rem}}
th,td{{border:1px solid #ccc;padding:.3rem .4rem;vertical-align:middle}}
th{{background:#f3f3f3;position:sticky;top:0;z-index:2}}
audio{{width:190px;height:32px}}
td.text{{max-width:340px;font-size:.86rem;line-height:1.25}}
.better{{color:#0a7d32;font-weight:600}} .worse{{color:#b3261e;font-weight:600}}
.controls{{display:flex;gap:.6rem;flex-wrap:wrap;align-items:center;margin:.8rem 0}}
.controls button{{padding:.25rem .7rem;border:1px solid #bbb;background:#fff;border-radius:4px;cursor:pointer}}
.controls button.active{{background:#222;color:#fff;border-color:#222}}
.note{{background:#f7f7f7;border-left:4px solid #999;padding:.6rem .8rem;font-size:.9rem;line-height:1.5}}
h1{{font-size:1.35rem}} h2{{font-size:1.1rem;margin-top:1.6rem}}
</style>
<h1>第三步：旧版 vs 新版，同一批句子</h1>
<p class="note">
旧版 = <code>实验/还原全量直连-001/model/best.pt</code>（第 24,000 步），训练清单是全部 20,304 段，<b>训练时见过本页全部测试段</b>，所以它的误差是样本内参考。<br>
新版 = 本轮 <code>runs/full/model/best.pt</code>（第 26,000 步），只用 90% 训练段（18,359 段），验证/测试完全留出。<br>
每条四轨：原音 16 kHz、真实频谱重发声 24 kHz、旧版重发声 24 kHz、新版重发声 24 kHz。Mel L1 为有效帧平均绝对误差，越低越好；Δ 为「新版 − 旧版」，负数（绿色）表示新版更接近真实频谱。<br>
另有续训 +2 epoch 候选（第 45,540 步，测试 0.472825）未过预登记门槛、未采纳，本页不含其音频。{drift_note}
</p>

<h2>汇总（帧加权 Mel L1）</h2>
<table><thead><tr><th>集合</th><th>段数</th><th>旧版</th><th>新版</th><th>变化</th>
<th>旧版中位</th><th>新版中位</th><th>旧版 p90</th><th>新版 p90</th></tr></thead>
<tbody>{summary_rows()}</tbody></table>

<h2>按时长分段</h2>
<table><thead><tr><th>集合</th><th>分段</th><th>段数</th><th>旧版</th><th>新版</th><th>变化</th></tr></thead>
<tbody>{bin_rows()}</tbody></table>

<h2>逐条对比</h2>
<div class="controls">
  <span>集合：</span>
  <button data-filter="all" class="active">全部</button>
  <button data-filter="train">训练</button>
  <button data-filter="valid">验证</button>
  <button data-filter="test">测试</button>
  <span>排序：</span>
  <select id="sort">
    <option value="default">默认</option>
    <option value="delta-asc">新版更好在前（Δ 升序）</option>
    <option value="delta-desc">旧版更好在前（Δ 降序）</option>
    <option value="old-asc">旧版误差升序</option>
    <option value="new-asc">新版误差升序</option>
    <option value="duration-asc">时长升序</option>
    <option value="duration-desc">时长降序</option>
  </select>
  <label><input type="checkbox" id="only-worse"> 只看新版更差（Δ &gt; 0）</label>
  <span id="count"></span>
</div>
<table id="clips"><thead><tr><th>#</th><th>集合</th><th>文本</th><th>时长/s</th>
<th>旧版 L1</th><th>新版 L1</th><th>Δ</th>
<th>原音</th><th>真实频谱</th><th>旧版重发声</th><th>新版重发声</th></tr></thead>
<tbody>{clip_rows()}</tbody></table>
<script>
const table=document.getElementById('clips');
const body=table.tBodies[0];
const rows=[...body.rows];
const count=document.getElementById('count');
let filter='all';
function apply(){{
  const onlyWorse=document.getElementById('only-worse').checked;
  const sort=document.getElementById('sort').value;
  let visible=rows.filter(r=>(filter==='all'||r.dataset.split===filter)&&(!onlyWorse||parseFloat(r.dataset.delta)>0));
  const key={{'delta-asc':'delta','delta-desc':'delta','old-asc':'old','new-asc':'new','duration-asc':'duration','duration-desc':'duration'}}[sort];
  if(key){{
    visible.sort((a,b)=>parseFloat(a.dataset[key])-parseFloat(b.dataset[key]));
    if(sort.endsWith('desc')) visible.reverse();
  }} else {{
    visible.sort((a,b)=>parseInt(a.dataset.index)-parseInt(b.dataset.index));
  }}
  rows.forEach(r=>r.style.display='none');
  visible.forEach(r=>{{r.style.display='';body.appendChild(r);}});
  count.textContent=`显示 ${{visible.length}} / ${{rows.length}} 条`;
}}
document.querySelectorAll('[data-filter]').forEach(button=>button.onclick=()=>{{
  filter=button.dataset.filter;
  document.querySelectorAll('[data-filter]').forEach(b=>b.classList.toggle('active',b===button));
  apply();
}});
document.getElementById('sort').onchange=apply;
document.getElementById('only-worse').onchange=apply;
apply();
</script>
</html>"""


if __name__ == "__main__":
    main()
