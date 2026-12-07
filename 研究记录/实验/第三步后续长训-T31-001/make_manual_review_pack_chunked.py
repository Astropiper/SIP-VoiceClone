#!/usr/bin/env python3
"""Generate chunked stage-3 manual review pages.

Same audio as make_manual_review_pack.py, but split into small pages:
- train8+valid12 page
- test 569 clips in 50-clip pages
- local index.html with links
"""
from __future__ import annotations
import argparse
import html
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('pack', HERE / 'make_manual_review_pack.py')
pack = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pack)

NEW = Path('/data/wsl/语音信息合成/实验/第三步后续长训-T31-001')


def render_page(title, items, filename, index_link='index.html'):
    cards = []
    for item in items:
        buttons = ''.join(
            f'<button class="t" data-u="{uri}"{" disabled" if not uri else ""}>{html.escape(role)}</button>'
            for role, uri in item['tracks'].items()
        )
        cards.append(f'''<li><strong>{html.escape(item['label'])}</strong> · {item['duration_s']:.2f}s · {html.escape(item['source'])}
<div class="txt">{html.escape(item['text'] or '（无文字）')}</div><div class="tracks">{buttons}</div></li>''')
    return f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;margin:0;background:#f4f1ea;color:#1d1d1f;padding:20px}}
h1{{font-size:22px}} .note{{color:#666;font-size:13px;line-height:1.6}} a{{color:#1457a0}} .list{{list-style:none;padding:0}}
.list li{{background:#fff;border:1px solid #ddd6c8;border-radius:8px;padding:10px;margin:8px 0;font-size:13px}} .txt{{color:#444;background:#faf8f3;border-radius:6px;padding:6px;margin:6px 0;line-height:1.5}}
.tracks{{display:flex;flex-wrap:wrap;gap:6px}} button{{border:1px solid #c9bfae;background:#fff;border-radius:6px;padding:5px 9px;font-size:12px;cursor:pointer}} button.active{{background:#1d1d1f;color:#fff}} button:disabled{{opacity:.35;cursor:not-allowed}}
.player{{position:sticky;bottom:0;background:rgba(244,241,234,.97);border-top:1px solid #ddd6c8;padding:12px 0}} audio{{width:100%}}
</style></head><body><h1>{html.escape(title)}</h1>
<p class="note"><a href="{index_link}">← 返回索引</a> · 共 {len(items)} 条 · RMS −20 dBFS，峰值 ≤−1 dBFS。只比音色/噪声，不比响度。</p>
<ul class="list">{''.join(cards)}</ul>
<div class="player"><span id="now">未选择</span><audio id="a" controls preload="none"></audio></div>
<script>
document.querySelectorAll('button.t').forEach(b=>b.addEventListener('click',()=>{{if(!b.dataset.u)return;const a=document.getElementById('a');a.src=b.dataset.u;a.load();a.play().catch(()=>{{}});document.getElementById('now').textContent=b.textContent+' · '+b.closest('li').querySelector('strong').textContent;document.querySelectorAll('button.t').forEach(x=>x.classList.remove('active'));b.classList.add('active');}}));
</script></body></html>'''


def make_items(group, manifest, test_dirs=None, start_index=1):
    items = []
    for offset, row in enumerate(pack.rows(manifest), start_index):
        ident = pack.key(row)
        if test_dirs:
            tracks = {
                '原音': pack.uri(test_dirs['a'] / f'{ident}-original.wav'),
                '真实 Mel 重发声': pack.uri(test_dirs['reference'] / f'{ident}-reference.wav'),
                'A185k': pack.uri(test_dirs['a'] / f'{ident}-prediction.wav'),
                'B190k': pack.uri(test_dirs['b'] / f'{ident}-prediction.wav'),
            }
        else:
            tracks = {'源音频': pack.uri(row['audio']) if Path(row['audio']).is_file() else ''}
        items.append({'label': f'{group} #{offset}', 'duration_s': row['duration_s'],
                      'source': row.get('source', ''), 'text': row.get('text') or '',
                      'tracks': tracks})
    return items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-manifest', type=Path, required=True)
    parser.add_argument('--valid-manifest', type=Path, required=True)
    parser.add_argument('--test-manifest', type=Path, default=NEW / 'split/test.jsonl')
    parser.add_argument('--test-pred-a', type=Path, default=NEW / 'score/200k-natural-test')
    parser.add_argument('--test-pred-b', type=Path, default=NEW / 'score/200k-natural-seed30-test')
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--chunk', type=int, default=50)
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    small = make_items('训练抽样', args.train_manifest)
    small += make_items('验证抽样', args.valid_manifest)
    (out / 'manual-train-valid.html').write_text(
        render_page('训练8 + 验证12', small, 'manual-train-valid.html'), encoding='utf-8')

    test_rows = pack.rows(args.test_manifest)
    dirs = {'a': args.test_pred_a, 'b': args.test_pred_b, 'reference': args.test_pred_a}
    pages = []
    manifest = {'pages': [{'file': 'manual-train-valid.html', 'group': '训练8+验证12', 'clips': len(small)}],
                'test_clips': len(test_rows), 'chunk': args.chunk}
    for start in range(0, len(test_rows), args.chunk):
        end = min(start + args.chunk, len(test_rows))
        items = make_items('测试', args.test_manifest, test_dirs=dirs, start_index=start + 1)[:end-start]
        name = f'manual-test-{start+1:03d}-{end:03d}.html'
        (out / name).write_text(render_page(f'测试 {start+1}–{end}', items, name), encoding='utf-8')
        pages.append({'file': name, 'group': f'测试 {start+1}–{end}', 'clips': len(items)})
        print(name, len(items), (out / name).stat().st_size, flush=True)
    manifest['pages'].extend(pages)
    (out / '人工检查包-分卷清单.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    links = ''.join(f'<li><a href="{p["file"]}">{p["group"]}</a> · {p["clips"]} 条</li>' for p in manifest['pages'])
    (out / 'index.html').write_text(f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>训练3人工检查包索引</title>
<style>body{{font-family:sans-serif;background:#f4f1ea;color:#1d1d1f;padding:24px}}li{{margin:8px 0}}a{{color:#1457a0}}</style></head>
<body><h1>训练 3 人工检查包</h1><p>训练抽样 8 条、验证抽样 12 条（固定种子 3107）、测试全集 569 条。测试每句含原音、真实 Mel 重发声、A185k、B190k。建议按页打开，不要一次开全部。</p>
<ul>{links}</ul></body></html>''', encoding='utf-8')
    print(json.dumps({'pages': len(manifest['pages']), 'test_clips': len(test_rows)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
