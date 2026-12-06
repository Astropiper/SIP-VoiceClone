#!/usr/bin/env python3
"""私有试听交付包生成器（只复制已实测音频，不做听评/合成/联网）。

输入由父代理显式传入：
  --baseline LEGACY_DIR NEW_DIR
  --compare NAME LEGACY_DIR NEW_DIR   （可重复；零次即只有一个保留档）
  --final NAME FINAL_DIR              （可重复；一次即只有一个保留档）
  --out NEW_DIR

产物两个独立入口：
  showcase/  直听展示：固定 ID 择存在的音频 + 参考文字 + 合成标注
  blind/     私有盲听：独立编排、仅 P 编号音频；答案与评分表分开存放

边界：
  * 不读取 development/final 题库文件，不读取最终评分目录里的任何 JSON；
    最终评分目录只按固定 ID 探测 audio/ 与 score-input/ 下的 WAV 文件名。
  * 不给 final 音频写参考文字，不生成终验题文字，不执行 ASR/打分/通过判定。
  * 不启动 HTTP 服务；页面用相对路径，只能在私有服务器本地打开。
  * 优先复制 score-input/ 下同评测响度的 WAV，缺失时回退 audio/ 原始合成 WAV。

示例：
  python private_listening_pack.py \
    --baseline /private/scores/base-legacy /private/scores/base-new \
    --compare v2 /private/scores/v2-legacy /private/scores/v2-new \
    --final base /private/scores/final-base \
    --final v2 /private/scores/final-v2 \
    --out /private/delivery/pack-001
"""
import argparse
import csv
import hashlib
import html
import json
import os
import random
import re
import shutil
from pathlib import Path

# 直听固定 ID：开发题 + 历史九段/两新稿/四组换词
SHOWCASE_SHORT_IDS = (
    [f'dev-short-{i:02d}' for i in range(1, 25)]
    + [f'{i:04d}' for i in range(1, 10)] + ['new-1', 'new-2']
)
SHOWCASE_SWAP_IDS = (
    [f'dev-swap-{i:02d}-{side}' for i in range(1, 13) for side in 'AB']
    + [f'swap-{i}-{side}' for i in range(1, 5) for side in 'AB']
)
SHOWCASE_LONG_IDS = [f'dev-long-{i:02d}' for i in range(1, 9)]

# 盲听固定 ID：只探测文件名，不读取题目文字
BLIND_SHORT_IDS = [f'final-short-{i:02d}' for i in range(1, 31)]
BLIND_SWAP_PAIRS = [f'final-swap-{i:02d}' for i in range(1, 13)]
BLIND_LONG_IDS = [f'final-long-{i:02d}' for i in range(1, 9)]


def require(cond, msg):
    if not cond:
        raise SystemExit('FAIL: ' + msg)


def sha256_file(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def slugify(name):
    value = re.sub(r'[^A-Za-z0-9_-]+', '_', str(name)).strip('_')
    return value or 'version'


def check_dir(path, what):
    path = Path(path).resolve()
    require(path.is_dir() and not path.is_symlink(), f'{what} is not a private directory: {path}')
    return path


def find_audio(score_dir, case_id, legacy):
    """Return (path, source_subdir); prefer loudness-matched score-input/."""
    names = [f'{case_id}.wav']
    if legacy:
        names.append(f'{case_id}-prediction.wav')
    for sub in ('score-input', 'audio'):
        for name in names:
            candidate = score_dir / sub / name
            if not candidate.is_symlink() and candidate.is_file():
                return candidate, sub
    return None, None


def audible(path):
    import numpy as np
    import soundfile as sf
    try:
        wave, rate = sf.read(path, dtype='float32')
    except (OSError, RuntimeError):
        return False
    return rate > 0 and wave.ndim == 1 and wave.size > 0 and bool(np.isfinite(wave).all()) and float(np.abs(wave).max()) > 1e-4

def read_rows(score_dir):
    """Reference text comes only from non-final score directories."""
    path = score_dir / 'scores-private.json'
    if not path.is_file() or path.is_symlink():
        return {}
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise SystemExit(f'FAIL: bad scores-private.json in {score_dir}: {exc}')
    rows = data.get('rows', []) if isinstance(data, dict) else data
    require(isinstance(rows, list), f'bad rows in {score_dir}')
    result = {}
    for row in rows:
        if isinstance(row, dict) and 'id' in row:
            result[str(row['id'])] = {
                'text': str(row.get('text', '')),
                'words': [str(x) for x in (row.get('words') or [])],
                'kind': str(row.get('kind', '')),
                'pair': str(row.get('pair', '')),
            }
    return result


def copy_audio(src, dst):
    shutil.copyfile(src, dst)
    os.chmod(dst, 0o600)
    return sha256_file(dst)


def write_text(path, text):
    path.write_text(text, encoding='utf-8')
    os.chmod(path, 0o600)


def esc(value):
    return html.escape(str(value), quote=True)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--baseline', nargs=2, metavar=('LEGACY_DIR', 'NEW_DIR'), required=True,
                    help='baseline score directories: legacy-scoring dir then new-question-scoring dir')
    ap.add_argument('--compare', nargs=3, action='append', metavar=('NAME', 'LEGACY_DIR', 'NEW_DIR'), default=[],
                    help='optional comparison version; repeatable, zero times means one retained tier')
    ap.add_argument('--final', nargs=2, action='append', metavar=('NAME', 'FINAL_DIR'), required=True,
                    help='final scoring directory; repeatable, one entry means one retained tier')
    ap.add_argument('--out', type=Path, required=True, help='new private output directory, must not exist')
    ap.add_argument('--blind-short', type=int, default=30, help='maximum final short cases')
    ap.add_argument('--blind-swap-pairs', type=int, default=12, help='maximum final swap pairs, including partial pairs')
    ap.add_argument('--blind-long', type=int, default=8, help='maximum final long cases')
    ap.add_argument('--blind-seed', default=None, help='optional deterministic blind shuffle seed')
    args = ap.parse_args()
    for key in ('blind_short', 'blind_swap_pairs', 'blind_long'):
        require(getattr(args, key) >= 0, f'--{key.replace("_", "-")} must be >= 0')
    return args


def make_versions(args):
    versions = {}
    baseline_legacy, baseline_new = (check_dir(p, 'baseline dir') for p in args.baseline)
    versions['baseline'] = {
        'label': 'baseline', 'slug': 'baseline', 'legacy': baseline_legacy, 'new': baseline_new,
        'final': None, 'legacy_rows': read_rows(baseline_legacy), 'new_rows': read_rows(baseline_new),
    }
    slugs = {'baseline'}
    for name, legacy_dir, new_dir in args.compare:
        label = str(name)
        require(label and label != 'baseline', 'compare name must be non-empty and not "baseline"')
        require(label not in versions, f'duplicate version name: {label}')
        slug = slugify(label)
        require(slug not in slugs, f'compare name collides after sanitizing: {label}')
        slugs.add(slug)
        legacy = check_dir(legacy_dir, f'{label} legacy dir')
        new = check_dir(new_dir, f'{label} new dir')
        versions[label] = {
            'label': label, 'slug': slug, 'legacy': legacy, 'new': new, 'final': None,
            'legacy_rows': read_rows(legacy), 'new_rows': read_rows(new),
        }
    for name, final_dir in args.final:
        label = str(name)
        final = check_dir(final_dir, f'{label} final dir')
        if label not in versions:
            slug = slugify(label)
            require(slug not in slugs, f'final name collides after sanitizing: {label}')
            slugs.add(slug)
            versions[label] = {
                'label': label, 'slug': slug, 'legacy': None, 'new': None, 'final': final,
                'legacy_rows': {}, 'new_rows': {},
            }
        else:
            require(versions[label]['final'] is None, f'duplicate final name: {label}')
            versions[label]['final'] = final
    return versions


def case_source(version, case_id):
    if case_id.startswith('dev-'):
        return version['new'], False, version['new_rows']
    return version['legacy'], True, version['legacy_rows']


def build_showcase(out, versions):
    showcase = out / 'showcase'
    audio_dir = showcase / 'audio'
    audio_dir.mkdir(parents=True)
    groups = {'short': [], 'swap': [], 'long': []}
    fixed = {'short': SHOWCASE_SHORT_IDS, 'swap': SHOWCASE_SWAP_IDS, 'long': SHOWCASE_LONG_IDS}
    manifest = {'fixed_ids': {k: list(v) for k, v in fixed.items()}, 'included': {}, 'missing': {}}

    for kind, ids in fixed.items():
        included, missing = [], []
        for case_id in ids:
            entry = {'id': case_id, 'ref': None, 'tracks': []}
            for label, version in versions.items():
                if not version['legacy'] and not version['new']:
                    continue
                score_dir, legacy, rows = case_source(version, case_id)
                if entry['ref'] is None and case_id in rows:
                    entry['ref'] = rows[case_id]
                if score_dir is None:
                    continue
                src, subdir = find_audio(score_dir, case_id, legacy)
                if src is None:
                    continue
                dst = audio_dir / f"{version['slug']}-{case_id}.wav"
                digest = copy_audio(src, dst)
                entry['tracks'].append({
                    'label': label, 'src': f'audio/{dst.name}', 'sha256': digest,
                    'source_subdir': subdir,
                })
            if entry['tracks']:
                if entry['ref'] is None:
                    entry['ref'] = {'text': '', 'words': [], 'kind': kind, 'pair': ''}
                groups[kind].append(entry)
                included.append(case_id)
            else:
                missing.append(case_id)
        manifest['included'][kind] = included
        manifest['missing'][kind] = missing

    cards = []
    for kind, title in (('short', '短句'), ('swap', '换词'), ('long', '长段')):
        parts = [f'<h2>{title}</h2>']
        entries = groups[kind]
        if kind == 'swap':
            pairs = {}
            for entry in entries:
                pair = entry['ref'].get('pair') or re.sub(r'-[AB]$', '', entry['id'])
                pairs.setdefault(pair, []).append(entry)
            for pair, rows in pairs.items():
                parts.append(f'<h3>{esc(pair)}</h3>')
                for entry in sorted(rows, key=lambda x: x['id']):
                    parts.extend(render_card(entry))
        else:
            for entry in entries:
                parts.extend(render_card(entry))
        if not entries:
            parts.append('<p class="empty">固定 ID 下无已实测音频。</p>')
        cards.append('\n'.join(parts))
    page = """<!doctype html>
<meta charset="utf-8">
<title>私有直听展示</title>
<style>
body{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;line-height:1.6}
article{border:1px solid #ddd;border-radius:8px;padding:.8rem 1rem;margin:.8rem 0}
audio{width:100%;max-width:420px;vertical-align:middle}
.ref{background:#f6f6f6;padding:.4rem .6rem;border-radius:4px}
.note{color:#666;font-size:.9rem}.empty{color:#888}
</style>
<h1>私有直听展示</h1>
<p class="note">所有音频均为合成（仅文本输入），非真人录音；仅限私有服务器本地打开，不发布、不转发。</p>
""" + '\n'.join(cards) + '\n'
    write_text(showcase / 'index.html', page)
    return manifest


def render_card(entry):
    ref = entry['ref']
    lines = [f'<article><h4>{esc(entry["id"])}</h4>']
    if ref.get('text'):
        lines.append(f'<div class="ref">参考文字：{esc(ref["text"])}</div>')
    if ref.get('words'):
        lines.append(f'<div class="note">目标词：{esc(" / ".join(ref["words"]))}</div>')
    if not ref.get('text'):
        lines.append('<div class="note">参考文字未随评分目录提供。</div>')
    for track in entry['tracks']:
        lines.append(
            f'<div><b>{esc(track["label"])}</b> · 合成音频 · 仅文本输入 · 非真人录音<br>'
            f'<audio controls preload="none" src="{esc(track["src"])}"></audio></div>'
        )
    lines.append('</article>')
    return lines


def final_audio(version, case_id):
    directory = version['final']
    if directory is not None:
        for folder in ('score-input', 'audio'):
            path = directory/folder/f'{case_id}.wav'
            if path.is_file() and not path.is_symlink() and audible(path):
                return path
    return None


def build_blind(out, versions, args):
    blind = out / 'blind'
    audio_dir = blind / 'audio'
    private_dir = out / 'private'
    audio_dir.mkdir(parents=True)
    final_labels = [label for label, version in versions.items() if version['final'] is not None]
    samples = []

    def add(case_id, kind):
        for label in final_labels:
            src = sources[label][case_id]
            if src is None:
                continue
            digest = sha256_file(src)
            samples.append({
                'case_id': case_id, 'kind': kind, 'version': label,
                'src': src, 'sha256': digest,
            })

    cases = BLIND_SHORT_IDS + BLIND_LONG_IDS + [f'{pair}-{side}' for pair in BLIND_SWAP_PAIRS for side in 'AB']
    sources = {label: {key: final_audio(versions[label], key) for key in cases} for label in final_labels}
    available = {key for source in sources.values() for key, path in source.items() if path is not None}
    screened_short = available.intersection(BLIND_SHORT_IDS)
    screened_long = available.intersection(BLIND_LONG_IDS)
    screened_pairs = [pair for pair in BLIND_SWAP_PAIRS if f'{pair}-A' in available or f'{pair}-B' in available]
    seen = set()
    for case_id in BLIND_SHORT_IDS:
        if len(seen) >= args.blind_short:
            break
        if case_id in screened_short and case_id not in seen:
            add(case_id, 'short')
            seen.add(case_id)
    for case_id in BLIND_LONG_IDS:
        if len(seen & set(BLIND_LONG_IDS)) >= args.blind_long:
            break
        if case_id in screened_long and case_id not in seen:
            add(case_id, 'long')
            seen.add(case_id)
    pairs_seen = set()
    for pair in screened_pairs:
        if len(pairs_seen) >= args.blind_swap_pairs:
            break
        add(f'{pair}-A', 'swap')
        add(f'{pair}-B', 'swap')
        pairs_seen.add(pair)

    require(bool(samples), 'no final audio found under the fixed blind IDs')
    material = '\n'.join(
        f"{s['version']}\t{s['case_id']}\t{s['sha256']}"
        for s in sorted(samples, key=lambda x: (x['version'], x['case_id']))
    )
    seed = args.blind_seed or hashlib.sha256(material.encode('utf-8')).hexdigest()
    order = list(range(len(samples)))
    random.Random(seed).shuffle(order)
    for position, index in enumerate(order, 1):
        sample = samples[index]
        sample['code'] = f'P{position:03d}'
        dst = audio_dir / f"{sample['code']}.wav"
        copy_audio(sample['src'], dst)
        sample['file'] = f'audio/{dst.name}'

    ordered = sorted(samples, key=lambda x: x['code'])
    cards = [
        '<article><h3>{code}</h3><p class="note">合成音频 · 仅文本输入 · 非真人录音</p>'
        '<audio controls preload="none" src="{src}"></audio></article>'
    ]
    blocks = []
    for sample in ordered:
        blocks.append(cards[0].format(code=esc(sample['code']), src=esc(sample['file'])))
    page = """<!doctype html>
<meta charset="utf-8">
<title>私有盲听包</title>
<style>
body{font-family:system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem;line-height:1.6}
article{border:1px solid #ddd;border-radius:8px;padding:.7rem 1rem;margin:.7rem 0}
audio{width:100%;max-width:520px}.note{color:#666;font-size:.9rem}
</style>
<h1>私有盲听包</h1>
<p class="note">每条只以 P 编号显示；全部为合成音频。请勿在本页记录版本或文字判断，答卷在独立评分表填写。仅限私有服务器本地打开。</p>
""" + '\n'.join(blocks) + '\n'
    write_text(blind / 'index.html', page)

    with (blind / '评分表.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        header = ['盲听编号']
        for i in range(1, 6):
            header.extend([f'评分人{i}_主播相似分(1-5)', f'评分人{i}_熟悉主播(是/否)', f'评分人{i}_实际听到的文字', f'评分人{i}_变声或漏句重复截尾爆音位置'])
        writer.writerow(header)
        for sample in ordered:
            writer.writerow([sample['code']] + [''] * 20)

    with (private_dir / '答案.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['盲听编号', '题号', '类别', '版本', '音频SHA256'])
        for sample in ordered:
            writer.writerow([sample['code'], sample['case_id'], sample['kind'], sample['version'], sample['sha256']])

    rules = """# 盲听验收规则（先填表，后解盲）

1. 评分人至少 3 人，其中熟悉主播的至少 2 人。每人在表头对应列填写 1–5 分（5 最好）、是否熟悉主播，并写一句备注；第 4、5 人可留空。
2. 每人先盲听并填写实际听到的文字、主播相似分与异常发生时间。主播相似分 4 表示能辨认出主播，5 表示高度相似；长段尤其记录是否中途变声、漏句、重复、截尾或爆音。
3. 通过线：至少 80% 的样本达到 4 分，至少两位熟悉主播的评分人确认身份；不得明显中途变声。缺失或被拒的终验音频不能从成品验收分母中删除。表中存在的 WAV 仅代表完成生成，不代表验收通过。
4. 机器转写、波形或片段完整性检测只作排查，不代替人工听评；本包不执行听评，也不代替任何人签通过。
5. 答卷只含 P 编号；组织者单独保留题号和版本，评分结束后再解盲。只交付 `blind/` 给听评人。
"""
    write_text(blind / '验收规则.md', rules)

    manifest = {
        'seed': seed,
        'final_labels': final_labels,
        'counts': {
            'short_cases': len({s['case_id'] for s in samples if s['kind']=='short'}),
            'swap_pairs': len({s['case_id'].rsplit('-',1)[0] for s in samples if s['kind']=='swap'}),
            'long_cases': len({s['case_id'] for s in samples if s['kind']=='long'}),
            'samples': len(ordered),
            'missing_by_version': {label: [case_id for case_id in BLIND_SHORT_IDS + [f'{p}-{side}' for p in BLIND_SWAP_PAIRS for side in 'AB'] + BLIND_LONG_IDS if final_audio(versions[label],case_id) is None] for label in final_labels},
        },
        'samples': [
            {k: s[k] for k in ('code', 'case_id', 'kind', 'version', 'sha256', 'file')}
            for s in ordered
        ],
    }
    write_text(private_dir / '编排.json', json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    return manifest


def main():
    args = parse_args()
    os.umask(0o077)
    versions = make_versions(args)
    out = args.out.resolve()
    input_dirs = []
    for version in versions.values():
        input_dirs.extend(p for p in (version['legacy'], version['new'], version['final']) if p is not None)
    for src in input_dirs:
        require(out != src and not out.is_relative_to(src) and not src.is_relative_to(out),
                f'output must be outside all input directories: {src}')
    require(not out.exists(), f'output already exists: {out}')
    out.mkdir(mode=0o700, parents=True)
    (out / 'private').mkdir(mode=0o700)

    showcase_manifest = build_showcase(out, versions)
    blind_manifest = build_blind(out, versions, args)

    readme = """# 私有试听交付包

- `showcase/index.html`：直听展示。固定 ID 择存在的音频，写明参考文字并逐条标注“合成音频 / 仅文本输入 / 非真人录音”。本地相对路径打开即可。
- `blind/index.html`：盲听包，只有编号、播放页和空白评分表；只把 `blind/` 交给听评人。组织者私留 `private/答案.csv`，先填表后解盲。
- 音频优先复制各评分目录 `score-input/` 下同评测响度的 WAV，缺失时回退 `audio/` 原始合成 WAV；来源子目录记在私有清单中。
- 本包只复制已实测音频并生成静态页/表格；不读取题库、不读取最终评分目录的 JSON、不合成、不听评、不打分、不启动任何网络服务。终验题文字未进入本包。
- 所有文件权限为 0700/0600，仅限私有服务器本地使用；不得上传外网或对外分享。
"""
    write_text(out / 'README.md', readme)
    source_manifest = {
        'script_sha256': sha256_file(Path(__file__).resolve()),
        'versions': [
            {
                'label': version['label'], 'slug': version['slug'],
                'legacy': str(version['legacy']) if version['legacy'] else None,
                'new': str(version['new']) if version['new'] else None,
                'final': str(version['final']) if version['final'] else None,
            }
            for version in versions.values()
        ],
        'showcase': showcase_manifest,
        'blind': {k: blind_manifest[k] for k in ('seed', 'final_labels', 'counts')},
    }
    write_text(out / 'private' / 'source-manifest.json',
               json.dumps(source_manifest, ensure_ascii=False, indent=2) + '\n')
    summary = {
        'showcase_cases': {k: len(v) for k, v in showcase_manifest['included'].items()},
        'blind_samples': blind_manifest['counts']['samples'],
        'blind_seed': blind_manifest['seed'],
        'retained_tiers': len([v for v in versions.values() if v['final'] is not None]),
        'out': str(out),
    }
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
