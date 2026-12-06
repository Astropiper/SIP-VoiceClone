#!/usr/bin/env python3
"""Verify expanded.pt: parent 507 rows unchanged bitwise, vocab/center/scale
preserved, all rows structurally valid, provenance consistent."""
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, '/data/wsl/语音信息合成/程序/SIP-VoiceClone/venv-cu121/lib/python3.12/site-packages')

ROOT = Path('/data/wsl/语音信息合成')
PARENT = ROOT / '实验/按字对齐-T22-7f3aC9-provenance/aligned-v2-provenance.pt'
MANIFEST = ROOT / '实验/字音扩量-task21-ncZLmW/training-private.jsonl'
EXPANDED = ROOT / '实验/新二续练-T23-001/扩量数据-001/expanded.pt'
EXPECTED_PARENT_SHA = '6abc5a86b12748016948f72930e262d745517dc557c33312bf2c3c54745faf22'
EXPECTED_EXPANDED_SHA = '3ce95e66c57a17eb0a06c48e333b1d5fd1446607c3481172171f419a2dcb897e'


def sha256_file():
    h = hashlib.sha256()
    with EXPANDED.open('rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def tensor_bytes(t):
    return t.contiguous().numpy().tobytes()


def main():
    report = {}
    parent_sha = hashlib.sha256(PARENT.read_bytes()).hexdigest()
    assert parent_sha == EXPECTED_PARENT_SHA, 'parent sha mismatch'
    expanded_sha = sha256_file()
    assert expanded_sha == EXPECTED_EXPANDED_SHA, 'expanded sha mismatch'
    parent = torch.load(PARENT, weights_only=True, map_location='cpu')
    exp = torch.load(EXPANDED, weights_only=True, map_location='cpu')
    manifest = [json.loads(x) for x in MANIFEST.read_text().splitlines() if x.strip()]

    n_parent = len(parent['rows'])
    rows = exp['rows']
    report['expanded_sha256'] = expanded_sha
    report['expanded_rows'] = len(rows)
    report['parent_rows'] = n_parent
    report['vocab_size'] = len(exp['vocab'])
    report['vocab_size_parent'] = len(parent['vocab'])
    report['pinyin_types'] = len(exp['vocab']) - 2

    # 1. vocab identical
    report['vocab_identical'] = exp['vocab'] == parent['vocab']
    assert report['vocab_identical'], 'vocab changed'

    # 2. center/scale identical (bitwise)
    report['center_bitwise_equal'] = tensor_bytes(exp['center']) == tensor_bytes(parent['center'])
    report['scale_bitwise_equal'] = tensor_bytes(exp['scale']) == tensor_bytes(parent['scale'])
    assert report['center_bitwise_equal'], 'center changed'
    assert report['scale_bitwise_equal'], 'scale changed'

    # 3. contract identical
    report['contract_identical'] = exp['contract'] == parent['contract']
    assert report['contract_identical'], 'contract changed'

    # 4. parent first n_parent rows bitwise unchanged
    mismatched = []
    for i in range(n_parent):
        a, b = parent['rows'][i], rows[i]
        same = (
            a['id'] == b['id'] and a['text'] == b['text'] and a['source'] == b['source']
            and tensor_bytes(a['tokens']) == tensor_bytes(b['tokens'])
            and tensor_bytes(a['durations']) == tensor_bytes(b['durations'])
            and a['features'].shape == b['features'].shape
            and tensor_bytes(a['features']) == tensor_bytes(b['features'])
        )
        if not same:
            mismatched.append(i)
    report['parent_bitwise_mismatch_count'] = len(mismatched)
    report['parent_bitwise_mismatch_sample'] = mismatched[:10]
    assert not mismatched, f'parent rows changed: {mismatched[:10]}'

    # 5. parent order preserved (ids equal, in same sequence)
    report['parent_ids_match_order'] = [r['id'] for r in parent['rows']] == [r['id'] for r in rows[:n_parent]]
    assert report['parent_ids_match_order'], 'parent order changed'

    # 6. all rows structural validity
    bad = []
    vocab_set = set(exp['vocab'])
    for i, r in enumerate(rows):
        if not (r['tokens'].numel() == r['durations'].numel()):
            bad.append((i, 'len'))
            continue
        if int(r['durations'].sum()) != r['features'].shape[0]:
            bad.append((i, 'dur_sum'))
            continue
        if r['features'].shape[1] != 768 or r['features'].dtype != torch.float16:
            bad.append((i, 'feat_shape'))
            continue
        if r['tokens'].min() < 0 or r['tokens'].max() >= len(exp['vocab']):
            bad.append((i, 'tok_range'))
            continue
        if not all(t == t for t in r['tokens'].tolist()):
            bad.append((i, 'tok_nan'))
    report['structural_bad_count'] = len(bad)
    report['structural_bad_sample'] = bad[:10]
    assert not bad, f'structural issues: {bad[:10]}'

    # 7. source_hashes provenance: parent keys unchanged + extra present
    sh = exp['source_hashes']
    report['source_hashes_count'] = len(sh)
    missing_parent = [k for k in parent['source_hashes'] if sh.get(k) != parent['source_hashes'][k]]
    report['source_hashes_parent_mismatch'] = missing_parent
    assert not missing_parent, 'parent source_hashes changed'
    # each extra row id must have a source hash matching manifest
    extra_mismatch = []
    for r in rows[n_parent:]:
        idx = int(r['id'])
        if sh.get(r['id']) != manifest[idx]['sha256']:
            extra_mismatch.append(r['id'])
    report['extra_source_hash_mismatch'] = extra_mismatch[:10]
    assert not extra_mismatch, 'extra source hash mismatch'

    # 8. parent ids are subset of manifest indices, unique overall
    ids = [int(r['id']) for r in rows]
    report['all_ids_unique'] = len(ids) == len(set(ids))
    assert report['all_ids_unique'], 'duplicate ids'
    report['all_ids_in_manifest_range'] = all(0 <= i < len(manifest) for i in ids)
    assert report['all_ids_in_manifest_range'], 'id out of range'

    # 9. verify text/tokens consistency via pypinyin + vocab for a sample of extras
    from pypinyin import Style, lazy_pinyin
    import unicodedata
    def characters(text):
        return ''.join(c for c in unicodedata.normalize('NFKC', text) if unicodedata.category(c)[0] in 'LN')
    idmap = {t: i for i, t in enumerate(exp['vocab'])}
    texterr = []
    for r in rows:
        py = lazy_pinyin(r['text'], style=Style.TONE3, neutral_tone_with_five=True, tone_sandhi=True)
        ids2 = [idmap[t] for t in py]
        if ids2 != r['tokens'].tolist():
            texterr.append(r['id'])
    report['text_token_mismatch_count'] = len(texterr)
    report['text_token_mismatch_sample'] = texterr[:10]
    assert not texterr, f'text/token mismatch: {texterr[:10]}'

    # 10. rejection file consistency
    rej = json.loads((ROOT / '实验/新二续练-T23-001/扩量数据-001/rejection-private.json').read_text())
    acc = sum(1 for v in rej.values() if v in ('accepted', 'parent_accepted'))
    report['rejection_file_accepted'] = acc
    report['rejection_file_total'] = len(rej)
    report['rejection_reason_kinds'] = sorted({v.split(':')[0] for v in rej.values()})
    assert acc == len(rows), f'accepted count {acc} != rows {len(rows)}'
    assert len(rej) == len(manifest), 'rejection file size mismatch'

    report['verified'] = True
    out = ROOT / '实验/新二续练-T23-001/扩量数据-001/verify.json'
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
