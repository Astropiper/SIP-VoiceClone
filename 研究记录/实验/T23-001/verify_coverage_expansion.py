#!/usr/bin/env python3
"""Verify coverage-vocab expansion caches."""
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, '/data/wsl/语音信息合成/程序/SIP-VoiceClone/venv-cu121/lib/python3.12/site-packages')

ROOT = Path('/data/wsl/语音信息合成')
PARENT = ROOT / '实验/按字对齐-T22-7f3aC9-provenance/aligned-v2-provenance.pt'
MANIFEST = ROOT / '实验/字音扩量-task21-ncZLmW/training-private.jsonl'
OUT = ROOT / '实验/新二续练-T23-001/扩量覆盖数据-001'
CONTROL = OUT / 'control.pt'
EXPANDED = OUT / 'expanded.pt'


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def tb(t):
    return t.contiguous().numpy().tobytes()
def pinned_load(path, expected):
    if sha(path) != expected:
        raise SystemExit(f'Unexpected cache digest: {path}')
    return torch.load(path, weights_only=True, map_location='cpu')


def main():
    rep = {}
    parent=pinned_load(PARENT,'6abc5a86b12748016948f72930e262d745517dc557c33312bf2c3c54745faf22')
    ctrl=pinned_load(CONTROL,'0f06bd42de0d512d781fb82cbd50dc99c2298ef5615c659eab3d2573382f9fa8')
    exp=pinned_load(EXPANDED,'38b4ec595cfe47410b06fc143e8d1b8505a4c8b14e5d7cc28c448d7b8e897b0b')
    man = [json.loads(x) for x in MANIFEST.read_text().splitlines() if x.strip()]

    rep['parent_sha256'] = sha(PARENT)
    rep['control_sha256'] = sha(CONTROL)
    rep['expanded_sha256'] = sha(EXPANDED)
    rep['rows_control'] = len(ctrl['rows'])
    rep['rows_expanded'] = len(exp['rows'])
    rep['vocab_control'] = len(ctrl['vocab'])
    rep['vocab_expanded'] = len(exp['vocab'])

    # Shared vocab and original 710 prefix unchanged
    rep['vocab_identical_two_arms'] = ctrl['vocab'] == exp['vocab']
    rep['original_710_prefix_unchanged'] = exp['vocab'][:710] == parent['vocab'][:710]
    assert rep['vocab_identical_two_arms'] and rep['original_710_prefix_unchanged']
    new_tokens = exp['vocab'][710:]
    rep['appended_token_count'] = len(new_tokens)

    # Contract, center, scale identical
    for k in ('contract',):
        rep[k + '_identical'] = parent[k] == ctrl[k] == exp[k]
        assert rep[k + '_identical']
    for k in ('center', 'scale'):
        rep[k + '_bitwise_equal_all'] = tb(parent[k]) == tb(ctrl[k]) == tb(exp[k])
        assert rep[k + '_bitwise_equal_all']

    # Parent 507 rows unchanged bitwise in both caches
    bad_ctrl, bad_exp = [], []
    for i in range(507):
        a, c, e = parent['rows'][i], ctrl['rows'][i], exp['rows'][i]
        def eq(x, y):
            return (x['id'] == y['id'] and x['text'] == y['text'] and x['source'] == y['source']
                    and tb(x['tokens']) == tb(y['tokens'])
                    and tb(x['durations']) == tb(y['durations'])
                    and x['features'].shape == y['features'].shape
                    and tb(x['features']) == tb(y['features']))
        if not eq(a, c): bad_ctrl.append(i)
        if not eq(a, e): bad_exp.append(i)
    rep['parent_bitwise_mismatch_control'] = bad_ctrl
    rep['parent_bitwise_mismatch_expanded'] = bad_exp
    assert not bad_ctrl and not bad_exp
    rep['parent_order_identical'] = [r['id'] for r in ctrl['rows']] == [r['id'] for r in parent['rows']] == [r['id'] for r in exp['rows'][:507]]
    assert rep['parent_order_identical']

    # Structural validity and per-arm token IDs
    def arm_ids(rows):
        s = set()
        for r in rows:
            s.update(int(x) for x in r['tokens'].tolist())
        return sorted(s)
    def check(rows, label):
        bad = []
        for i, r in enumerate(rows):
            if r['tokens'].numel() != r['durations'].numel(): bad.append((i, 'len'))
            if int(r['durations'].sum()) != r['features'].shape[0]: bad.append((i, 'dur_sum'))
            if r['features'].shape[1] != 768: bad.append((i, 'dim'))
            if int(r['tokens'].min()) < 0 or int(r['tokens'].max()) >= len(exp['vocab']): bad.append((i, 'range'))
        rep[label + '_structural_bad'] = bad[:20]
        assert not bad
        return arm_ids(rows)
    ctrl_ids = check(ctrl['rows'], 'control')
    exp_ids = check(exp['rows'], 'expanded')
    parent_ids = arm_ids(parent['rows'])
    rep['control_token_ids'] = ctrl_ids
    rep['expanded_token_ids'] = exp_ids
    rep['control_ids_equal_original'] = ctrl_ids == parent_ids
    rep['new_expanded_ids'] = sorted(set(exp_ids) - set(ctrl_ids))
    assert rep['control_ids_equal_original']

    # Provenance
    rep['source_hashes_control_count'] = len(ctrl['source_hashes'])
    rep['source_hashes_expanded_count'] = len(exp['source_hashes'])
    for src, cache in (('control', ctrl), ('expanded', exp)):
        bad = [k for k, v in parent['source_hashes'].items() if cache['source_hashes'].get(k) != v]
        rep[src + '_parent_source_hash_mismatch'] = bad
        assert not bad
    extra_bad = []
    for r in exp['rows'][507:]:
        idx = int(r['id'])
        if exp['source_hashes'].get(r['id']) != man[idx]['sha256']:
            extra_bad.append(r['id'])
    rep['extra_source_hash_mismatch'] = extra_bad[:20]
    assert not extra_bad

    # Text-token consistency for all rows using shared vocab
    from pypinyin import Style, lazy_pinyin
    import unicodedata
    def chars(t):
        return ''.join(c for c in unicodedata.normalize('NFKC', t) if unicodedata.category(c)[0] in 'LN')
    idmap = {t: i for i, t in enumerate(exp['vocab'])}
    bad = []
    for r in exp['rows']:
        py = lazy_pinyin(r['text'], style=Style.TONE3, neutral_tone_with_five=True, tone_sandhi=True)
        if [idmap[t] for t in py] != r['tokens'].tolist():
            bad.append(r['id'])
    rep['text_token_mismatch_count'] = len(bad)
    rep['text_token_mismatch_sample'] = bad[:10]
    assert not bad

    # Rejection consistency
    rej = json.loads((OUT / 'rejection-private.json').read_text())
    from collections import Counter
    cnt = Counter(rej.values())
    rep['rejection_summary'] = dict(cnt)
    rep['accepted_rows'] = sum(1 for v in rej.values() if 'accepted' in v)
    assert rep['accepted_rows'] == len(exp['rows'])
    assert len(rej) == len(man)

    rep['verified'] = True
    (OUT / 'verify.json').write_text(json.dumps(rep, ensure_ascii=False, indent=2))
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
