"""Freeze supplemental text-only probes; fail closed on unaudited extra audio."""
import argparse
from pathlib import Path

from common import PILOT, c, context, previous, private_dir, read_json, write_json


def main(work):
    work = private_dir(work)
    cfg, vocab, _ = context()
    archived = read_json(PILOT/'new/generation.json')['rows']
    used = {tuple(vocab.encode(x['text'])) for x in archived}
    for ids, _ in cfg['rows']:
        used.add(tuple(ids.tolist()))
    options = [('今天我们吃{}。', [('米饭','面条'),('苹果','香蕉'),('包子','饺子')]),
               ('我喜欢{}。', [('读书','唱歌'),('游泳','跑步'),('中文','音乐'),('北京','上海'),('苹果','西瓜'),('学习','工作')])]
    covered = []
    for pair, (template, choices) in enumerate(options, 1):
        for a, b in choices:
            texts = [template.format(x) for x in (a,b)]
            codes = [tuple(vocab.encode(x)) for x in texts]
            if codes[0] == codes[1] or any(previous.UNK_ID in x or x in used for x in codes):
                continue
            for j, (text, target, other) in enumerate(zip(texts,(a,b),(b,a),strict=True),1):
                ref=c.normalize_text(text)
                assert target in ref and other not in ref
                covered.append({'id':f'covered-{pair}-{j}','kind':'covered','scene':f'C{pair}','text':text,'swap':[target,other]})
            used.update(codes)
            break
        else:
            raise ValueError(f'No fully covered probe in group {pair}')
    # The original development audit passed exactly the nine already used clips.
    # No later independently qualified, split-approved manifest is used here.
    payload = {'covered':covered,'extra':[], 'extra_status':'no_qualified_additional_manifest_frozen',
               'training_sha256':cfg['selection_sha256']}
    path=work/'eval-private.json'
    write_json(path,payload)
    write_json(work/'eval-freeze.json',{'covered_groups':2,'covered_count':4,'covered_unknown':0,
                                        'extra_count':0,'extra_scene_count':0,'extra_status':payload['extra_status'],
                                        'manifest_sha256':c.file_sha256(path)})
    print('frozen: 2 covered groups, 0 qualified additional development items',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('work',type=Path)
    main(p.parse_args().work)
