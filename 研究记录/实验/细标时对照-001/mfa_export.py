"""Convert Montreal word tiers to character records; never split a multi-character interval."""
import json
import os
from pathlib import Path
import sys


def main(root):
    os.umask(0o077)
    rows=json.loads((root/'fixed/cases.json').read_text())
    corpus=root/'fixed/corpus'; aligned=root/'mfa-output'
    known={p.split()[0] for p in (root/'mfa-assets/mandarin_china_mfa.dict').read_text().splitlines() if p.strip()}
    records={}
    for row in rows:
        file=aligned/Path(row['wave']).relative_to(corpus).with_suffix('.json')
        oovs=[i for i,c in enumerate(row['text']) if c not in known]
        record=records[row['id']]={'spans':[],'oov_positions':oovs}
        if not file.exists():
            record['error']='mfa_missing_export'
            continue
        data=json.loads(file.read_text())
        words=[v for k,v in data['tiers'].items() if k.endswith('words')]
        if len(words)!=1 or words[0]['type']!='interval':
            record['error']='mfa_invalid_word_tier'
            continue
        record['spans']=[x for x in words[0]['entries'] if x[2].strip() and x[2] not in ('<eps>','sil','sp')]
        if oovs:
            record['error']='mfa_out_of_dictionary'
        elif any(len(x[2])!=1 for x in record['spans']):
            record['error']='mfa_non_character_label'
    with (root/'mfa-raw.json').open('x') as f:
        json.dump(records,f,ensure_ascii=False,allow_nan=False)
    print(json.dumps({'clips':len(records),'errors':{i:r['error'] for i,r in records.items() if 'error' in r}}))


if __name__=='__main__': main(Path(sys.argv[1]))
