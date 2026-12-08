"""Offline Mandarin Charsiu pilot; retain alignment indices before grouping by character."""
import argparse
import ast
import hashlib
from itertools import groupby
import json
import math
import os
from pathlib import Path
import sys

from g2pM import G2pM
import numpy as np
import torch
from transformers import Wav2Vec2Config, Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2Processor


EXPECTED_WEIGHTS='31be61b1c0e08e7545ebf8a72d1272f1e1d9e94ae7e67cac1ec529378194e02f'


def build(assets):
    sys.path.insert(0,str(assets))
    from models import Wav2Vec2ForFrameClassification
    from utils import forced_align
    # Load the published Chinese classes without importing the English-only
    # g2p_en path, which checks/downloads resources at import time.
    file=assets/'processors.py'
    assert hashlib.sha256(file.read_bytes()).hexdigest()=='4535a8a7ce16bedcc59bff90e54e909689fc74191aebff4f9e9798a1e504c7c8'
    tree=ast.parse(file.read_text(),filename=str(file))
    langs={'CharsiuPreprocessor','CharsiuPreprocessor_en','CharsiuPreprocessor_zh'}
    import_modules={'re','numpy','itertools','soundfile','librosa.core','g2pM','transformers'}
    body=[]
    for node in tree.body:
        if isinstance(node,ast.Import) and all(x.name in import_modules for x in node.names):
            body.append(node)
        elif isinstance(node,ast.ImportFrom) and node.module in import_modules:
            body.append(node)
        elif isinstance(node,ast.ClassDef) and node.name in langs:
            for child in ast.walk(node):
                if isinstance(child,ast.Constant) and child.value=='charsiu/tokenizer_zh_pinyin':
                    # Construct the exact tokenizer from its local vocabulary.
                    child.value=str(assets/'zh-vocab.json')
            body.append(node)
    namespace={}
    exec(compile(ast.Module(body=body,type_ignores=[]),str(file),'exec'),namespace)
    cls=namespace['CharsiuPreprocessor_zh']
    original=cls.__init__
    class LocalTokenizer:
        @staticmethod
        def from_pretrained(path):
            return Wav2Vec2CTCTokenizer(path)
    original.__globals__['Wav2Vec2CTCTokenizer']=LocalTokenizer
    processor=cls()
    config=Wav2Vec2Config.from_json_file(str(assets/'config.json'))
    assert math.prod(config.conv_stride)==160 and processor.sil_idx < config.vocab_size
    model=Wav2Vec2ForFrameClassification(config)
    weight=assets/'pytorch_model.bin'
    with weight.open('rb') as f:
        assert f.read(4)==b'PK\x03\x04', 'Not a ZIP checkpoint'
        f.seek(0)
        assert hashlib.file_digest(f,'sha256').hexdigest()==EXPECTED_WEIGHTS
    sd=torch.load(weight,map_location='cpu',weights_only=True)
    for suffix,i in (('weight_g',0),('weight_v',1)):
        old='wav2vec2.encoder.pos_conv_embed.conv.'+suffix
        new='wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight.original'+str(i)
        if old in sd and new in model.state_dict():
            sd[new]=sd.pop(old)
    model.load_state_dict(sd,strict=True)
    return processor, model.eval(), forced_align


def align(row, processor, model, forced_align):
    text=row['text']
    phones,words=processor.get_phones_and_words(text)
    if list(text)!=words:
        return {'error':'g2p_character_mismatch','character_count':len(words),'spans':[]}
    owners=np.repeat(np.arange(len(words)),[len(p) for p in phones])
    ids=processor.get_phone_ids(phones,append_silence=False)
    assert len(ids)==len(owners)
    if any(i in {processor.sil_idx, processor.processor.tokenizer.unk_token_id} or not 0<=i<model.config.vocab_size for i in ids):
        return {'error':'g2p_unknown_phone','spans':[]}
    audio=processor.audio_preprocess(row['wave'],sr=16000).view(1,-1)
    with torch.inference_mode():
        cost=model(audio).logits.softmax(dim=-1)[0].numpy()
    # Same >=4-frame silence filter as Charsiu._get_sil_mask.
    mask=[]
    for label, run in groupby(cost.argmax(axis=-1)):
        count=len(list(run))
        mask.extend([label!=processor.sil_idx or count<4]*count)
    nonsil=np.flatnonzero(mask)
    if len(nonsil)<len(ids):
        return {'error':'not_enough_nonsilent_frames','spans':[]}
    path=np.asarray(forced_align(cost[nonsil,:],ids))
    assert len(path)==len(nonsil) and np.all(path[1:]>=path[:-1])
    assert np.all((0<=path)&(path<len(owners)))
    missing_phones=len(ids)-len(set(path))
    frames=owners[path]
    spans=[]
    for index,ch in enumerate(text):
        samples=nonsil[frames==index]
        if samples.size:
            spans.append([int(samples[0])/100,(int(samples[-1])+1)/100,ch])
    out={'spans':spans,'missing_phones':missing_phones}
    if len(spans)!=len(text): out['error']='charsiu_missing_character_span'
    elif missing_phones: out['error']='charsiu_missing_phone_path'
    return out


def main():
    os.umask(0o077)
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory',type=Path)
    ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args(); base=a.directory
    assert torch.version.cuda is None
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    processor,model,decoder=build(base/'charsiu-assets')
    rows=json.loads((base/'fixed/cases.json').read_text())
    chosen=[r for r in rows if r['id']=='train-01'] if a.smoke else rows
    result={r['id']:align(r,processor,model,decoder) for r in chosen}
    with (base/('charsiu-smoke.json' if a.smoke else 'charsiu-raw.json')).open('x') as f:
        json.dump(result,f,ensure_ascii=False,allow_nan=False)
    print(json.dumps({'clips':len(result),'errors':{i:r['error'] for i,r in result.items() if 'error' in r}},ensure_ascii=False))
    if a.smoke:
        assert result['train-01'].get('error') is None and len(result['train-01']['spans'])==len(chosen[0]['text'])


if __name__=='__main__': main()
