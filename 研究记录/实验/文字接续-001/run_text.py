"""Isolated CPU text-to-fixed-HuBERT training and text-only WAV inference."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from collections import defaultdict
from dataclasses import asdict

ROOT = Path('/data/wsl/语音信息合成')
EXP = ROOT/'实验'
SIP = ROOT/'程序/SIP-VoiceClone'
PAIR = EXP/'整句续练对照-001'
TRIAL = EXP/'第二步开发试跑-YxdwIB'
for var in ('HF_HUB_OFFLINE','HF_DATASETS_OFFLINE','TRANSFORMERS_OFFLINE'):
    os.environ[var]='1'
os.environ['HF_HUB_CACHE']=str(SIP/'vocos-hf/hub')
sys.path[:0]=[str(TRIAL),str(PAIR),str(SIP)]
sys.dont_write_bytecode=True

import torch
from torch.nn.utils.rnn import pad_sequence
from tts.text import TextAcousticModel, TextModelConfig, TextVocabulary, UNK_ID
from tts.data import MEL_SAMPLE_RATE, load_clean_waveforms
import soundfile as sf
import train_pair as tp
import trial as old

SEED=24501
STEPS=1600
SIZE=1536
BATCH=6
CAP=640
INIT_LR=4e-4
RECIPE='fixed-hubert-text-development-v1'
NEW=('今天我们先说第一件事。','如果明天下雨，我们就改天再见。')
VOCOS_REV='0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21'
VOCOS_PINS={'pytorch_model.bin':'97ec976ad1fd67a33ab2682d29c0ac7df85234fae875aefcc5fb215681a91b2a',
            'config.yaml':'da9033922f969a47f0c160010226919e59f27761fd5066f3828d46de6650b0fc'}
require=old.require


def manifest(path):
    require(tp.sha256_file(path)==old.PINS[path], 'Pinned manifest changed')
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def pick_data():
    training,dev=manifest(old.TRAIN),manifest(old.DEV)
    require(len(training)==20304 and len(dev)==9 and len({r['source'] for r in dev})==4, 'Unexpected split sizes')
    sealed={'2026年07月31日21点场','2026年07月12日14点场'}
    excluded={r['source'] for r in dev} | sealed
    require(not ({r['source'] for r in training}&excluded), 'Training set crosses holds')
    dev_chars={old.characters(d) for d in dev}
    dev_pcm={d['pcm_sha256'] for d in dev}
    dev_paths={Path(d['audio']).resolve() for d in dev}
    chars_seen=set(); pcm_seen=set(); src_count=defaultdict(int); selected=[]
    holder=list(training); random.Random(SEED).shuffle(holder)
    for r in holder:
        if not (1.3<=r['duration_s']<=6.0 and old.chinese(r) and r['music_evidence']=='machine_not_detected'):
            continue
        chars=old.characters(r)
        if src_count[r['source']]>=8 or chars in chars_seen or chars in dev_chars or r['pcm_sha256'] in pcm_seen|dev_pcm:
            continue
        if Path(r['audio']).resolve() in dev_paths or any(old.duplicates(r,d) for d in dev):
            continue
        require('封存' not in r['source']+r['audio'], 'Sealed input')
        chars_seen.add(chars); pcm_seen.add(r['pcm_sha256']); src_count[r['source']]+=1; selected.append(r)
        if len(selected)==SIZE:
            break
    require(len(selected)==SIZE, 'Not enough eligible training clips')
    require(not any('封存' in r['audio']+r['source'] or r['source'] in sealed for r in dev), 'Sealed development input')
    return selected,dev


def encode(hub, row, development=False, verified=False):
    if not verified:
        root=(old.DEV.parent/'case-audio' if development else EXP/'全库训练数据-001/train-A-all')
        old.verify_audio(row, root)
    wav,_=load_clean_waveforms(Path(row['audio']))
    with torch.no_grad():
        feats,lens=hub(wav.unsqueeze(0),torch.tensor([wav.numel()]))
    expected=1+(wav.numel()-old.CONTRACT['receptive_field'])//old.CONTRACT['stride']
    old.check_features(feats,lens,torch.tensor([expected]))
    return feats[0,:expected].contiguous()


def cache_targets(run, hub, training, vocab):
    rows=[]
    for i,r in enumerate(training,1):
        tokens=vocab.encode(r['text']); require(UNK_ID not in tokens,'Unknown label in training')
        rows.append((torch.tensor(tokens), encode(hub,r).half()))
        if i%128==0:
            print(f'TARGETS {i}/{SIZE}',flush=True)
    return rows


def batch(rows,indices):
    tokens, feats=zip(*(rows[i] for i in indices))
    return (pad_sequence(tokens,batch_first=True),torch.tensor([len(t) for t in tokens]),
            pad_sequence([f.float() for f in feats],batch_first=True),torch.tensor([len(f) for f in feats]))


def load_voc_and_decoder():
    cache=SIP/'vocos-hf/hub/models--charactr--vocos-mel-24khz'
    require((cache/'refs/main').read_text().strip()==VOCOS_REV,'Vocos cache changed')
    for name,digest in VOCOS_PINS.items():
        require(tp.sha256_file(cache/'snapshots'/VOCOS_REV/name)==digest,'Vocos file changed')
    digest=tp.sha256_file(old.MEL_CKPT)
    state=old.load_checkpoint(old.MEL_CKPT,old.MEL)
    old.check_pair(old.CONTRACT,state,digest)
    decoder=old.MelDecoder(old.MelDecoderConfig(**state['model_config'])).eval().requires_grad_(False)
    decoder.load_state_dict(state['model'],strict=True)
    return decoder,old.load_vocos()


def load_hub():
    hub=old.LayerEncoder(tp.freeze(old.load_hubert(old.HUBERT,torch.device('cpu'))),12)
    require((hub.content_id,hub.dim,hub.layer,hub.first_frame_seconds,hub.frame_step_seconds)==
            (old.HUB_ID,768,12,old.CONTRACT['first_frame_seconds'],old.CONTRACT['frame_step_seconds']), 'Wrong feature extractor')
    return hub


def save(run, model, optimizer, vocab, step, rng):
    ck=run/f'text-{step:04}.pt'
    tp.atomic_torch_save(ck,{'format':RECIPE,'step':step,'model':model.state_dict(),
                            'contract':old.CONTRACT,'config':asdict(model.config),'vocabulary':vocab.tokens,
                            'optimizer':optimizer.state_dict(),'batch_rng':rng.getstate(),'torch_rng':torch.get_rng_state()})
    tp.atomic_json(ck.with_suffix('.json'),{'step':step,'sha256':tp.sha256_file(ck),'bytes':ck.stat().st_size})
    return ck


def reload(ck):
    receipt=json.loads(ck.with_suffix('.json').read_bytes()); require(receipt['sha256']==tp.sha256_file(ck),'Wrong text weight hash')
    data=torch.load(ck,map_location='cpu',weights_only=True)
    require(data['format']==RECIPE and data['contract']==old.CONTRACT and data['step']==receipt['step'], 'Text weights do not match recoverable step/decoder')
    model=TextAcousticModel(TextModelConfig(**data['config'])).eval()
    model.load_state_dict(data['model'],strict=True)
    return model,TextVocabulary(data['vocabulary'])


@torch.inference_mode()
def render(decoder,voc,features,frames,path):
    n=torch.tensor([frames]); samples=old.CONTRACT['receptive_field']+(n-1)*old.CONTRACT['stride']
    mel_n=samples*MEL_SAMPLE_RATE//(old.CONTRACT['sample_rate']*old.MEL_HOP)+1
    mel=decoder(features[:,:frames,:],n,mel_n,first_frame_seconds=old.CONTRACT['first_frame_seconds'],frame_step_seconds=old.CONTRACT['frame_step_seconds'])
    wave=voc.decode(mel.transpose(1,2).contiguous()).squeeze(0).clamp(-1,1)
    require(wave.ndim==1 and bool(wave.isfinite().all()) and bool(wave.abs().max()>0),'Invalid audio')
    with path.open('xb') as stream:
        sf.write(stream,wave.numpy(),MEL_SAMPLE_RATE,format='WAV',subtype='PCM_16')
    info=sf.info(path)
    require(info.samplerate==MEL_SAMPLE_RATE and info.frames==wave.numel() and info.channels==1,'WAV verification failed')
    return {'path':str(path),'seconds':info.frames/info.samplerate,'frames':frames,'sha256':tp.sha256_file(path)}


@torch.inference_mode()
def infer(text,model,vocab,decoder,voc,path):
    tokens=torch.tensor([vocab.encode(text)])
    n=torch.tensor([tokens.size(1)])
    decoded=model.generate(tokens,n,max_frames=CAP)
    frames=int(decoded.lengths.item()); hit=bool(decoded.hit_limit.item())
    require(1<=frames<=CAP and bool(decoded.features.isfinite().all()),'Invalid predicted sequence')
    return render(decoder,voc,decoded.features,frames,path)|{'tokens':tokens.numel(),'unknown':int((tokens==UNK_ID).sum()),'hit_limit':hit}


def develop(run, ck, dev, hub):
    model,vocab=reload(ck); decoder,voc=load_voc_and_decoder()
    out=run/'audio'; out.mkdir(mode=0o700)
    mappings={s:f'S{i}' for i,s in enumerate(sorted({r['source'] for r in dev}),1)}
    rows=[]
    with torch.inference_mode():
        for i,r in enumerate(dev,1):
            key=f'{i:04}'
            pred=infer(r['text'],model,vocab,decoder,voc,out/f'{key}-prediction.wav')
            f=encode(hub,r,development=True).unsqueeze(0)
            baseline=render(decoder,voc,f,f.shape[1],out/f'{key}-real-features.wav')
            rows.append({'id':key,'kind':'dev','source_key':mappings[r['source']],'text':r['text'],
                         'tracks':{'prediction':pred,'real_features':baseline}})
            print(f'GENERATED {key} {pred["frames"]} {baseline["frames"]} frames',flush=True)
        for i,text in enumerate(NEW,1):
            key=f'new-{i}'
            pred=infer(text,model,vocab,decoder,voc,out/f'{key}-prediction.wav')
            rows.append({'id':key,'kind':'new','source_key':'new','text':text,'tracks':{'prediction':pred}})
            print(f'GENERATED {key} {pred["frames"]} frames',flush=True)
    tp.atomic_json(run/'generation.json',{'checkpoint':ck.name,'checkpoint_sha256':tp.sha256_file(ck),'rows':rows})


def train(run, progress, smoke):
    selected,dev=pick_data()
    vocab=TextVocabulary.build(r['text'] for r in selected)
    tp.atomic_json(run/'protocol.json',{'mode':'smoke' if smoke else 'train','format':RECIPE,'seed':SEED,'max_lr':INIT_LR,
                   'batch_size':BATCH,'planned_updates':4 if smoke else STEPS,'training_pool':SIZE,
                   'dev':len(dev),'train_scenes':len({r['source'] for r in selected}),'contract':old.CONTRACT,
                   'vocabulary_size':len(vocab),'manifest_shas':{p.name:sha for p,sha in old.PINS.items()},'torch':str(torch.__version__),'max_frames':CAP})
    with (run/'selected.jsonl').open('x') as stream:
        stream.writelines(json.dumps(row,ensure_ascii=False)+'\n' for row in selected)
    hub=load_hub()
    try:
        progress['phase']='prepare_targets'
        dataset=cache_targets(run,hub,selected[:2] if smoke else selected,vocab)
        progress['cached_clips']=len(dataset)
        model=TextAcousticModel(TextModelConfig(vocab_size=len(vocab),acoustic_dim=768,dim=128,
                                encoder_layers=2,decoder_layers=2,heads=4,ff_dim=384,dropout=.1))
        optimizer=torch.optim.AdamW(model.parameters(),lr=INIT_LR,weight_decay=.01)
        rng=random.Random(SEED)
        weights=model.frame_output.weight.detach().clone()
        steps=4 if smoke else STEPS
        progress['phase']='train'
        with (run/'metrics.jsonl').open('x') as log:
            for step in range(1,steps+1):
                if smoke:
                    ids=[0,1]
                else:
                    anchor=rng.randrange(len(dataset)); n=dataset[anchor][1].size(0)
                    options=sorted(rng.sample(range(len(dataset)),36),key=lambda i:abs(dataset[i][1].size(0)-n))
                    ids=options[:BATCH]
                lr=INIT_LR*(step/160 if step<=160 else .15+.85*.5*(1+math.cos(math.pi*(step-160)/(STEPS-160))))
                for group in optimizer.param_groups: group['lr']=lr
                optimizer.zero_grad(set_to_none=True)
                out=model(*batch(dataset,ids))
                require(bool(out.loss.isfinite()), f'Non-finite objective at {step}')
                out.loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
                optimizer.step(); progress['update']=step
                row={'update':step,'lr':lr,'loss':float(out.loss.detach()),'acoustic':float(out.acoustic_loss.detach()),
                     'stop':float(out.stop_loss.detach()), 'indices':ids}
                log.write(json.dumps(row,allow_nan=False)+'\n'); log.flush()
                if step==1 or step%100==0 or step==steps: print(json.dumps(row),flush=True)
                if step%400==0 or step==steps: ck=save(run,model,optimizer,vocab,step,rng)
        require(not torch.equal(weights,model.frame_output.weight), 'No text model update')
        del dataset,model,optimizer
        if smoke:
            m,v=reload(ck); dec,voc=load_voc_and_decoder()
            meta=infer(dev[3]['text'],m,v,dec,voc,run/'smoke.wav')
            tp.atomic_json(run/'smoke.json',{k:v for k,v in meta.items() if k!='path'})
        else:
            progress['phase']='generation'; develop(run,ck,dev,hub)
    finally:
        hub.close()


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--train',action='store_true'); group.add_argument('--smoke',action='store_true'); group.add_argument('--text')
    p.add_argument('--out',type=Path,required=True); p.add_argument('--checkpoint',type=Path)
    a=p.parse_args()
    require(not torch.cuda.is_available() and torch.version.cuda is None,'CPU-only runtime required')
    torch.set_num_threads(6); torch.set_num_interop_threads(1); torch.manual_seed(0)
    a.out.mkdir(mode=0o700)
    start=time.monotonic(); progress={'status':'failed','update':0}
    try:
        if a.text is not None:
            require(a.checkpoint is not None,'Text-only inference requires a saved checkpoint')
            model,vocab=reload(a.checkpoint); decoder,voc=load_voc_and_decoder()
            tp.atomic_json(a.out/'inference.json',infer(a.text,model,vocab,decoder,voc,a.out/'prediction.wav'))
        else:
            train(a.out,progress,a.smoke)
        progress['status']='completed'
    except Exception as exc:
        progress['error']=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        progress['seconds']=time.monotonic()-start; tp.atomic_json(a.out/'exit.json',progress)


if __name__=='__main__': main()
