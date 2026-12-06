"""Evaluate the second-round checkpoint on the exact original 9/2/4 suite."""
import argparse
from pathlib import Path
import os

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import score_text as s
import torch
from score_compare import evaluate


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    os.umask(0o077)
    if not args.out.resolve().is_relative_to(s.RUN) or torch.version.cuda is not None:
        ap.error('Use CPU runtime and private run folder')
    torch.set_num_threads(6); torch.set_num_interop_threads(1)
    model,vocab,identity=s.load_model(args.checkpoint,args.data)
    data=torch.load(args.data,weights_only=True,map_location='cpu')
    data['vocab']=vocab
    evaluate(model,data,'direct',args.out,identity['step'],train_examples=4)
    s.r.tp.atomic_json(args.out/'identity.json', identity | {
        'summary_sha256': s.r.tp.sha256_file(args.out/'summary.json')})


if __name__=='__main__':
    main()
