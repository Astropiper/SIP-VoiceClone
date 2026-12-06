"""One-time final scoring: bind the terminal development decision to the locked bank."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys

ROOT=Path('/data/wsl/语音信息合成/实验/新二续练-T23-001')


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--decision',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--lock',type=Path,required=True)
    p.add_argument('--questions',type=Path,required=True)
    args=p.parse_args(); os.umask(0o077)
    if args.decision.resolve()!=ROOT/'coverage-decision.json':p.error('Terminal development decision required')
    decision=json.loads(args.decision.read_text()); lock=json.loads(args.lock.read_text())
    if args.questions.name!='final-questions.sealed.json' or lock['sha256'][args.questions.name]!=sha(args.questions):
        p.error('Wrong final bank')
    if sha(args.checkpoint)!=decision['retained_sha256']:p.error('Checkpoint not retained by terminal decision')
    evaluator=Path(__file__).with_name('score_text.py')
    out=ROOT/'final-retained'; release=ROOT/'FINAL-RELEASE.json'
    with release.open('x') as f:
        json.dump({'opened_at':datetime.now(timezone.utc).isoformat(),'retained_sha256':decision['retained_sha256'],
        'decision_sha256':sha(args.decision),'bank_sha256':sha(args.questions),'evaluator_sha256':sha(evaluator),
        'scope':'one final score, not used for further training/selection'},f,ensure_ascii=False,indent=2)
    subprocess.run([sys.executable,'-B',str(evaluator),'--checkpoint',str(args.checkpoint),'--data',str(args.data),
        '--split','final','--questions',str(args.questions),'--lock',str(args.lock),'--selection',str(release),'--out',str(out)],check=True)
    summary=json.loads((out/'summary.json').read_text())
    if summary['checkpoint_sha256']!=decision['retained_sha256'] or summary['status']!='completed':
        raise RuntimeError('Final scoring did not complete as declared')
    with (out/'release-receipt.json').open('x') as f:
        json.dump({'release_sha256':sha(release),'summary_sha256':sha(out/'summary.json')},f,indent=2)


if __name__=='__main__':main()
