import json, sys, unicodedata
from pathlib import Path
import torch
ROOT=Path("/data/wsl/语音信息合成")
sys.path[:0]=[str(ROOT/"实验/第二步开发试跑-YxdwIB"),str(ROOT/"实验/按字生成-T22-001"),str(ROOT/"实验/第二步文字接续-PoBen5"),str(ROOT/"程序/SIP-VoiceClone")]
from condition_model import Config, Model
from features import LayerEncoder
from tts.hubert import load_hubert
from tts.text import TextVocabulary, UNK_ID
from tts.data import load_clean_waveforms
from tts.train import load_checkpoint

def load_text(ckpt,cachep,device):
    state=torch.load(ckpt,map_location="cpu",weights_only=True)
    cache=torch.load(cachep,map_location="cpu",weights_only=True)
    model=Model(Config(**state["config"]),cache["center"],cache["scale"]).to(device).eval()
    model.load_state_dict(state["model"],strict=True)
    return model,TextVocabulary(cache["vocab"]),state,cache

def chars(t): return "".join(c for c in unicodedata.normalize("NFKC",t) if unicodedata.category(c)[0] in "LN")

def stats(x,y):
    # x,y: frames x 768
    xc=x-x.mean(0,keepdim=True); yc=y-y.mean(0,keepdim=True)
    sx=torch.linalg.svdvals(xc.float()); sy=torch.linalg.svdvals(yc.float())
    ex=sx**2; ey=sy**2
    def pr(e): return float((e.sum()**2)/(e.square().sum()+1e-12))
    def r95(e):
        c=torch.cumsum(e,0)/e.sum(); return int((c<0.95).sum()+1)
    vx=x.var(0,unbiased=False); vy=y.var(0,unbiased=False)
    mask=vy>1e-8
    var_ratio=float((vx[mask]/vy[mask]).mean())
    dx=(x[1:]-x[:-1]).float(); dy=(y[1:]-y[:-1]).float()
    delta_ratio=float(dx.square().mean().sqrt()/(dy.square().mean().sqrt()+1e-12))
    n=min(x.shape[0],y.shape[0])
    cos_trunc=float(torch.nn.functional.cosine_similarity(x[:n],y[:n],dim=-1).mean())
    xi=torch.nn.functional.interpolate(x.T.unsqueeze(0),size=y.shape[0],mode="linear",align_corners=False).squeeze(0).T
    cos_interp=float(torch.nn.functional.cosine_similarity(xi,y,dim=-1).mean())
    mse_interp=float((xi-y).square().mean())
    return {"frames":int(x.shape[0]),"true_frames":int(y.shape[0]),"duration_ratio":float(x.shape[0]/y.shape[0]),
            "rank_x":int(torch.linalg.matrix_rank(xc.float())),"rank_y":int(torch.linalg.matrix_rank(yc.float())),
            "pr_x":pr(ex),"pr_y":pr(ey),"rank95_x":r95(ex),"rank95_y":r95(ey),
            "var_ratio":var_ratio,"delta_ratio":delta_ratio,"cos_trunc":cos_trunc,"cos_interp":cos_interp,"mse_interp":mse_interp}

device=torch.device("cuda")
hub=LayerEncoder(load_hubert(ROOT/"模型/chinese-hubert-base-fce03754",device),12)
old_model,old_vocab,old_state,old_cache=load_text(ROOT/"实验/按字生成-T22-001/direct/text-06000.pt",ROOT/"实验/按字对齐-T22-7f3aC9-provenance/aligned-v2-provenance.pt",device)
new_model,new_vocab,new_state,new_cache=load_text(ROOT/"实验/新二续练-T23-001/coverage-expanded/text-06000.pt",ROOT/"实验/新二续练-T23-001/扩量覆盖数据-001/expanded.pt",device)
print("output_weight_rank",int(torch.linalg.matrix_rank(new_model.output.weight.detach().float())),"output_shape",tuple(new_model.output.weight.shape))
rows=[json.loads(l) for l in (ROOT/"实验/整句续练对照-001/cases.jsonl").read_text().splitlines() if l.strip()]
out=[]
for i,r in enumerate(rows,1):
    wav16,_=load_clean_waveforms(Path(r["audio"]))
    with torch.inference_mode():
        true,lens=hub(wav16.unsqueeze(0).to(device),torch.tensor([wav16.numel()],device=device))
        true=true[0,:int(lens)].float()
        s=chars(r["text"])
        def gen(model,vocab):
            ids=vocab.encode(s); t=torch.tensor([ids],device=device)
            f,n,hit,durs,bor=model.generate(t,torch.tensor([len(ids)],device=device),"direct",cap=640)
            return f[0,:int(n)].float(),int(n),bool(hit)
        c,cn,ch=gen(old_model,old_vocab); d,dn,dh=gen(new_model,new_vocab)
    sc=stats(c,true); sd=stats(d,true)
    out.append({"case":i,"text":r["text"],"C":sc,"D":sd,"C_hit":ch,"D_hit":dh})
    print(json.dumps({"case":i,"C":sc,"D":sd},ensure_ascii=False))
Path("/work/diag_features.json").write_text(json.dumps(out,ensure_ascii=False,indent=2))
