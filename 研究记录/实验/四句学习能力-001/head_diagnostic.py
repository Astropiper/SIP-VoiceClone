"""Diagnostic closed-form output-head fit, never a replacement model."""
import argparse
from pathlib import Path

from common import previous, private_dir, read_json, torch, write_json
from fit_four import INDICES, load_inputs


@torch.inference_mode()
def main(work):
    work=private_dir(work)
    ended=read_json(work/'result.json')
    assert ended['exit']['status']=='completed' and not ended['exit']['gate']
    step=ended['nodes'][-1]['step']
    cfg,vocab,net,opt,allocation=load_inputs()
    path=work/f'text-{step:05}.pt'
    from common import c
    assert c.file_sha256(path)==read_json(path.with_suffix('.json'))['sha256']
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state'],strict=True)
    net.eval()
    matrices=[]; targets=[]; actual=[]; groups=[]
    captured=[]
    handle=net.output.register_forward_pre_hook(lambda module,args: captured.append(args[0].detach()))
    try:
        for i in INDICES:
            ids,feat=cfg['rows'][i]
            h,proto,_=net.encode(ids[None],torch.tensor([len(ids)]))
            pred,n=net.render_frames(h,proto,torch.tensor([allocation[i]]),len(feat))
            assert int(n)==len(feat)
            x=captured.pop()[0]
            pos=torch.repeat_interleave(torch.arange(len(ids)),torch.tensor(allocation[i]))
            a=torch.cat([h[0,pos],x,torch.ones(len(x),1)],dim=1).double()
            target=((feat.float()-net.center)/net.scale).double()
            matrices.append(a); targets.append(target); actual.append(pred[0].double()); groups.append(pos)
    finally:
        handle.remove()
    design=torch.cat(matrices); target=torch.cat(targets)
    solution=torch.linalg.lstsq(design,target,rcond=1e-8,driver='gelsd')
    estimate=design@solution.solution
    centered=[]; residual=[]; actual_delta=[]
    for a,y,p,g in zip(matrices,targets,actual,groups,strict=True):
        ac=a[:,128:256].clone(); yc=y.clone(); pc=p.clone()
        for token in g.unique():
            m=g==token; ac[m]-=ac[m].mean(0); yc[m]-=yc[m].mean(0); pc[m]-=pc[m].mean(0)
        centered.append(ac); residual.append(yc); actual_delta.append(pc)
    dx=torch.cat(centered); dy=torch.cat(residual); dp=torch.cat(actual_delta)
    residual_solution=torch.linalg.lstsq(dx,dy,rcond=1e-8,driver='gelsd')
    fitted_res=dx@residual_solution.solution
    variance=(target-target.mean()).square().sum(); resvar=dy.square().sum()
    answer={'step':step,'checkpoint':c.file_sha256(path),'examples':len(target),
          'joint_columns':design.size(1),'joint_rank':int(solution.rank),
          'actual_r2':1-float((torch.cat(actual)-target).square().sum()/variance),
          'best_joint_r2':1-float((estimate-target).square().sum()/variance),
          'residual_rank':int(residual_solution.rank),
          'actual_residual_r2':1-float((dp-dy).square().sum()/resvar),
          'best_output_residual_r2':1-float((fitted_res-dy).square().sum()/resvar),
          'actual_residual_ratio':float(dp.norm()/dy.norm()),'best_output_residual_ratio':float(fitted_res.norm()/dy.norm()),
          'diagnostic_only':True,'fit_on_same_four_sentences':True,'rcond':1e-8}
    write_json(work/'head-diagnostic.json',answer)
    print(answer,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('work',type=Path)
    main(p.parse_args().work)
