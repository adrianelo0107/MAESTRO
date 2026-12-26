"""Joint universe-dependent rank and return-distribution training with actual and placebo market states."""
import copy
import json
import math
import sys
import numpy as np
import torch
from scipy.stats import rankdata
from op_data import OpponentData,HERE,CFG,period,vintage,digest,teacher_path
from ranklaw import RankLaw
from train import save
GRID=np.array([0,.25,.5,1.])
def net(w,s,dev):
    return RankLaw(torch.load(HERE/f"init/{vintage(w)}/{s}/ridge.pt",weights_only=True)).to(dev)

@torch.inference_mode()
def forecast(model,ds,days,arm):
    model.eval()
    for j in range(0,len(days),3):
        chosen=days[j:j+3];b=ds.batch_op(chosen)
        a,p,ind,q,_=model.visible(b,arm)
        output=torch.cat([a,p,ind,q],-1).cpu().numpy()
        for k,d in enumerate(chosen):
            yield d,output[k,:ds.off[d+1]-ds.off[d]]

def valid(model,ds,days,arm):
    scores=[]
    for d,v in forecast(model,ds,days,arm):
        a,b=ds.off[d:d+2];y=ds.real[a:b,0];known=np.isfinite(y);daily=[]
        for k,m in enumerate((known,known&ds.mem[a:b])):
            v0=v[m,k:k+1];sc=v0+(v[m,k+2:k+3]-v0)*GRID
            rr=rankdata(np.column_stack([y[m],sc]),axis=0);daily.append(np.corrcoef(rr,rowvar=False)[0,1:])
        scores.append(daily)
    return np.mean(scores,axis=0)

def fit(w,s,arm,smoke):
    f=HERE/f"fits/{w}/{arm}/{s}"
    ident={k:digest(HERE/k) for k in ("protocol.json","op_data.py","filter.py","ranklaw.py","fit_op.py")}
    ident.update(teacher=digest(teacher_path(w,s)),ridge=digest(HERE/f"init/{w}/{s}/ridge.pt"))
    if not smoke and (f/"lock.json").exists():
        assert json.loads((f/"lock.json").read_text())["source"]==ident
        return
    torch.manual_seed(s);ds=OpponentData(w,s,labels=True);main=net(w,s,ds.device)
    tr=period(ds.dates,*CFG["windows"][w]["train"]);year=CFG["windows"][w]["valid"];va=period(ds.dates,year,year)
    if smoke:
        b=ds.batch_op(tr[41:44],np.random.default_rng(5),True)
        for k in CFG["arms"]:
            main.zero_grad();l=main.loss(b,k);l.backward()
            assert torch.isfinite(l) and all(v.grad.isfinite().all() for v in main.parameters() if v.grad is not None)
        with torch.no_grad():
            obs={k:v for k,v in b.items() if k not in ("y","yc","ret","z")}
            _,p,_,q,lp=main.visible(obs,arm);torch.testing.assert_close(lp.exp().sum(-1),torch.ones_like(lp[:,:,:,0]))
            torch.testing.assert_close(p,main.visible(b,arm)[1],atol=0,rtol=0)
            cpu=copy.deepcopy(main).cpu()
            torch.testing.assert_close(p.cpu(),cpu.visible({k:v.cpu() for k,v in obs.items()},arm)[1],atol=3e-4,rtol=1e-3)
            # Concentrating all probability on one return yields exactly half a win in either universe.
            fixed=torch.zeros_like(lp);fixed[:,:,:,5]=1
            score=main.score(fixed,b["pi"],torch.stack([b["w"],b["w"]*b["mem"]],-1),True)
            assert score.abs().max()<1e-4
        print(w,"full model CPU/CUDA, no future inputs, probability, tied return and gradient checks pass",flush=True);return
    f.mkdir(exist_ok=True,parents=True)
    ema=copy.deepcopy(main).requires_grad_(False);opt=torch.optim.AdamW(main.parameters(),lr=.00045,weight_decay=.008)
    perm=np.arange(len(ds.dates));pr=np.random.default_rng([s,8102])
    years=ds.dates[tr].astype("datetime64[Y]")
    for yr in np.unique(years):
        g=tr[years==yr];perm[g]=pr.permutation(g)
    hist=[];best=None;last=f/"latest.pt"
    if last.exists():
        st=torch.load(last,map_location=ds.device,weights_only=False);assert st["source"]==ident
        main.load_state_dict(st["net"]);ema.load_state_dict(st["ema"]);opt.load_state_dict(st["opt"]);hist,best=st["hist"],st["best"]
    for ep in range(len(hist),12):
        main.train();rng=np.random.default_rng([s,241,ep]);order=rng.permutation(tr);total=0.
        opt.param_groups[0]["lr"]=.00006+.00039*(1+math.cos(ep*math.pi/11))/2
        for j in range(0,len(tr),8):
            sel=order[j:j+8];b=ds.batch_op(sel,rng,True,perm if arm=="permuted" else None)
            opt.zero_grad(set_to_none=True);loss=main.loss(b,arm);loss.backward()
            torch.nn.utils.clip_grad_norm_(main.parameters(),1.);opt.step()
            with torch.no_grad():torch._foreach_lerp_(list(ema.parameters()),list(main.parameters()),.006)
            total+=float(loss.detach())*len(sel)
        sc=valid(ema,ds,va,arm);choice=.7*sc[0]+.3*sc[1];ix=int(choice.argmax())
        assert np.isfinite(choice).all() and np.isfinite(total)
        row=dict(epoch=ep+1,scale=float(GRID[ix]),validation=float(choice[ix]),all=sc[0].tolist(),large=sc[1].tolist(),loss=total/len(tr))
        hist.append(row)
        if best is None or row["validation"]>best["validation"]:
            best=row;save(f/"best.pt",ema.state_dict())
        save(last,dict(source=ident,net=main.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),hist=hist,best=best))
        print(w,s,arm,ep+1,row["scale"],sc[:,ix].tolist(),flush=True)
    (f/"history.json").write_text(json.dumps(hist))
    (f/"lock.json").write_text(json.dumps(dict(source=ident,weights=digest(f/"best.pt"),best=best,last_train_exit=str(ds.dates[tr[-1]+2]),
        last_valid_exit=str(ds.dates[va[-1]+2])),indent=2))
if __name__=="__main__":
    torch.set_num_threads(1);fit(sys.argv[1],int(sys.argv[2]),sys.argv[3],len(sys.argv)>4)
