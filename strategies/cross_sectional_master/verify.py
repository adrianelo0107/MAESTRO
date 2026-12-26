"""Validate archive schema, seed fusion and frozen historical replay."""
import pandas as pd,numpy as np
from pathlib import Path
from signals import target_weights,ranking
from infer import predict_batch
B=Path(__file__).resolve().parent
r=B/'results'
a=pd.read_parquet(r/'signals_master.parquet')
assert len(a)==134460 and a.date.nunique()==449
assert a.date.min()=='2025-01-02' and a.date.max()=='2026-11-11'
assert not a.duplicated(['date','ticker']).any()
assert a.score.between(0,1).all()
for seed in range(5):
 s=pd.read_parquet(r/f'signals_seed_{seed}.parquet')
 assert len(s)==len(a) and not s.duplicated(['date','ticker']).any()
 s['rank_score']=s.groupby('date').score.rank(pct=True)
 if seed==0: z=s[['date','ticker','rank_score']].copy()
 else:
  z=z.merge(s[['date','ticker','rank_score']],on=['date','ticker'],validate='one_to_one')
  z['rank_score']=z.pop('rank_score_x')+z.pop('rank_score_y')
z['rank_score']/=5
check=a.merge(z,on=['date','ticker'],validate='one_to_one')
assert len(check)==len(a) and np.allclose(check.score,check.rank_score,atol=1e-12,rtol=0)
d='2026-11-11'
pred=predict_batch(B/'examples'/f'batch_{d}.npz')
arch=a[a.date==d]
pair=pred.merge(arch,on=['date','ticker'],suffixes=('_new','_archive'),validate='one_to_one')
assert len(pair)==len(pred)==len(arch)
error=float((pair.score_new-pair.score_archive).abs().max())
assert error<.005, error
top30=len(set(pred.head(30).ticker)&set(ranking(d)[:30]))
assert top30>=29,top30
assert abs(sum(target_weights(d).values())-1)<1e-10
print(f'Archive: {len(a)} rows, {a.date.nunique()} days; historical replay: {len(pair)} stocks, max score difference {error:.3g}, Top30 overlap {top30}/30.')
