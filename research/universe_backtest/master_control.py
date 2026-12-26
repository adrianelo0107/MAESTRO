from pathlib import Path
import sys,json
import pandas as pd, numpy as np, torch
sys.path.insert(0,'model')
from infer import normalize
from master import MASTER
q=Path.home()/'quant_shared/data/qlib/cn_data'
stocks=pd.read_csv(q/'instruments/all.txt',sep='\t',names=['s','start','end'])
codes=sorted(stocks.loc[(stocks.start<='2026-11-11')&(stocks.end>='2023-12-15')&stocks.s.str.fullmatch(r'SH6[0-9]{5}|SZ(?:00|30)[0-9]{4}'),'s'].unique())
ref=np.load('example.npz')
ids=pd.Index(codes).get_indexer(ref['tickers']); assert (ids>=0).all()
sc=pd.read_csv('model/artifacts/stock158_scaler.csv',index_col=0)
mc=pd.read_csv('model/artifacts/market63_scaler.csv',index_col=0)
date=pd.Index((q/'calendars/day.txt').read_text().splitlines()); di=date.get_loc('2026-11-11')
market=[]
for symbol in ('sh000300','sh000905','sh000906'):
 v=[]
 for f in ('close','amount'):
  arr=np.fromfile(q/'features'/symbol/(f+'.day.bin'),'<f4')
  v.append(pd.Series(arr[di-int(arr[0])-90:di-int(arr[0])+2]).astype(float))
 ret=v[0].pct_change();amt=v[1]
 market.append(ret)
 for n in (5,10,20,30,60):
  market.extend([ret.rolling(n).mean(),ret.rolling(n).std(),amt.rolling(n).mean()/amt,amt.rolling(n).std()/amt])
mr=normalize(pd.concat(market,axis=1).tail(8).to_numpy(),mc['median'].values,mc['scale'].values)
cube=np.load('complete/features.npy',mmap_mode='r')[-8:,ids].transpose(1,0,2)
rstock=normalize(ref['stock'],sc['median'].values,sc['scale'].values)
rmarket=normalize(ref['market'],mc['median'].values,mc['scale'].values)
def tensor(s,m):return torch.tensor(np.concatenate([s,np.broadcast_to(m[None],(len(s),8,63))],axis=2),device='cuda')
scores=[[],[]];xs=[tensor(cube,mr),tensor(rstock,rmarket)]
with torch.inference_mode():
 for seed in range(5):
  model=MASTER(158,256,4,2,.5,.5,158,221,5)
  model.load_state_dict(torch.load(f'model/artifacts/master_seed_{seed}.pt',map_location='cpu',weights_only=True))
  model.cuda().eval()
  for col,x in enumerate(xs):scores[col].append(pd.Series(model(x).cpu().numpy()).rank(pct=True))
a,b=[pd.concat(x,axis=1).mean(axis=1) for x in scores]
result=dict(stock_scaled_median_abs=float(np.median(np.abs(cube-rstock))),market_scaled_median_abs=float(np.median(np.abs(mr-rmarket))),score_rank_corr=float(a.rank().corr(b.rank())),top30_overlap=len(set(a.nlargest(30).index)&set(b.nlargest(30).index)))
print(result); Path('control.json').write_text(json.dumps(result))

