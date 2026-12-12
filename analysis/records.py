"""Shared readers. Rollouts are read in recorded order, never sorted by truth."""
from pathlib import Path
import csv, json, os
import numpy as np
from collections import defaultdict
from autodiagnose.recommendation.sequential_testing import selection_plan
ROOT = Path(__file__).resolve().parents[1]
cfg = json.loads(Path(os.environ.get('NC_CONFIG',ROOT/'configs/release.json')).read_text())
def path(key):
    return (ROOT / os.environ.get('NC_'+key.upper(), cfg[key])).resolve()
DATA,OUT,PRIVATE = map(path,['data_root','output','private_root'])
T,NU,AG = DATA/'tjicity',DATA/'nuplan',DATA/'diagnosis'
def read(file):
    with file.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def dump(file,rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    if not keys: raise ValueError(file)
    file.parent.mkdir(parents=True,exist_ok=True)
    with file.open('w',newline='',encoding='utf-8') as f:
        w = csv.DictWriter(f,keys)
        w.writeheader()
        w.writerows(rows)
def value(x):
    return float(x) if x else np.nan
def failure(v,q):
    return np.isfinite(v) & ((v < cfg['thresholds'][q]) if q in cfg['thresholds'] else (v==0))
def pct(x,n):
    return float(x)*100/n if n else None
names = cfg['targets']
methods = ('tabpfn','svd','random')
pretty = dict(tabpfn='TabPFN',svd='SVD',random='Random',tabpfn35='TabPFN-3.5',historical='Historical propensity',frozen='Frozen ranking')
B = [cfg['initial'] + i*cfg['batch'] for i in range(cfg['rounds']+1)]
class TJ:
    def __init__(self):
        with np.load(T/'reference.npz',allow_pickle=False) as z:
            self.H=z['case_cube']
            self.ids=z['scene_ids'].tolist()
            self.cases=z['case_ids'].tolist()
            self.metrics=z['metrics'].tolist()
        assert self.H.shape==(40,500,9) and len(set(self.ids))==cfg['pool']
        self.idx={s:i for i,s in enumerate(self.ids)}
        self.start=selection_plan(self.H)['indices']
        self.paths=defaultdict(list)
        for r in read(T/'paths.csv'):
            p=self.paths[r['experiment'],r['objective'],r['method']]
            b=int(r['batch'])
            assert len(p)==(B[b-1] if b else 0)+int(r['position'])-1
            p.append(self.idx[r['scene_id']])
        assert len(self.paths)==81
        for p in self.paths.values():
            assert len(p)==len(set(p))==B[-1] and p[:B[0]]==self.start
        perm=np.random.default_rng(20261020).permutation(np.setdiff1d(np.arange(len(self.ids)),self.start))
        for e in names:
            with np.load(T/(e+'_predictions.npz'),allow_pickle=False) as pred:
                for q in self.metrics:
                    assert self.paths[e,q,'random']==self.start+list(perm[:80])
                    for m in methods[:2]:
                        p=self.paths[e,q,m]
                        for k,b in enumerate(B[:-1]):
                            priority=1-pred[q+'__'+m][k]
                            chosen=sorted(set(range(500))-set(p[:b]),key=lambda i:(-priority[i],i))[:8]
                            assert chosen==p[b:b+8],(e,q,m,k)
        self.truth={}
        for r in read(T/'scores.csv'):
            key=(r['experiment'],r['scene_id'])
            assert key not in self.truth
            self.truth[key]=[value(r[q]) for q in self.metrics]
        assert len(self.truth)==1500
        self.y={e:np.array([self.truth[e,s] for s in self.ids]) for e in names}
        from evaluation.aggregation import aggregate
        for x in (self.H.reshape(-1,9),*self.y.values()):
            points=[aggregate({q:float(v) if np.isfinite(v) else None for q,v in zip(self.metrics,row)}) for row in x]
            recomputed=np.asarray(points,dtype=float)/100
            np.testing.assert_allclose(recomputed,x[:,0],rtol=1e-10,atol=1e-12,equal_nan=True)
    def result(self,e,q,m,b,indices=None):
        a=self.y[e][:,self.metrics.index(q)]
        take=(self.paths[e,q,m] if indices is None else indices)[:b]
        valid=np.isfinite(a)
        fail=failure(a,q)
        return dict(target=names[e],objective=q,method=pretty[m],tests=b,pool_tested_pct=pct(b,len(a)),
                    valid_tests=int(valid[take].sum()),failures=int(fail[take].sum()),
                    valid_pool=int(valid.sum()),pool_failures=int(fail.sum()),coverage_pct=pct(fail[take].sum(),fail.sum()))
