"""Replay one existing TJ-iCity arm using just-in-time feedback from saved measurements."""
from .records import *
from autodiagnose.recommendation.sequential_testing import run_arm
from tempfile import TemporaryDirectory
import argparse

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',choices=methods,default='svd')
    p.add_argument('--experiment',choices=list(names),default='E015')
    p.add_argument('--objective',default='no_ego_at_fault_collisions')
    p.add_argument('--device',default='cpu')
    a=p.parse_args()
    t=TJ()
    e,q,m=a.experiment,a.objective,a.method
    expected=t.paths[e,q,m]
    selected=[]
    def reveal(i):
        assert i==expected[len(selected):len(selected)+len(i)],'Order diverged, stopping before feedback'
        selected.extend(i)
        return t.y[e][i]
    checkpoints={k:PRIVATE/'weights'/'tabpfn'/('tabpfn-v2-'+k+'-v2_default.ckpt') for k in ['classifier','regressor']}
    with TemporaryDirectory() as temp:
        records=run_arm(t.H,method=m,oracle=reveal,output=Path(temp)/'arm',protocol='budget100',
                        case_ids=t.cases,scene_ids=t.ids,metrics=t.metrics,objective=q,checkpoints=checkpoints,device=a.device)
        assert selected==expected
        if m!='random':
            with np.load(T/(e+'_predictions.npz')) as z:
                for i,r in enumerate(records[1:]):
                    np.testing.assert_allclose(r['prediction'],z[q+'__'+m][i],rtol=1e-5,atol=1e-6)
    print(e,m,q,'matched all 100 selections')
if __name__=='__main__':main()
