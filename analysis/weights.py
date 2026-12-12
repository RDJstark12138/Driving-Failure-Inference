"""Validate file identities, base tensors and strict SAE loading without training."""
from .records import T,PRIVATE,read
from autodiagnose.models.sae.model import TopKSAE
import torch,hashlib

def check():
    seen={}
    rows=read(T/'model_manifest.csv')
    for r in rows:
        for k in ['base','dictionary']:
            f=PRIVATE/r[k]
            if f not in seen:
                digest=hashlib.sha256(f.read_bytes()).hexdigest()
                if digest!=r[k+'_sha256']:raise ValueError(f)
                data=torch.load(f,map_location='cpu',weights_only=True)
                state=data.get('state_dict',data)
                weights=[v for v in state.values() if torch.is_tensor(v)]
                assert weights and all(torch.isfinite(v).all() for v in weights)
                if k=='dictionary':
                    model=TopKSAE(**data['architecture'])
                    model.load_state_dict(state,strict=True)
                    seen[f]=(digest,model)
                else:
                    print(r['family'],len(weights),'finite base tensors')
                    seen[f]=(digest,None)
            assert seen[f][0]==r[k+'_sha256']
        model=seen[PRIVATE/r['dictionary']][1]
        assert model.dim=={'pluto':128,'carl':256}[r['family']]
        assert 0<=int(r['feature'])<model.width and float(r['attenuation'])==0
    from autodiagnose.recommendation.sequential_testing import CHECKPOINTS
    from autodiagnose.models import target_profiles
    extra={'driverl/checkpoint_2400.pt':target_profiles()['driverl_2400_east500']['checkpoint_sha256']}
    extra.update({f'tabpfn/tabpfn-v2-{k}-v2_default.ckpt':h for k,h in CHECKPOINTS.items()})
    for name,h in extra.items():
        path=PRIVATE/'weights'/name
        if path.exists():
            assert hashlib.sha256(path.read_bytes()).hexdigest()==h
            print(name,'digest matched')
    assert len(rows)==40
    print('Validated',len(rows),'intervention recipes;',len(seen)-2,'strict SAE loads. No planner instantiated.')
if __name__=='__main__':check()
