"""One independent estimator; same features, labels, seed, ensemble and chunking."""
import gc,time,importlib.metadata
import numpy as np
from nuplan_transfer.calibration import calibrated,historical_mean
from nuplan_transfer.methods.tabpfn.predictor import feature_table,_load_tabpfn
from .ranking import METRICS

def predict(cube,seen,observed,objective,variant,checkpoints):
    import torch
    t=time.monotonic();j=METRICS.index(objective)
    features=feature_table(cube,'full');means=historical_mean(cube)
    assert features.shape==(9599,300)
    valid=np.isfinite(observed[:,j]);labels=observed[valid,j]
    expected='2.2.1' if variant=='tabpfn_v2' else '10.3.0'
    assert importlib.metadata.version('tabpfn')==expected
    fallback=len(labels)<2 or len(np.unique(labels))<2
    out=means.copy()
    info=dict(objective=objective,variant=variant,package=expected,feature_count=300,probe_count=len(seen),valid_probe_count=int(valid.sum()),used_fallback=fallback,query_truth_used=False,n_estimators=4,random_state=20260930,other_prediction_columns='historical_prior_not_model_predictions')
    if fallback:
        out[:,j]=calibrated(means,seen,observed,ridge=4.,expected_count=None)[:,j]
    else:
        if variant=='tabpfn_v2':
            classifier,regressor,_=_load_tabpfn('2.2.1')
            model=(regressor if j==0 else classifier)(device='cuda:0',n_estimators=4,random_state=20260930,model_path=checkpoints['regressor' if j==0 else 'classifier'],n_jobs=1)
            chunk=512
        elif variant=='tabpfn_v35':
            from tabpfn import TabPFNClassifier,TabPFNRegressor
            model=(TabPFNRegressor if j==0 else TabPFNClassifier)(device='cuda:0',n_estimators=4,auto_scale_n_estimators=False,random_state=20260930,model_path=checkpoints['latest'],n_preprocessing_jobs=1,fit_mode='fit_with_cache')
            chunk=256
        else:raise ValueError(variant)
        try:
            model.fit(features[seen][valid],labels if j==0 else labels.astype(int))
            if j:
                pos=np.flatnonzero(np.asarray(model.classes_)==1);assert len(pos)==1
            for start in range(0,len(features),chunk):
                x=features[start:start+chunk]
                y=np.asarray(model.predict(x) if j==0 else model.predict_proba(x)[:,pos[0]],dtype=float)
                assert y.shape==(len(x),) and np.isfinite(y).all()
                out[start:start+len(x),j]=np.clip(y,0.,1.)
        finally:
            del model;gc.collect();torch.cuda.empty_cache()
        info['chunk_size']=chunk
    info['elapsed_seconds']=time.monotonic()-t
    print('objective_prediction',variant,objective,len(seen),round(info['elapsed_seconds'],2),flush=True)
    return out,[info]
