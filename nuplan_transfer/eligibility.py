"""Input check for trusted, preconverted nuPlan scenarios. Verify the digest before loading."""
import json,pickle,hashlib
from pathlib import Path

import numpy as np

def inspect(pair):
 i,row=pair
 p=Path(row['path']);b=p.read_bytes();
 if hashlib.sha256(b).hexdigest()!=row['sha256']: raise ValueError('Digest mismatch')
 d=pickle.loads(b);s=d['tracks'][str(d['metadata']['sdc_id'])]['state'];v=np.asarray(s['valid']).reshape(-1)
 good=bool(len(v)>=23 and v[:23].all() and np.isfinite(np.asarray(s['position'])[:23,:2]).all())
 return dict(index=i,scene_id=row['scenario_id'],source_sha256=row['sha256'],valid_history_and_transition=good,length=len(v))
