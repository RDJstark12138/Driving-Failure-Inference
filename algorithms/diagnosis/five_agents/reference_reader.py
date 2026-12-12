"""Read a verified case store locally or over SSH. No writes on the data host."""
from concurrent.futures import ThreadPoolExecutor
from .observations import signature
import base64,gzip,hashlib,json,sys
from pathlib import Path

def native_frames(record,q):
    replay=record['replay']; start=q['evaluation_scope']['boundary_frame']
    dt=replay['dt']
    for i in range(start,replay['length']):
        actors=[dict(id=a['id'],ego=a['is_ego'],kind=a['type'],x=a['positions'][i][0],y=a['positions'][i][1],
                     heading=a['headings'][i],width=a['width'],length=a['length'])
                for a in replay['actors'] if a['valid'][i]]
        yield dict(state_index=i,time_s=round((i-start)*dt,6),actors=actors)

def access(query):
    base=Path(query['reports'])
    dirs={p.name:p for p in base.glob('*/*') if p.is_dir()}
    def read(pair):
        case,scene=pair
        if any(Path(x).name!=x for x in pair):raise ValueError('invalid ID')
        if case not in dirs:return None
        path=dirs[case]/scene/'evaluation.json'
        if not path.is_file():return None
        q=json.loads(path.read_bytes())
        prov=q['provenance']
        if (prov['case_id'],prov['scene_id'])!=(case,scene) or q['protocol_id']!=query['protocol']:raise ValueError(str(path))
        buf=Path(prov['replay']).read_bytes()
        if hashlib.sha256(buf).hexdigest()!=prov['replay_sha256']:raise ValueError('invalid replay '+str(path))
        r=json.loads(gzip.decompress(buf))
        if r['replay']['scene_id']!=scene or r['replay']['case_id']!=case:raise ValueError('wrong replay')
        if query['mode']=='replays':
            return [case,scene,dict(frames=list(native_frames(r,q)),sha=prov['replay_sha256'],report=str(path),dt=r['replay']['dt'])]
        first=q['collision_audit'].get('native_first_stamp_s')
        return [case,scene,dict(**signature(q,native_frames(r,q),first,0),sha=prov['replay_sha256'])]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results=[v for v in pool.map(read,query['pairs']) if v]
    return base64.b64encode(gzip.compress(json.dumps(results,separators=(',',':')).encode())).decode()
