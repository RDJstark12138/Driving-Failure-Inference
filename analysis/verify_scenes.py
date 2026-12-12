"""Check the original native files in the maintainer's archive without loading pickle."""
from .records import T,read
import hashlib,io,sys,zipfile
def verify(path):
    with zipfile.ZipFile(path) as outer:
        inner=outer.read('TJ-iCity/reference/TJ-iCity.zip')
    seen=set()
    with zipfile.ZipFile(io.BytesIO(inner)) as z:
        for r in read(T/'scene_manifest.csv'):
            name='reference/'+r['scene_id']+'/'+r['file']
            if name in seen or hashlib.sha256(z.read(name)).hexdigest()!=r['sha256']:
                raise ValueError(name)
            seen.add(name)
    assert len(seen)==1500
    print('TJ-iCity: all 1,500 files verified for 500 scenarios')
if __name__=='__main__':verify(sys.argv[1])
