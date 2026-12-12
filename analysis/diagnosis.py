"""Offline replay of the measured inputs and saved role outputs, without API access."""
import gzip
from .records import AG,T,read,json,TJ
from autodiagnose.quality import report_values
from autodiagnose.diagnosis.five_agents.measurements import select,rank
from autodiagnose.diagnosis.five_agents.observations import signature
from autodiagnose.diagnosis.five_agents.runtime import role_issues

def verify():
    t=TJ()
    d=json.loads((AG/'evidence.json').read_text())
    target=d['scenes']
    players=json.load(gzip.open(T/'collision_replays.json.gz'))
    measures=json.load(gzip.open(T/'contact_measurements.json.gz'))
    assert set(target)==set(players)==set(measures)
    for s,player in players.items():
        q=measures[s]
        obs=signature(q,player['frames'],player['events']['collision']['time_s'],q['offset_s'])
        # Recorded total scores are in points. Use the same conversion as the feedback importer.
        obs["scores"]["driving_quality_score"]=report_values(q)[0]
        for k,v in obs.items():
            assert v==target[s][k],(s,k)
    log=read(AG/'dispatch.csv')
    for role in ['supervisor','scene','behavior','case','review']:
        ans=json.loads((AG/(role+'.json')).read_text())
        last=[r for r in log if r['role']==role][-1]
        assert ans==json.loads((AG/last['answer']).read_text())
        assert not role_issues(role,ans,d)
    assert ans['verdict']=='approve'
    references={c:{} for c in t.cases}
    for c,s,r in json.load(gzip.open(AG/'reference_features.json.gz')):
        references[c][s]=r
    assert all(set(x)==set(target) for x in references.values())
    rankings=json.loads((AG/'rankings.json').read_text())
    display={r['case']:r['display'] for a in rankings.values() for r in a}
    meta=dict(case_ids=t.cases,scene_ids=t.ids,metrics=t.metrics,display_names=display)
    findings,audit=select(target)
    assert audit==d['screening']
    assert set(rankings)=={f['key'] for f in findings}
    for f in findings:
        assert rank(f,target,references,meta,t.H)==rankings[f['key']]
    clips=json.load(gzip.open(AG/'matched_replays.json.gz'))
    assert sorted((c['finding'],c['owner'],c['scene_id']) for c in clips)==sorted(
        (k,r['case'],r['example']) for k,rr in rankings.items() for r in rr[:3])
    print(len(target),'signatures,',len(findings),'rankings,',len(clips),'case clips,',len(log),'archived handoffs. Review approved.')
if __name__=='__main__':verify()
