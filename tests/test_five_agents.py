"""Exercise real role handoffs/repair gates with a deterministic API double."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest
from unittest.mock import patch

from autodiagnose.diagnosis.five_agents.runtime import Investigation,dump,role_issues
from autodiagnose.diagnosis.five_agents import evidence
from autodiagnose.workbench.five_agent_jobs import FiveAgentJobs

class Item(SimpleNamespace):
    def model_dump(self,**kwargs):return vars(self)

class Client:
    def __init__(self):self.counts={};self.responses=self;self.review=0
    def create(self,**kw):
        role=kw['text']['format']['name'].removeprefix('five_agent_')
        n=self.counts.get(role,0);self.counts[role]=n+1
        def call(name,args):return SimpleNamespace(id=str(sum(self.counts.values())),usage=None,output=[Item(type='function_call',name=name,arguments=json.dumps(args),call_id=role+str(n))],output_text='')
        if role=='supervisor':
            order=['scene','behavior','case','review','behavior','review']
            if n<len(order):return call('delegate',{'role':order[n],'task':'核查并修改实际交付'})
            answer=dict(overall_assessment='整体表现',strengths=['保留能力'],priorities=['核验问题'],investigation_summary='实际委派和返工',mechanism_scope='本次范围')
        elif role=='scene':answer=dict(summary='场景交互',comparisons=[],successful_conditions=[],questions=[])
        elif role=='behavior':
            answer=dict(summary='总体描述',cross_scene_interpretation='同场结果不相加',findings=[dict(finding_id='comfort',title='多类任务中加减速不平顺',plain_summary='主车在多类交通条件中行驶时，加减速不够平顺，部分完成路线的场景也出现此问题。',condition='当前实测',interaction='周边交通',response='加减速不平顺',outcome='舒适性未通过',n=10,failures=4 if n==0 else 3,supporting_scenes=['s0'],contrasting_scenes=['s3'],assessment='真实计数证据',mechanism='仅观测表现')])
        elif role=='case':answer=dict(summary='无合格病例',matches=[dict(finding_id='comfort',comparison='本项无合格历史回放，不填补参照。')])
        else:
            self.review+=1
            answer=dict(verdict='revise' if self.review==1 else 'approve',checks=['已重读'],corrections=['请修改行为说明'] if self.review==1 else [],interpretation_boundary='本组实测')
        return SimpleNamespace(id=str(sum(self.counts.values())),usage=None,output=[],output_text=json.dumps(answer))

class FiveAgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        f=dict(key='comfort',title='舒适性',group='全部',n=10,bad=3,overall=[3,10],ids=['s'+str(i) for i in range(10)],supporting_scene_ids=['s0','s1','s2'],same_condition_non_anomalous_ids=['s'+str(i) for i in range(3,10)],eligible_cases=0,case_matches=[],ranking_tie_count=0,case_matching_execution='同组')
        dump(self.root/'evidence.json',dict(scope={},overall={},groups={},findings={'comfort':f},scenes={}))
    def test_real_handoffs_invalid_output_repair_and_review_loop(self):
        client=Client();Investigation(self.root,client).run()
        self.assertEqual(json.loads((self.root/'review.json').read_text())['verdict'],'approve')
        tasks=[json.loads(x) for x in (self.root/'dispatch.jsonl').read_text().splitlines()]
        self.assertEqual([t['role'] for t in tasks],['scene','behavior','case','review','behavior','review','supervisor'])
        events=[json.loads(x) for x in (self.root/'events.jsonl').read_text().splitlines()]
        self.assertTrue(any(e['kind']=='output_rejected' for e in events))
        self.assertEqual(client.review,2)
    def test_every_specialist_has_computed_checks_and_case_coverage_is_required(self):
        client=Client();engine=Investigation(self.root,client);engine.run()
        for role in ('scene','behavior','case'):
            output=engine.invoke('review','read_task_output',{'role':role})
            self.assertEqual(output['_program_checks'],[])
            self.assertEqual(output['_narrative_checks'],[])
        self.assertTrue(role_issues('case',dict(summary='病例',matches=[]),evidence.snapshot()))
    def test_cancel_prevents_api_request(self):
        (self.root/'cancel.request').write_text('stop');client=Client()
        with self.assertRaises(Exception):Investigation(self.root,client).run()
        self.assertEqual(client.counts,{})
    def test_artifact_traversal_and_symlink_are_rejected(self):
        jobs=FiveAgentJobs(SimpleNamespace(root=self.root,identity=lambda k:k))
        folder=jobs.folder('a'*32);folder.mkdir(parents=True);secret=self.root/'private.json';secret.write_text('secret')
        (folder/'jump.json').symlink_to(secret)
        for path in ('../../private.json','jump.json'):
            with self.assertRaises(ValueError):jobs.artifact('a'*32,path)
    def test_private_credentials_not_in_public_status(self):
        jobs=FiveAgentJobs(SimpleNamespace(root=self.root,identity=lambda k:k));folder=jobs.folder('a'*32);folder.mkdir(parents=True)
        dump(folder/'status.json',dict(status='succeeded',message='done'));dump(folder/'request.json',dict(spec=dict(experiment='b'*32,method='tabpfn'),created_at='now',label='任务'))
        self.assertNotIn('OPENAI_API_KEY',json.dumps(jobs.status('a'*32)))

if __name__=='__main__':unittest.main()
