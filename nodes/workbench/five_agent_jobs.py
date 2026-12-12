"""Isolated, persistent five-agent jobs; source experiments remain read-only."""
from datetime import datetime, timezone
import hashlib
import json
import mimetypes
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import uuid

from .storage import atomic_json

def now():return datetime.now(timezone.utc).isoformat()

class FiveAgentJobs:
    def __init__(self,store):
        self.store=store;self.root=store.root/'five-agent-diagnosis';self.lock=threading.RLock()
    def folder(self,key):return self.root/self.store.identity(key)
    def tasks(self):
        jobs=self.store.jobs();displays=self.store.experiment_displays(jobs);rows=[]
        for job in jobs:
            from .experiments import Experiments
            reader=object.__new__(Experiments);reader.store=self.store
            job=reader.view(job['id'])
            display=displays[self.store.experiment_key(job)];config=job.get('config',{});model=display.get('target_model') or {}
            if not config.get('score_protocol'):continue
            methods=[m for m,a in job.get('arms',{}).items() if m in ('svd','tabpfn','random') and a.get('rounds')]
            if not methods:continue
            rows.append(dict(id=job['id'],code=display.get('code',job['id'][:8]),name=job['name'],model=model.get('label') or model.get('id') or job['name'],
                objective=config.get('objective'),protocol=config.get('score_protocol'),methods=methods,read_only=bool(job.get('read_only')),
                rounds={m:[dict(round=r['round'],count=len(r['scene_ids'])) for r in job['arms'][m]['rounds']] for m in methods}))
        return dict(items=rows,configured=bool(os.environ.get('OPENAI_API_KEY')),model=os.environ.get('AUTODIAGNOSE_FIVE_AGENT_MODEL',os.environ.get('AUTODIAGNOSE_TASK_MODEL','gpt-6.2-sol')),
                    reference_configured=bool(os.environ.get('AUTODIAGNOSE_FIVE_AGENT_REFERENCES') or os.environ.get('AUTODIAGNOSE_FIVE_AGENT_CASE_REPORTS')))
    def spec(self,value):
        key=self.store.identity(value.get('experiment',''));method=value.get('method','tabpfn');number=str(value.get('round','latest'))
        from .experiments import Experiments
        reader=object.__new__(Experiments);reader.store=self.store
        job=reader.view(key)
        if not job.get('config',{}).get('score_protocol'):raise ValueError('此记录没有逐场驾驶质量评分协议，可继续在原始实验中浏览。')
        if method not in ('svd','tabpfn','random') or method not in job['arms']:raise ValueError('所选实验中没有此方法。')
        if number not in ('final','latest'):
            if not number.isdigit() or len(number)>5:raise ValueError('轮次无效。')
            number=int(number)
        rounds=job['arms'][method]['rounds']
        if not rounds:raise ValueError('此路径尚无实测。')
        if number=='latest':number=max(r['round'] for r in rounds)
        if number!='final' and not any(r['round']==number for r in rounds):raise ValueError('所选轮次尚未实测。')
        return dict(experiment=key,method=method,round=number)
    def list(self):
        if not self.root.exists():return []
        items=[]
        for p in sorted(self.root.glob('*/request.json'),key=lambda p:p.stat().st_mtime,reverse=True)[:100]:
            items.append(self.status(p.parent.name,detail=False))
        return items
    def status(self,key,detail=True):
        folder=self.folder(key);file=folder/'status.json'
        if not file.exists():raise ValueError('找不到这次五Agent分析。')
        state=json.loads(file.read_text());request=json.loads((folder/'request.json').read_text());state.update(id=key,spec=request['spec'],created_at=request['created_at'],label=request['label'])
        if state['status'] in ('running','queued') and state.get('pid'):
            try:os.kill(state['pid'],0)
            except ProcessLookupError:state.update(status='interrupted',phase='interrupted',message='分析进程已结束，可继续已有交付。')
        state['report_url']=f'/five-agent-artifacts/{key}/模型总体诊断.html' if state['status']=='succeeded' else None
        state['progress_url']=f'/five-agent-diagnosis.html?run={key}'
        state['source_url']='/?experiment='+request['spec']['experiment']+'&method='+request['spec']['method']+'&round='+str(request['spec'].get('round','final'))
        if not detail:return state
        events=[]
        path=folder/'events.jsonl'
        if path.exists():
            for line in path.read_text().splitlines():
                try:events.append(json.loads(line))
                except json.JSONDecodeError:pass
        tasks=[];path=folder/'dispatch.jsonl'
        if path.exists():tasks=[json.loads(x) for x in path.read_text().splitlines()]
        for task in tasks:
            answer=folder/task['answer']
            if answer.is_file():
                output=json.loads(answer.read_text())
                task.update(summary=output.get('summary') or output.get('overall_assessment') or '',verdict=output.get('verdict'),corrections=output.get('corrections',[]))
        state['events']=events[-400:];state['tasks']=tasks
        state['roles']={r:dict(status='waiting',attempts=0) for r in ('supervisor','scene','behavior','case','review')}
        for event in events:
            role=event.get('role')
            if role not in state['roles']:continue
            if event['kind']=='role_started':state['roles'][role]=dict(status=('running' if event['time']>=state.get('session_started_at','') else 'completed' if (folder/(role+'.json')).exists() else 'waiting'),attempts=state['roles'][role]['attempts']+1,task=event.get('task'),started_at=event['time'])
            if event['kind']=='role_finished':state['roles'][role].update(status='completed',finished_at=event['time'],verdict=event.get('verdict'))
        if state['status'] not in ('running','queued'):
            for role in state['roles'].values():
                if role['status']=='running':role['status']=state['status']
        state['outputs']={r:json.loads((folder/(r+'.json')).read_text()) for r in state['roles'] if (folder/(r+'.json')).exists()}
        state['log_url']=f'/five-agent-artifacts/{key}/tool_calls.jsonl' if (folder/'tool_calls.jsonl').exists() else None
        return state
    def submit(self,value):
        if not os.environ.get('OPENAI_API_KEY'):raise ValueError('服务器尚未配置Agent API；已有记录仍可查看。')
        with self.lock:
            if value.get('resume'):
                key=self.store.identity(value.get('run',''));folder=self.folder(key);state=self.status(key,False)
                if state['status'] in ('running','queued','succeeded'):return self.status(key)
            else:
                spec=self.spec(value)
                for existing in self.list():
                    if existing['status'] in ('running','queued'):raise ValueError('已有五Agent分析进行中，请先查看或停止当前任务。')
                key=uuid.uuid4().hex;folder=self.folder(key);folder.mkdir(parents=True)
                display=self.store.experiment_display(self.store.job(spec['experiment']))
                label=(display.get('code',spec['experiment'][:8])+' · '+spec['method'].upper())
                atomic_json(folder/'request.json',dict(spec=spec,created_at=now(),label=label,store_root=str(self.store.root)))
            (folder/'cancel.request').unlink(missing_ok=True)
            atomic_json(folder/'status.json',dict(status='queued',phase='queued',message='正在启动五Agent分析',updated_at=now(),session_started_at=now()))
            log=(folder/'worker.log').open('ab')
            try:process=subprocess.Popen([sys.executable,'-B','-m','autodiagnose.diagnosis.five_agents.worker','--folder',str(folder)],stdout=log,stderr=log,start_new_session=True)
            except OSError:
                self.update(folder,status='failed',phase='failed',message='后台进程未能启动，请检查服务的 Python 环境后继续。')
                raise
            finally:log.close()
            state=json.loads((folder/'status.json').read_text());state['pid']=process.pid;atomic_json(folder/'status.json',state)
            return self.status(key)
    def stop(self,key):
        folder=self.folder(key);state=self.status(key,False)
        if state['status'] not in ('running','queued'):return self.status(key)
        (folder/'cancel.request').write_text(now())
        self.update(folder,message='已请求停止；当前API请求返回后保存交付并停止。')
        return self.status(key)
    @staticmethod
    def update(folder,**fields):
        path=Path(folder)/'status.json';state=json.loads(path.read_text()) if path.exists() else {}
        state.update(fields,updated_at=now());atomic_json(path,state)
    def artifact(self,key,relative):
        folder=self.folder(key);path=(folder/relative).resolve()
        if path==folder or folder not in path.parents or not path.is_file():raise ValueError('文件不属于本次分析。')
        if path.suffix not in ('.html','.js','.json','.jsonl','.txt','.gz'):raise ValueError('此文件不能通过网页读取。')
        media=mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
        return path.read_bytes(),media+('; charset=utf-8' if path.suffix in ('.html','.js','.json','.jsonl','.txt') else '')
