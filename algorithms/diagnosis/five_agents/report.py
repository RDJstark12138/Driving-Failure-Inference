"""Render the same reviewed narrative contract for any compatible experiment."""
import argparse,html,json
from pathlib import Path
from .narrative_contract import VERSION,issues

def esc(v):return html.escape(str(v),quote=True)
def p(v):return '<p>'+esc(v)+'</p>'
def ul(xs):return '<ul>'+''.join('<li>'+esc(v)+'</li>' for v in xs)+'</ul>'
def link(h,t):return '<a href="'+esc(h)+'">'+esc(t)+'</a>'
def table(head,rows):return '<div class="scroll"><table><tr>'+''.join('<th>'+esc(v)+'</th>' for v in head)+'</tr>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</table></div>'
STYLE='''body{font:16px/1.85 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;color:#253b50;background:#f4f6f9;margin:0}main{max-width:1180px;margin:auto;padding:32px 24px}h1{font-size:30px}h2{font-size:23px}h3{font-size:17px}section,.stats>div{background:white;border:1px solid #dce4ed;border-radius:10px;padding:24px;margin:18px 0}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:15px}.stats>div{margin:0}.stats strong{display:block;font-size:27px}.muted{font-size:14px;color:#687d90}.lead{font-size:18px}nav{display:flex;gap:18px;flex-wrap:wrap}a{color:#245f95}details{margin:16px 0;border-top:1px solid #e0e6ec;padding-top:12px}summary{cursor:pointer;color:#315e84}table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;vertical-align:top;padding:10px;border-bottom:1px solid #e0e6ec}th{background:#f4f7fa}.scroll{overflow:auto}iframe{width:100%;height:1050px;border:1px solid #dce4ed;border-radius:8px}pre{white-space:pre-wrap;word-break:break-word;font-size:13px;max-height:500px;overflow:auto}@media(max-width:650px){main{padding:18px 12px}.stats{grid-template-columns:1fr 1fr}section{padding:18px}}'''
def doc(title,body):return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+esc(title)+'</title><style>'+STYLE+'</style><main>'+body+'</main></html>'

def render(folder):
    folder=Path(folder);read=lambda name:json.loads((folder/name).read_text())
    d=read('evidence.json');roles={r:read(r+'.json') for r in ('supervisor','scene','behavior','case','review')}
    errors=issues(roles['behavior'],d)
    if errors or roles['review']['verdict']!='approve':raise ValueError('Report blocked: '+str(errors or roles['review']['corrections']))
    scope=d['scope'];o=d['overall'];sup=roles['supervisor'];b=roles['behavior']
    title=str(scope.get('model','当前模型'))+' · 模型能力与缺陷诊断'
    body='<header><div class="muted">'+esc(scope.get('experiment',''))+' · '+esc(scope.get('method',''))+'</div><h1>'+esc(title)+'</h1>'+p(scope.get('selection_note','当前累计实测记录'))+'<nav>'+link('五Agent工作记录.html','五 Agent 执行与审核')+link('evidence.json','结构化证据')+'</nav></header>'
    body+='<div class="stats">'+''.join('<div>'+esc(k)+'<strong>'+esc(v)+'</strong></div>' for k,v in [('累计实测',o['n']),('到达',o['reached']),('未到达',o['not_reached']),('到达状态缺失',o.get('arrival_unknown',0))])+'</div>'
    body+='<section><h2>模型总体表现</h2><div class="lead">'+p(sup['overall_assessment'])+'</div><h3>保留的能力</h3>'+ul(sup['strengths'])+'<h3>优先关注</h3>'+ul(sup['priorities'])+'</section>'
    body+='<section><h2>场景与交互条件</h2>'+p(roles['scene']['summary'])+'<details><summary>分组比较与成功条件</summary>'+ul(roles['scene']['comparisons'])+ul(roles['scene']['successful_conditions'])+'</details></section>'
    body+='<nav>'+''.join(link('#'+f['finding_id'],f['title']) for f in b['findings'])+'</nav>'
    notes={}
    for match in roles['case']['matches']:notes.setdefault(match['finding_id'],[]).append(match['comparison'])
    replays=read('scene_replays.json')
    if set(notes)!=set(d['findings']):raise ValueError('Case coverage incomplete')
    for f in b['findings']:
        key=f['finding_id'];truth=d['findings'][key]
        body+='<section class="panel" id="'+esc(key)+'"><div class="row-title"><h2>'+esc(f['title'])+'</h2></div><div class="lead">'+p(f['plain_summary'])+'</div>'
        body+=table(['场景条件','交互情况','主车响应','结果'],[[esc(f[k]) for k in ('condition','interaction','response','outcome')]])
        body+=p(f"统计依据：{truth['group']}，{f['failures']}/{f['n']} 场出现本项表现。各项可在同一场景重叠。")
        body+='<details><summary>查看实测细节与代表场景</summary>'+p(f['assessment'])+'<h3>出现本项问题的记录</h3>'+p('、'.join(f['supporting_scenes']))+'<h3>未出现本项问题的记录</h3>'+p('、'.join(f['contrasting_scenes']))+'<p class="muted">对照仅表示未出现当前这项问题；到达和其他指标分别核对。</p>'
        body+='<nav>'+''.join(link(replays[s],s) for s in f['supporting_scenes']+f['contrasting_scenes'] if s in replays)+'</nav></details>'
        body+='<h3>支持场景与同条件对照</h3><p>'+link('并排对照/'+key+'.html','放大并排回放 ↗')+'</p><iframe loading="lazy" title="'+esc(f['title'])+'" src="并排对照/'+key+'.html"></iframe>'
        body+='<h3>历史病例参照</h3>'+''.join(p(note) for note in notes[key])
        body+=table(['病例','匹配差异（BER）','共同异常','同场回放'],[[esc(m.get('display',m['case'])),f"{m['distance']:.3f}",str(m['shared'])+'/'+str(f['failures']),link('回放/'+Path(m['target_player']['href']).name,'目标模型')+' · '+link('回放/'+Path(m['case_player']['href']).name,'历史病例')] for m in truth['case_matches']])
        body+='<details><summary>行为过程与机制依据</summary>'+p(f['mechanism'])+'</details></section>'
    body+='<section><h2>各项表现之间的关系</h2>'+p(b['cross_scene_interpretation'])+'</section><section><h2>后续探索方向</h2>'+ul(roles['scene']['questions'])+'</section>'
    body+='<section><h2>总体归纳与核验</h2>'+p(sup['investigation_summary'])+'<details><summary>机制证据范围</summary>'+p(sup['mechanism_scope'])+'</details></section>'
    (folder/'模型总体诊断.html').write_text(doc(title,body))
    ledger=folder/'dispatch.jsonl';receipts=[json.loads(x) for x in ledger.read_text().splitlines()] if ledger.exists() else []
    callsfile=folder/'tool_calls.jsonl';calls=[json.loads(x) for x in callsfile.read_text().splitlines()] if callsfile.exists() else []
    work='<h1>五 Agent 通用表达与审核</h1>'+p(VERSION)+'<nav>'+link('模型总体诊断.html','返回模型报告')+link('dispatch.jsonl','本次任务账本')+link('tool_calls.jsonl','真实工具调用')+'</nav>'
    work+='<section><h2>实际运行</h2>'+p(f'本次记录{len(receipts)}次岗位任务、{len(calls)}次工具调用。模型分析和病例核查复用已有实测，不执行新的驾驶仿真。')
    work+=p('各岗位是否重新调查或复用已有事实，以对应任务、工具记录和交付为准；每次岗位调用均在账本中保留。')+'</section>'
    for role,label in [('scene','场景'),('behavior','行为'),('case','病例'),('review','复核'),('supervisor','总管')]:
        work+='<section><h2>'+label+' Agent</h2><details><summary>保存后的真实交付</summary><pre>'+esc(json.dumps(roles[role],ensure_ascii=False,indent=2))+'</pre></details></section>'
    (folder/'五Agent工作记录.html').write_text(doc('五Agent真实工作记录',work))
    print(folder/'模型总体诊断.html')

if __name__=='__main__':
    p_=argparse.ArgumentParser();p_.add_argument('folder',type=Path);render(p_.parse_args().folder)
