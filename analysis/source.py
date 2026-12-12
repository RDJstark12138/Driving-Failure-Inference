"""Numerical source files for the main and supplementary figures and tables."""
from .records import *
from scipy.stats import hypergeom
from sklearn.metrics import average_precision_score
from nuplan_transfer.selection_core import d_optimal_initial
import gzip,math
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

def history(a,q,start):
    valid=np.isfinite(a)
    n=valid.sum(0)
    x=np.where(valid,1-a,0) if q=='ego_progress_along_expert_route' else failure(a,q)
    risk=np.divide(x.sum(0),n,out=np.full(n.size,-np.inf),where=n>0)
    remaining=np.setdiff1d(np.arange(n.size),start)
    return start+remaining[np.lexsort((remaining,-risk[remaining]))].tolist()

def tj_analysis(t, export):
    Q=t.metrics
    ref=[]
    for family,first in [('PLUTO',0),('CaRL',20)]:
        order=sorted(range(first,first+20),key=lambda i:np.nanmean(t.H[i,:,0]))
        for num,i in enumerate(order,1):
            for j,q in enumerate(Q):
                a=t.H[i,:,j]
                ref.append(dict(family=family,display_id=f'{family[0]}{num:02d}',case_id=t.cases[i],objective=q,
                                valid_scenes=int(np.isfinite(a).sum()),mean_score_pct=np.nanmean(a)*100))
    export('Fig2',ref)
    curves=[];pool_counts=[];propensity_comparison=[];f5=[];f6=[]
    pool={}; baselines={}
    for j,q in enumerate(Q):
        for e in names:
            y=t.y[e][:,j]
            good=np.isfinite(y);bad=failure(y,q)
            pool[e,q]=(good,bad)
            if j!=4:pool_counts.append(dict(target=names[e],objective=q,failures=int(bad.sum()),valid_scenes=int(good.sum())))
        order=history(t.H[:,:,j],q,t.start)
        baselines[q]=order
        for m in ['historical','tabpfn']:
            if j!=4:propensity_comparison.append(t.result('E015',q,m,100,order if m=='historical' else None))
        for b in B:
            for m in methods:
                r=t.result('E015',q,m,b)
                curves.append(dict(panel=chr(97+j),**r))
                if j!=4 and m!='random':
                    z=t.result('E015',q,'random',b)
                    f5.append(dict(panel='a' if m=='tabpfn' else 'b',**r,random_failures=z['failures'],
                                   gain_pp=r['coverage_pct']-z['coverage_pct']))
        if j==4:continue
        common=np.logical_and.reduce([pool[e,q][0] for e in names])
        for panel,e in zip('cde',names):
            one=common & pool[e,q][1] & ~np.logical_or.reduce([pool[u,q][1] for u in names if u!=e])
            n=int(one.sum())
            hits={m:int(one[t.paths[e,q,m]].sum()) for m in methods}
            for m in ('tabpfn','svd'):
                f5.append(dict(panel=panel,target=names[e],objective=q,method=pretty[m],tests=100,
                               pool_tested_pct=20,valid_pool=int(common.sum()),pool_failures=n,failures=hits[m],
                               coverage_pct=pct(hits[m],n),random_failures=hits['random'],gain_pp=pct(hits[m]-hits['random'],n)))
    export('Table_S4',pool_counts);export('Table_S1',propensity_comparison);export('Fig_S2',curves);export('Fig5',f5)
    e='E015';q=Q[1];col=pool[e,q][1];ttc=pool[e,Q[6]][1]
    for panel,j in [('a',1),('b',6)]:
        for m in methods:
            idx=t.paths[e,Q[j],m]
            f6.append(dict(panel=panel,target=names[e],objective=Q[j],method=pretty[m],tests=len(idx),
                           with_at_fault=int((ttc&col)[idx].sum()),without_at_fault=int((ttc&~col)[idx].sum()),
                           total_ttc_failures=int(ttc[idx].sum()),pool_ttc_without_at_fault=int((ttc&~col).sum())))
    export('Fig6',f6)
    ranks={};ap=[]
    for m in ['tabpfn','svd']:
        score=np.load(T/'E015_predictions.npz')[q+'__'+m]
        idx=t.paths[e,q,m];cells=[]
        for k,b in enumerate(B[:-1]):
            remaining=np.setdiff1d(np.arange(500),idx[:b])
            selected=idx[b:b+8]
            assert np.isfinite(score[k,remaining]).all()
            for i,s in enumerate(t.ids):
                masked=i in idx[:b]
                cells.append(dict(panel='a',method=pretty[m],round=k+1,prior_tests=b,scene_id=s,scenario_number=i+1,
                                  risk=None if masked else 1-score[k,i],already_tested=int(masked),
                                  selected=int(i in selected),at_fault=int(col[i])))
            if k and m=='tabpfn':
                pair=[average_precision_score(col[remaining],1-score[h,remaining]) for h in [k-1,k]]
                ap.append(dict(panel='d',method='TabPFN',tests=b,unseen=len(remaining),unseen_failures=int(col[remaining].sum()),
                               ap_before_pct=pair[0]*100,ap_after_pct=pair[1]*100,change_pp=(pair[1]-pair[0])*100))
        ranks[m]=cells
        if m=='tabpfn':
            frozen=t.start+sorted(set(range(500))-set(t.start),key=lambda i:(score[0,i],i))
            assert frozen[:28]==idx[:28]
    export('Fig_S3',ranks['svd'])
    export('Fig_S4',[{k:v for k,v in row.items() if k!='panel'} for row in ap])
    f7=ranks['tabpfn']+[dict(panel='b',scene_id=s,scenario_number=i+1,at_fault=int(col[i])) for i,s in enumerate(t.ids)]
    for m,order in [('tabpfn',None),('frozen',frozen),('historical',baselines[q]),('random',None)]:
        for b in B:f7.append(dict(panel='c',**t.result(e,q,m,b,order)))
    export('Fig7',f7+ap)
    print('AP change (pp)',np.mean([r['change_pp'] for r in ap]))
    dump(OUT/'control_orders.csv',[dict(objective=metric,method=pretty[m],position=i+1,scene_id=t.ids[s])
        for metric,m,order in [(k,'historical',v) for k,v in baselines.items()]+[(q,'frozen',frozen)] for i,s in enumerate(order[:100])])

def nuplan(check, export):
    z=np.load(NU/'reference.npz')
    index=read(NU/'scene_index.csv')
    valid=[int(r['original_index']) for r in index if r['eligible_index']]
    assert len(valid)==9599 and z['library'].shape==(25,10000,6)
    eligible=np.flatnonzero(np.isfinite(z['library']).any(axis=(0,2)) & np.array([int(r['valid_first23'])==1 for r in index]))
    assert list(eligible)==valid
    ids=z['scene_ids'][valid]
    if check:
        first,_=d_optimal_initial(z['library'][:,valid,:])
    groups=defaultdict(list)
    for r in read(NU/'selected_scenes.csv'):
        a=groups[r['objective'],r['method']]
        assert int(r['query_order'])==len(a)+1 and ids[int(r['scene_index'])]==r['scene_id']
        a.append(r)
    assert len(groups)==18
    metrics=['collision','score','offroad','completion','ttc_strict','comfort_strict']
    archive={(r['objective'],r['method'],int(r['budget'])):r for r in read(NU/'budget_curves.csv')}
    full=[];main=[];random_order=None;shared=None
    for (q,m),rows in groups.items():
        order=[int(x['scene_index']) for x in rows]
        assert len(set(order))==len(order)==500
        if shared is None:shared=order[:50]
        assert order[:50]==shared
        if check:assert order[:50]==first
        if m=='random':
            if random_order is None:random_order=order
            assert order==random_order
        a=np.array([value(r['objective_actual']) for r in rows])
        ok=np.isfinite(a)
        fail=ok & ((a<.5) if q=='score' else (a==1) if q in ('collision','offroad') else (a==0))
        for b in range(50,501,25):
            n=int(fail[:b].sum());v=int(ok[:b].sum());orig=archive[q,m,b]
            assert (n,v,b-v)==tuple(int(orig[i]) for i in ['failures','valid','unknown']),(q,m,b,n,v,orig)
            r=dict(target='Pluto Hybrid',objective=q,method=pretty[m],tests=b,valid_tests=v,unknown=b-v,failures=n)
            full.append(dict(panel='abcdef'[metrics.index(q)],**r))
            if q in ['collision','offroad','completion']:main.append(dict(panel={'collision':'a','offroad':'b','completion':'c'}[q],**r))
    export('Fig4',main);export('Fig_S1',full)
    random_rest=np.random.default_rng(20261030).permutation(np.setdiff1d(np.arange(len(ids)),shared))
    assert list(random_rest[:450])==random_order[50:]
    print('nuPlan checkpoints matched',len(full),'D-optimal recomputed',check)

def ego(frame):
    return next(a for a in frame['actors'] if a['ego'])

def xy(a):
    return (a['x'],a['y'])

def comparison(t, export):
    target='Pluto Hybrid'
    idx=t.paths['E015',t.metrics[1],'tabpfn']
    y=t.y['E015'][idx,1]
    rates=[]
    for j,case in enumerate(t.cases):
        z=t.H[j,idx,1]
        valid=np.isfinite(y)&np.isfinite(z)
        rates.append((np.mean([np.mean(z[valid&(y==i)]!=i) for i in [0,1]]),case,j))
    ber,case,j=min(rates)
    assert case=='CARL-D013'
    z=t.H[j,idx,1]
    pairs=[dict(scene_id=t.ids[i],target=target,reference=case,target_failure=int(a==0),reference_failure=int(b==0)) for i,a,b in zip(idx,y,z)]
    counts=[sum(r['target_failure']==a and r['reference_failure']==b for r in pairs) for a in [1,0] for b in [1,0]]
    assert counts==[16,26,6,52]
    print('Matched case',case,ber,counts)
    export('Table_S2',pairs)
    dump(OUT/'matching.csv',[dict(reference=c,balanced_error=x) for x,c,k in sorted(rates)])
    replays=json.load(gzip.open(T/'collision_replays.json.gz'))
    goals=json.loads((T/'goals.json').read_text())
    fig=[]
    for r in read(T/'collision_case_goal_distance.csv'):
        s=r['scene_id'];fr=replays[s]['frames'][int(r['frame'])-1]
        assert np.isclose(fr['time_s'],float(r['replay_time_s']))
        assert np.isclose(math.dist(xy(ego(fr)),goals[s]),float(r['distance_to_goal_m']),atol=1e-5)
        fig.append(dict(panel='a',model=target,**r))
    for panel,s in [('c','east500-0234'),('d','east500-0190'),('S5','east500-0134')]:
        i=t.idx[s];rec=replays[s];hit=rec['events']['collision']['time_s']
        if panel!='S5':
            for k in [1,6,5,7]:
                for model,v in [(target,t.y['E015'][i,k]),(case,t.H[j,i,k])]:
                    fig.append(dict(panel='b',model=model,scene_id=s,objective=t.metrics[k],score_0_1=v))
        tracks=[]
        for frame in rec['frames']:
            dt=frame['time_s']-hit
            if dt>1e-6:break
            for a in frame['actors']:
                tracks.append(dict(panel=panel,model=target,scene_id=s,replay_time_s=frame['time_s'],from_collision_s=dt,
                                   final_second=int(dt>=-1.00001),actor=a['id'],is_ego=int(a['ego']),x_m=a['x'],y_m=a['y'],
                                   heading_rad=a['heading'],length_m=a['length'],width_m=a['width']))
        if panel=='S5':export('Fig_S5',tracks)
        else:fig+=tracks
    export('Fig8',fig)
    contacts=json.loads((AG/'front_contact.json').read_text())
    match=json.loads((AG/'reference_pair.json').read_text())
    results=[]
    for s,r in contacts.items():
        enc=r['encounters']['front']
        assert r['scores'][t.metrics[1]]==t.y['E015'][t.idx[s],1]==0
        assert r['arrived'] in ('not_reached','reached')
        results.append(dict(series='review',scene_id=s,model=target,actor=enc['actor'],contact_s=enc['first_hit'],
                          at_fault=1,arrived=int(r['arrived']=='reached')))
    assert len(results)==8 and sum(r['arrived'] for r in results)==2
    for s in ['east500-0218','east500-0134']:
        rec=contacts[s]['encounters']
        paths=[(target,replays[s]['frames'],rec['front'])]
        if s.endswith('0134'):paths.append((match['pair']['right'].split(':')[0],match['reference_frames'],match['reference_encounter']))
        for model,frames,enc in paths:
            prev=None
            for fr in frames:
                sec=fr['time_s'];a=ego(fr)
                b=next((b for b in fr['actors'] if b['id']==enc['actor']),None)
                speed=math.dist(xy(a),xy(ego(prev)))/(sec-prev['time_s']) if prev else None
                prev=fr
                if b is None:continue
                results.append(dict(series='primary' if s.endswith('0218') else 'paired',scene_id=s,model=model,actor=b['id'],
                     contact_s=enc['first_hit'],time_s=sec,ego_x_m=a['x'],ego_y_m=a['y'],actor_x_m=b['x'],actor_y_m=b['y'],
                     ego_speed_m_s=speed,centre_distance_m=math.dist(xy(a),xy(b)),front_start_s=enc['start'],
                     cross_confirmed_s=rec.get('cross',{}).get('confirmed') if model==target else None))
    export('Fig9',results)

def settings(export):
    # Archived configuration, not fitted data. See response_predictors.py.
    from autodiagnose.recommendation.core.response_predictors import CASE_ORDER_SEED
    settings=[
        ('TabPFN','package_version','2.2.1'),('TabPFN','input_dimensions',40*9*2),
        ('TabPFN','orderings','original / reverse / seeded permutation'),('TabPFN','permutation_seed',CASE_ORDER_SEED),
        ('TabPFN','estimators_per_order',4),('TabPFN','random_state',20261020),
        ('SVD','max_direct_modes',4),('SVD','max_cross_metric_modes',4),('SVD','singular_value_cutoff',1e-8),
        ('SVD','normalization','direct RMS scaling / centred scaled cross-metric residuals'),
        ('SVD','binary_prior','(passes+0.5)/(valid+1)'),('SVD','basis_clip','[0.05,0.95]'),
        ('SVD','continuous_prior','valid mean, fallback 0.5'),('SVD','regression','ridge or logistic with intercept'),
        ('SVD','regularization',4),('SVD','probability_clip','[0.0001,0.9999]'),
        ('SVD','single_class','shared intercept from historical means'),('SVD','no_observations','historical mean')]
    export('Table_S3',[dict(method=m,setting=k,value=v) for m,k,v in settings])

TJ_ITEMS = {'Fig2', 'Fig5', 'Fig6', 'Fig7', 'Fig_S2', 'Fig_S3', 'Fig_S4', 'Table_S1', 'Table_S4'}
NUPLAN_ITEMS = {'Fig4', 'Fig_S1'}
CASE_ITEMS = {'Fig8', 'Fig9', 'Fig_S5', 'Table_S2'}
ITEMS = TJ_ITEMS | NUPLAN_ITEMS | CASE_ITEMS | {'Fig3', 'Table_S3'}


def build(t, rows, check, item='all'):
    requested = ITEMS if item == 'all' else {item}
    folder = OUT / 'Source_Data'
    written = set()

    def export(name, records):
        if name in requested:
            dump(folder / (name + '.csv'), records)
            written.add(name)

    export('Fig3', rows)
    if requested & TJ_ITEMS:
        tj_analysis(t, export)
    if requested & NUPLAN_ITEMS:
        nuplan(check, export)
    if requested & CASE_ITEMS:
        comparison(t, export)
    if 'Table_S3' in requested:
        settings(export)
    if written != requested:
        raise ValueError(f'Missing source data for {requested - written}')

    if item == 'all':
        # Stable paths, timestamps and line endings for the published archive.
        dictionary = (ROOT / 'analysis' / 'DATA_DICTIONARY.md').read_text(encoding='utf-8')
        (folder / 'README.md').write_text(dictionary, encoding='utf-8', newline='\n')
        files = [folder / (name + '.csv') for name in sorted(ITEMS)] + [folder / 'README.md']
        with ZipFile(OUT / 'Source_Data.zip', 'w') as archive:
            for file in files:
                member = ZipInfo(file.name)
                member.create_system = 3
                member.external_attr = 0o100644 << 16
                archive.writestr(member, file.read_bytes(), compress_type=ZIP_DEFLATED)
    if item == 'all' or item.startswith('Fig'):
        from .plots import panels
        panels(folder, t, requested)
