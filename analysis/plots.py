import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .records import OUT,methods,pretty
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.right':False,'axes.spines.top':False,
                     'pdf.fonttype':42,'axes.linewidth':.65,'lines.linewidth':1.25})
styles=[('#197bc0','o','-'),('#86a68d','s','--'),('#eaa659','^',':')]
def display_method(method, strategy=False):
    labels = {'TabPFN': 'Sequential' if strategy else 'Proposed', 'TabPFN-3.5': 'Proposed',
              'SVD': 'Low-rank', 'Frozen ranking': 'Frozen', 'Historical propensity': 'Historical'}
    return labels.get(method, method)


def finish(fig,name):
    for ext in ['png','pdf']:
        fig.savefig(OUT/(name+'.'+ext),bbox_inches='tight',dpi=320)
    plt.close(fig)
def plot3(rows):
    fig,ax=plt.subplots(figsize=(6.9,2.0))
    refs=[r for r in rows if r['method']=='Random']
    ax.fill_between([r['pool_tested_pct'] for r in refs],[r['random_lower95_pct'] for r in refs],
                    [r['random_upper95_pct'] for r in refs],color='#e7ecf0',label='Random reference')
    for m,(c,mark,linestyle) in zip(methods,styles):
        rr=[r for r in rows if r['method']==pretty[m]]
        ax.plot([r['pool_tested_pct'] for r in rr],[r['coverage_pct'] for r in rr],marker=mark,ms=3.4,
                mew=.85,mfc=c if m=='tabpfn' else 'white',ls=linestyle,color=c,label=display_method(pretty[m]))
        y=rr[-1]['coverage_pct']
        ax.text(20.5,y,f'{y:.1f}%',color=c,va='center',fontweight='bold')
    ax.set(xlabel='Tested scenarios (%)',ylabel='Failure coverage (%)',xlim=(3.5,22.5),ylim=(0,72),xticks=[4,8,12,16,20],yticks=[0,20,40,60])
    ax.grid(axis='y',lw=.45,color='#cfdae6')
    ax.set_axisbelow(True)
    h,l=ax.get_legend_handles_labels()
    ax.legend(h[1:]+h[:1],l[1:]+l[:1],loc='lower center',bbox_to_anchor=(.5,1.04),ncol=4,frameon=False)
    ax.text(-.05,1.14,'a',transform=ax.transAxes,weight='bold',fontsize=11)
    finish(fig,'Fig3a')

def panels(folder,t,requested):
    """Plot measured series. Omit illustrations and narrative annotations."""
    from .records import read
    import numpy as np
    def data(name):return read(folder/(name+'.csv'))
    def split(rows,col):return {k:[r for r in rows if r[col]==k] for k in dict.fromkeys(r[col] for r in rows)}
    def values(rows,col):return np.array([float(r[col]) if r[col] else np.nan for r in rows])
    def axes(n,m,w=7,h=2.35):
        return plt.subplots(n,m,figsize=(w,h*n),layout='constrained',squeeze=False)
    def matrix(fig,ax,arr,labels,xt,title,vmin,vmax,cmap='Blues'):
        im=ax.imshow(arr,cmap=cmap,aspect='auto',vmin=vmin,vmax=vmax,interpolation='nearest')
        ax.set(yticks=range(len(labels)),yticklabels=labels,xticks=range(len(xt)))
        ax.set_xticklabels(xt,rotation=42,ha='right')
        ax.set_title(title,loc='left',fontsize=9)
        fig.colorbar(im,ax=ax,shrink=.7)
    labs=['Score','Collision','Drivable area','Min. progress','Direction','Route progress','TTC','Arrival','Comfort']
    qname=dict(zip(t.metrics,labs))
    if 'Fig2' in requested:
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list('score', ['#d9abb3', '#f5f2ef', '#70abc2'])
        fig, axs = axes(1, 2, w=7.2, h=2.65)
        order = [0, 1, 2, 4, 6, 3, 5, 7, 8]
        for i, (family, rr) in enumerate(split(data('Fig2'), 'family').items()):
            ax = axs[0, i]
            scores = values(rr, 'mean_score_pct').reshape(20, 9)[:, order].T
            im = ax.imshow(scores, cmap=cmap, aspect='auto', vmin=0, vmax=100, interpolation='nearest')
            ax.set_title(family, fontsize=7.5, weight='bold')
            ticks = [0, 4, 9, 14, 19]
            ax.set_xticks(ticks, [list(split(rr, 'display_id'))[j] for j in ticks], fontsize=7.5)
            ax.set_yticks(range(9), [labs[j] for j in order] if i == 0 else [''] * 9, fontsize=7.5)
            ax.set_xticks(np.arange(.5, 19), minor=True)
            ax.set_yticks(np.arange(.5, 8), minor=True)
            ax.grid(which='minor', color='white', linewidth=.45)
            ax.tick_params(which='both', length=0)
            ax.spines[:].set_visible(False)
        bar = fig.colorbar(im, ax=axs.ravel().tolist(), orientation='horizontal', ticks=[0, 50, 100],
                           pad=.07, aspect=48, label='Mean score (%)')
        bar.outline.set_visible(False)
        finish(fig, 'Fig2')
    colours={'TabPFN':styles[0],'TabPFN-3.5':styles[0],'SVD':styles[1],'Random':styles[2],
             'Historical propensity':('#7d8491','D',':'),'Frozen ranking':('#9869a5','s','--')}
    def curves(ax,rr,x,y,strategy=False):
        for method,series in split(rr,'method').items():
            col,mark,line=colours[method]
            ax.plot(values(series,x),values(series,y),color=col,ls=line,marker=mark,ms=2.6,label=display_method(method, strategy))
        ax.set_ylim(bottom=0)
        ax.grid(axis='y',lw=.4,alpha=.45)
    for name,n in [('Fig3',1),('Fig4',1),('Fig_S2',3),('Fig_S1',2)]:
        if name not in requested:
            continue
        fig,axs=axes(n,3,w=8,h=2.25)
        groups=split(data(name),'panel')
        if name=='Fig3':groups.pop('a')
        for ax,(p,rr) in zip(axs.flat,sorted(groups.items())):
            x='pool_tested_pct' if name in ('Fig_S2','Fig3') else 'tests'
            y='coverage_pct' if name=='Fig_S2' and p!='e' else 'failures'
            curves(ax,rr,x,y)
            q=rr[0]['objective']
            ax.set_title(p+'   '+qname.get(q,q.replace('_',' ')),loc='left',fontsize=9)
            ax.set(xlabel='Tested (%)' if x!='tests' else 'Tests',ylabel='Coverage (%)' if y=='coverage_pct' else 'Failures')
            if y=='coverage_pct':ax.set_ylim(0,100)
        axs[0,0].legend(frameon=False,fontsize=6)
        finish(fig,'Fig3b-d' if name=='Fig3' else name)
    if 'Fig5' in requested:
        groups=split(data('Fig5'),'panel')
        fig,axs=axes(1,2,w=8,h=2.6)
        for ax,p in zip(axs.flat,'ab'):
            rr=groups[p]
            matrix(fig,ax,values(rr,'gain_pp').reshape(8,11),[qname[k] for k in split(rr,'objective')],
                   [f'{n/5:g}' for n in range(20,101,8)],p+'   '+display_method(rr[0]['method'])+' gain (pp)',-60,60,'RdBu')
            ax.set_xlabel('Tested (%)')
        finish(fig,'Fig5a-b')
        fig,axs=axes(1,3,w=8,h=3)
        for ax,p in zip(axs.flat,'cde'):
            rr=groups[p]
            rr=[r for r in rr if r['method']=='TabPFN']
            ax.axvline(0,color='0.7',lw=.7)
            ax.barh(range(8),values(rr,'gain_pp'),color=styles[0][0])
            ax.set(yticks=range(8),yticklabels=[qname[r['objective']]+' ('+r['pool_failures']+')' for r in rr],
                   xlabel='Coverage gain (pp)',xlim=(-30,80))
            ax.invert_yaxis()
            ax.set_title(p+'   '+rr[0]['target'].removesuffix('-2400'),fontsize=9)
        finish(fig,'Fig5c-e')
    if 'Fig6' in requested:
        fig,axs=axes(1,2)
        for ax,(p,rr) in zip(axs.flat,split(data('Fig6'),'panel').items()):
            first=values(rr,'with_at_fault')
            ax.bar(range(3),first,color='#386d96',label='With at-fault collision')
            ax.bar(range(3),values(rr,'without_at_fault'),bottom=first,color='#f3b677',label='Without')
            ax.set(xticks=range(3),xticklabels=[display_method(r['method']) for r in rr],ylabel='TTC failures',ylim=(0,62))
            ax.set_title(p+'   Selection by '+qname[rr[0]['objective']],fontsize=9)
        axs[0,0].legend(frameon=False,fontsize=7)
        finish(fig,'Fig6')
    rankings = {}
    if 'Fig7' in requested:
        groups = split(data('Fig7'), 'panel')
        rankings['Fig7a-b'] = groups['a']
    if 'Fig_S3' in requested:
        rankings['Fig_S3'] = data('Fig_S3')
    for name, rr in rankings.items():
        fig,ax=plt.subplots(figsize=(7.4,2.4),layout='constrained')
        a=values(rr,'risk').reshape(10,500)
        im=ax.imshow(a,vmin=0,vmax=1,cmap='Blues',aspect='auto',interpolation='nearest')
        iy,ix=np.where(values(rr,'selected').reshape(10,500))
        hit_selected=values(rr,'at_fault').reshape(10,500)[iy,ix].astype(bool)
        ax.scatter(ix[hit_selected],iy[hit_selected],color='#cc6677',s=6)
        ax.scatter(ix[~hit_selected],iy[~hit_selected],facecolors='none',edgecolors='#202b3d',lw=.55,s=6)
        hit=np.where(values(rr[:500],'at_fault') == 1)[0]
        ax.scatter(hit,np.full_like(hit,10),color='#283c54',marker='|',s=28)
        ax.set(yticks=range(11),yticklabels=[*range(1,11),'Failure'],ylim=(10.7,-.6),
               xticks=[0,99,199,299,399,499],xticklabels=[1,100,200,300,400,500],xlabel='Scenario number',ylabel='Round')
        ax.set_title(display_method(rr[0]['method'])+'   Selected failures (red) and passes (open circles)',loc='left',fontsize=9)
        fig.colorbar(im,ax=ax,label='Failure priority')
        finish(fig,name)
    def change(ax,rr):
        ax.axhline(0,color='0.5',lw=.7)
        ax.bar(range(len(rr)),values(rr,'change_pp'),color=['#d88355' if float(r['change_pp'])<0 else '#367ead' for r in rr])
        ax.set(xticks=range(len(rr)),xticklabels=[r['tests'] for r in rr],xlabel='Tests',ylabel='Change in AP (pp)')
    if 'Fig7' in requested:
        fig,axs=axes(1,2,w=8,h=2.7)
        curves(axs[0,0],groups['c'],'pool_tested_pct','coverage_pct', strategy=True)
        axs[0,0].set(xlabel='Tested (%)',ylabel='Coverage (%)')
        axs[0,0].legend(frameon=False, fontsize=6, ncol=2, loc='lower center', bbox_to_anchor=(.5, 1.02))
        for label in ['before','after']:
            axs[0,1].plot(values(groups['d'],'tests'),values(groups['d'],'ap_'+label+'_pct'),'.-',label=label.capitalize())
        axs[0,1].set(xlabel='Tests',ylabel='Average precision (%)')
        axs[0,1].legend(frameon=False)
        finish(fig,'Fig7c-d')
    if 'Fig_S4' in requested:
        fig,axs=axes(1,1,w=4)
        change(axs[0,0],data('Fig_S4'))
        finish(fig,'Fig_S4')
    def replay(ax,rr,colour='#197bc0',outcome='Final second'):
        for label,series in split([r for r in rr if r['final_second']=='1'],'actor').items():
            x,y=values(series,'x_m'),values(series,'y_m')
            main=series[0]['is_ego']=='1'
            c=colour if main else '#b7c1cc'
            ax.plot(x,y,'--',color=c)
            ax.scatter(x[-1],y[-1],color=c,s=12)
            if main:ax.set(xlim=(x[-1]-13,x[-1]+13),ylim=(y[-1]-10,y[-1]+10))
        ax.set(aspect='equal',xlabel='x (m)',ylabel='y (m)')
        ax.set_title(rr[0]['scene_id']+'   '+outcome,fontsize=9)
    if 'Fig8' in requested:
        groups=split(data('Fig8'),'panel')
        fig,axs=axes(2,2,w=8,h=2.7)
        outcomes = {'east500-0234': ('Target incomplete', '#809888'),
                    'east500-0190': ('Target completed', '#197bc0')}
        for s,rr in split(groups['a'],'scene_id').items():
            label, colour = outcomes[s]
            axs[0,0].plot(values(rr,'from_collision_s'),values(rr,'distance_to_goal_m'),label=label, color=colour)
        axs[0,0].axvline(0,c='grey',lw=.6)
        axs[0,0].set(xlabel='Time from contact (s)',ylabel='Distance to goal (m)')
        axs[0,0].legend(frameon=False, fontsize=7, loc='lower center', bbox_to_anchor=(.5, 1.02))
        matrix(fig,axs[0,1],values(groups['b'],'score_0_1').reshape(8,2),
            [r['scene_id'][-3:]+' '+qname[r['objective']] for r in groups['b'][::2]],['Target','CaRL-D013'],'Scores',0,1)
        for ax, panel in zip(axs[1], 'cd'):
            rr = groups[panel]
            label, colour = outcomes[rr[0]['scene_id']]
            replay(ax, rr, colour, label)
        finish(fig,'Fig8')
    if 'Fig_S5' in requested:
        fig,axs=axes(1,1,w=3.5)
        replay(axs[0,0],data('Fig_S5'))
        finish(fig,'Fig_S5')
    if 'Fig9' in requested:
        groups=split(data('Fig9'),'series')
        fig,axs=axes(1,3,w=8)
        rr=[r for r in groups['primary'] if float(r['cross_confirmed_s'])<=float(r['time_s'])<=float(r['contact_s'])+1e-5]
        for ax,field,label in zip(axs.flat,['ego_speed_m_s','centre_distance_m'],['Ego speed (m/s)','Centre distance (m)']):
            ax.plot(values(rr,'time_s'),values(rr,field),color='#197bc0')
            ax.set(xlabel='Time (s)',ylabel=label,title='S218')
        ax=axs[0,2]
        for model,rr in split(groups['paired'],'model').items():
            rr=[r for r in rr if float(r['time_s'])<=float(r['contact_s'])+1e-5]
            ax.plot(values(rr,'time_s'),values(rr,'centre_distance_m'),label='Reference' if model!='Pluto Hybrid' else 'Target')
            ax.scatter(float(rr[-1]['time_s']),float(rr[-1]['centre_distance_m']),s=15)
        ax.set(xlabel='Time (s)',ylabel='Centre distance (m)',title='S134')
        ax.legend(frameon=False)
        finish(fig,'Fig9')
