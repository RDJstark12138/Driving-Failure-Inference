import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .records import OUT,methods,pretty
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.right':False,'axes.spines.top':False,
                     'pdf.fonttype':42,'axes.linewidth':.65,'lines.linewidth':1.25})
styles=[('#197bc0','o','-'),('#86a68d','s','--'),('#eaa659','^',':')]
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
                mew=.85,mfc=c if m=='tabpfn' else 'white',ls=linestyle,color=c,label=pretty[m])
        y=rr[-1]['coverage_pct']
        ax.text(20.5,y,f'{y:.1f}%',color=c,va='center',fontweight='bold')
    ax.set(xlabel='Tested scenarios (%)',ylabel='Failure coverage (%)',xlim=(3.5,22.5),ylim=(0,72),xticks=[4,8,12,16,20],yticks=[0,20,40,60])
    ax.grid(axis='y',lw=.45,color='#cfdae6')
    ax.set_axisbelow(True)
    h,l=ax.get_legend_handles_labels()
    ax.legend(h[1:]+h[:1],l[1:]+l[:1],loc='lower center',bbox_to_anchor=(.5,1.04),ncol=4,frameon=False)
    ax.text(-.05,1.14,'a',transform=ax.transAxes,weight='bold',fontsize=11)
    finish(fig,'Fig3a')

def panels(folder,t):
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
    fig,axs=axes(1,2,h=4)
    for ax,(family,rr) in zip(axs.flat,split(data('Fig2'),'family').items()):
        order=[0,1,2,4,6,3,5,7,8]
        matrix(fig,ax,values(rr,'mean_score_pct').reshape(20,9)[:,order],list(split(rr,'display_id')),[labs[i] for i in order],family+'   Mean score (%)',0,100,'RdBu')
    finish(fig,'Fig2')
    colours={'TabPFN':styles[0],'TabPFN-3.5':styles[0],'SVD':styles[1],'Random':styles[2],
             'Historical propensity':('#7d8491','D',':'),'Frozen ranking':('#9869a5','s','--')}
    def curves(ax,rr,x,y):
        for method,series in split(rr,'method').items():
            col,mark,line=colours[method]
            ax.plot(values(series,x),values(series,y),color=col,ls=line,marker=mark,ms=2.6,label=method)
        ax.set_ylim(bottom=0)
        ax.grid(axis='y',lw=.4,alpha=.45)
    for name,n in [('Fig3',1),('Fig4',1),('Fig_S4',3),('Fig_S5',2)]:
        fig,axs=axes(n,3,w=8,h=2.25)
        groups=split(data(name),'panel')
        if name=='Fig3':groups.pop('a')
        for ax,(p,rr) in zip(axs.flat,sorted(groups.items())):
            x='pool_tested_pct' if name in ('Fig_S4','Fig3') else 'tests'
            y='coverage_pct' if name=='Fig_S4' and p!='e' else 'failures'
            curves(ax,rr,x,y)
            q=rr[0]['objective']
            ax.set_title(p+'   '+qname.get(q,q.replace('_',' ')),loc='left',fontsize=9)
            ax.set(xlabel='Tested (%)' if x!='tests' else 'Tests',ylabel='Coverage (%)' if y=='coverage_pct' else 'Failures')
            if y=='coverage_pct':ax.set_ylim(0,100)
        axs[0,0].legend(frameon=False,fontsize=6)
        finish(fig,'Fig3b-d' if name=='Fig3' else name)
    groups=split(data('Fig5'),'panel')
    fig,axs=axes(1,2,w=8,h=2.6)
    for ax,p in zip(axs.flat,'ab'):
        rr=groups[p]
        matrix(fig,ax,values(rr,'gain_pp').reshape(8,11),[qname[k] for k in split(rr,'objective')],
               [f'{n/5:g}' for n in range(20,101,8)],p+'   '+rr[0]['method']+' gain (pp)',-60,60,'RdBu')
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
        ax.set_title(p+'   '+rr[0]['target'],fontsize=9)
    finish(fig,'Fig5c-e')
    fig,axs=axes(1,2)
    for ax,(p,rr) in zip(axs.flat,split(data('Fig6'),'panel').items()):
        first=values(rr,'with_at_fault')
        ax.bar(range(3),first,color='#386d96',label='With at-fault collision')
        ax.bar(range(3),values(rr,'without_at_fault'),bottom=first,color='#f3b677',label='Without')
        ax.set(xticks=range(3),xticklabels=[r['method'] for r in rr],ylabel='TTC failures',ylim=(0,62))
        ax.set_title(p+'   Selection by '+qname[rr[0]['objective']],fontsize=9)
    axs[0,0].legend(frameon=False,fontsize=7)
    finish(fig,'Fig6')
    groups=split(data('Fig7'),'panel')
    for name,rr in [('Fig7a-b',groups['a']),('Fig_S2',data('Fig_S2'))]:
        fig,ax=plt.subplots(figsize=(7.4,2.4),layout='constrained')
        a=values(rr,'risk').reshape(10,500)
        im=ax.imshow(a,vmin=0,vmax=1,cmap='Blues',aspect='auto',interpolation='nearest')
        iy,ix=np.where(values(rr,'selected').reshape(10,500))
        hit_selected=values(rr,'at_fault').reshape(10,500)[iy,ix].astype(bool)
        ax.scatter(ix[hit_selected],iy[hit_selected],color='#cc6677',s=6)
        ax.scatter(ix[~hit_selected],iy[~hit_selected],facecolors='none',edgecolors='#202b3d',lw=.55,s=6)
        hit=np.where(values(groups['b'],'at_fault'))[0]
        ax.scatter(hit,np.full_like(hit,10),color='#283c54',marker='|',s=28)
        ax.set(yticks=range(11),yticklabels=[*range(1,11),'Failure'],ylim=(10.7,-.6),
               xticks=[0,99,199,299,399,499],xticklabels=[1,100,200,300,400,500],xlabel='Scenario number',ylabel='Round')
        ax.set_title(rr[0]['method']+'   Selected failures (red) and passes (open circles)',loc='left',fontsize=9)
        fig.colorbar(im,ax=ax,label='Failure priority')
        finish(fig,name)
    def change(ax,rr):
        ax.axhline(0,color='0.5',lw=.7)
        ax.bar(range(len(rr)),values(rr,'change_pp'),color=['#d88355' if float(r['change_pp'])<0 else '#367ead' for r in rr])
        ax.set(xticks=range(len(rr)),xticklabels=[r['tests'] for r in rr],xlabel='Tests',ylabel='Change in AP (pp)')
    fig,axs=axes(1,2,w=8,h=2.7)
    curves(axs[0,0],groups['c'],'pool_tested_pct','coverage_pct')
    axs[0,0].set(xlabel='Tested (%)',ylabel='Coverage (%)')
    axs[0,0].legend(frameon=False,fontsize=6)
    for label in ['before','after']:
        axs[0,1].plot(values(groups['d'],'tests'),values(groups['d'],'ap_'+label+'_pct'),'.-',label=label.capitalize())
    axs[0,1].set(xlabel='Tests',ylabel='Average precision (%)')
    axs[0,1].legend(frameon=False)
    finish(fig,'Fig7c-d')
    fig,axs=axes(1,1,w=4)
    change(axs[0,0],data('Fig_S1'))
    finish(fig,'Fig_S1')
    def replay(ax,rr):
        for label,series in split([r for r in rr if r['final_second']=='1'],'actor').items():
            x,y=values(series,'x_m'),values(series,'y_m')
            main=series[0]['is_ego']=='1'
            c='#197bc0' if main else '#99a8b5'
            ax.plot(x,y,'--',color=c)
            ax.scatter(x[-1],y[-1],color=c,s=12)
            if main:ax.set(xlim=(x[-1]-13,x[-1]+13),ylim=(y[-1]-10,y[-1]+10))
        ax.set(aspect='equal',xlabel='x (m)',ylabel='y (m)')
        ax.set_title(rr[0]['scene_id']+'   Final second',fontsize=9)
    groups=split(data('Fig8'),'panel')
    fig,axs=axes(2,2,w=8,h=2.7)
    for s,rr in split(groups['a'],'scene_id').items():
        axs[0,0].plot(values(rr,'from_collision_s'),values(rr,'distance_to_goal_m'),label=s)
    axs[0,0].axvline(0,c='grey',lw=.6)
    axs[0,0].set(xlabel='Time from contact (s)',ylabel='Distance to goal (m)')
    axs[0,0].legend(frameon=False)
    matrix(fig,axs[0,1],values(groups['b'],'score_0_1').reshape(8,2),
        [r['scene_id'][-3:]+' '+qname[r['objective']] for r in groups['b'][::2]],['Target','CARL-D013'],'Scores',0,1)
    replay(axs[1,0],groups['c']);replay(axs[1,1],groups['d'])
    finish(fig,'Fig8')
    fig,axs=axes(1,1,w=3.5)
    replay(axs[0,0],data('Fig_S3'))
    finish(fig,'Fig_S3')
    groups=split(data('Fig9'),'series')
    fig,axs=axes(1,3,w=8)
    rr=[r for r in groups['primary'] if float(r['cross_confirmed_s'])<=float(r['time_s'])<=float(r['contact_s'])+1e-5]
    for ax,field,label in zip(axs.flat,['ego_speed_m_s','centre_distance_m'],['Ego speed (m/s)','Centre distance (m)']):
        ax.plot(values(rr,'time_s'),values(rr,field),color='#197bc0')
        ax.set(xlabel='Time (s)',ylabel=label,title='S218')
    ax=axs[0,2]
    for model,rr in split(groups['paired'],'model').items():
        rr=[r for r in rr if float(r['time_s'])<=float(r['contact_s'])+1e-5]
        ax.plot(values(rr,'time_s'),values(rr,'centre_distance_m'),label='D03' if model!='Pluto Hybrid' else 'Target')
        ax.scatter(float(rr[-1]['time_s']),float(rr[-1]['centre_distance_m']),s=15)
    ax.set(xlabel='Time (s)',ylabel='Centre distance (m)',title='S134')
    ax.legend(frameon=False)
    finish(fig,'Fig9')
