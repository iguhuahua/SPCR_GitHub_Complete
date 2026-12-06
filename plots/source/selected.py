"""Unified, publication-size vector figures from portable result tables.

Run with Python + matplotlib/numpy/pandas/scipy/Pillow. All dimensions below
are physical millimetres; no tight cropping changes the exported print size.
The data are read only. Simulations and inference are never rerun here.
"""
from pathlib import Path
import os, json, math
ROOT=Path(os.environ['SPCR_PLOT_OUTPUT'])
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'mpl_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap,LogNorm
from matplotlib.patches import Patch
from matplotlib import font_manager
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator,LogLocator,NullFormatter
import numpy as np
import pandas as pd
from scipy.stats import t
from PIL import Image

DATA=Path(os.environ['SPCR_PLOT_TABLES']); OUT=ROOT/'figures'; OUT.mkdir(exist_ok=True)
for name in ['times.ttf','timesbd.ttf','timesi.ttf','timesbi.ttf']:
    path=Path('C:/Windows/Fonts')/name
    if path.exists():font_manager.fontManager.addfont(path)
plt.rcParams.update({
    'font.family':'Liberation Serif','font.size':10,'mathtext.fontset':'stix',
    'axes.labelsize':12,'axes.labelweight':'bold','axes.titlesize':12,'axes.titleweight':'bold',
    'xtick.labelsize':10,'ytick.labelsize':10,'legend.fontsize':9,
    'axes.linewidth':1.5,'lines.linewidth':1.35,'lines.markersize':3.8,
    'xtick.direction':'in','ytick.direction':'in','xtick.major.size':3,
    'ytick.major.size':3,'xtick.major.width':1.2,'ytick.major.width':1.2,
    'axes.labelcolor':'#111111','text.color':'#111111',
    'xtick.color':'#111111','ytick.color':'#111111',
    'axes.edgecolor':'#111111','axes.unicode_minus':True,
    'legend.frameon':True,'legend.framealpha':.95,'legend.edgecolor':'#999999',
    'legend.fancybox':False,'legend.handlelength':1.7,'legend.columnspacing':1.1,
    'legend.handletextpad':.5,'legend.borderaxespad':0,
    'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'path',
    'figure.facecolor':'white','savefig.facecolor':'white','savefig.transparent':False,
    'axes.formatter.useoffset':False,'figure.max_open_warning':0,
})
W=180.; EXPORT_SCALE=2.; MM=1/25.4; T9=float(t.ppf(.975,9))
TOPS=['ER','BA','WS']; METHODS=['SPCR','NNLS','Signal Lasso','SINDy']
MC={'SPCR':'#FF7F0E','NNLS':'#1F77B4','Signal Lasso':'#2CA02C','SINDy':'#9467BD'}
TC={'ER':'#1F77B4','BA':'#D62728','WS':'#2CA02C'}
MARK={'SPCR':'D','NNLS':'o','Signal Lasso':'s','SINDy':'^'}
TM={'ER':'o','BA':'s','WS':'^','HIGH_SCHOOL_3':'D','KARATE':'P'}
NAMES={'ER':'ER','BA':'BA','WS':'WS','HIGH_SCHOOL_3':'High School','KARATE':'Karate'}
RAW={'Closed-loop':'SPCR','HO-NNLS-Balanced':'NNLS','HO-Signal-Lasso-Balanced':'Signal Lasso','Full-Joint-HO-SINDy-Balanced':'SINDy'}
MAIN=pd.read_csv(DATA/'main_replicates.csv')
NOFB=pd.read_csv(DATA/'no_structure_feedback.csv')
HISTORY=pd.read_csv(DATA/'calibration_history.csv')
NOISE=pd.read_csv(DATA/'noise_summary.csv')
SAMPLE=pd.read_csv(DATA/'sample_size_replicates.csv')
COVER=pd.read_csv(DATA/'coverage_summary.csv')
CROSS=pd.read_csv(DATA/'cross_topology_replicates.csv');CROSS['method']=CROSS.method.map(RAW)

VALUES=[]; AUDIT=[]



def ci(v):
    a=np.asarray(v,dtype=float)
    assert len(a)==10
    return float(a.mean()),float(a.std(ddof=1))

def paired_ci(v):
    a=np.asarray(v,dtype=float)
    assert len(a)==10
    return float(a.mean()),float(t.ppf(.975,9)*a.std(ddof=1)/np.sqrt(10))

def vals(top,method,metric):
    return MAIN[(MAIN.topology==top)&(MAIN.method==method)].sort_values('seed')[metric].to_numpy()

def record(fig,panel,key,x,mean,half):
    VALUES.append({'figure':fig,'panel':panel,'series':key,'x':np.asarray(x).tolist(),
                   'mean':np.asarray(mean).tolist(),'error_half_width':np.asarray(half).tolist()})








def make_main():
    import original_figure_style as fs
    import reference_equal_panels as layout
    fs.apply_style();plt.rcParams.update({'savefig.bbox':None,'pdf.fonttype':42,'svg.fonttype':'path'})
    fig,axes=layout.create_equal_panel_axes();fig._name='main_recovery'
    fig._height_mm=fig.get_figheight()*25.4/EXPORT_SCALE
    a,b=axes[:2]
    for ax,title in zip([a,b],['(a) Reconstruction accuracy','(b) Paired differences']):
        ax.set_title(title,fontweight='bold',fontsize=12);fs.finish_axis(ax,'x')
    for ax in [a,b]:
        ax.set_yticks([2,1,0],TOPS);ax.set_ylim(-.5,2.5)
    a.set_xlim(.38,1.04);a.set_xticks([.4,.6,.8,1]);a.set_xlabel(r'Third-order $F_1^{(3)}$')
    b.set_xlim(-.035,.46);b.set_xticks([0,.1,.2,.3,.4]);b.set_xlabel(r'$\Delta F_1^{(3)}$ (SPCR $-$ comparator)')
    b.axvline(0,color='#79858D',ls='--',lw=.8)
    for k,top in enumerate(TOPS):
        for j,m in enumerate(METHODS):
            y=2-k+(.225-.15*j)
            avg,half=ci(vals(top,m,'f1_3'))
            a.errorbar(avg,y,xerr=half,fmt=MARK[m],color=MC[m],capsize=2,elinewidth=.7,ms=3.8,mew=.65)
            record('main_recovery','a',top+':'+m,[k],[avg],[half])
            if m!='SPCR':
                avg,half=paired_ci(vals(top,'SPCR','f1_3')-vals(top,m,'f1_3'))
                b.errorbar(avg,y,xerr=half,fmt=MARK[m],color=MC[m],capsize=2,elinewidth=.7,ms=3.8,mew=.65)
                record('main_recovery','b',top+':'+m,[k],[avg],[half])
    for k,top in enumerate(TOPS):
        ax=axes[k+2];ax.set_title(f'({chr(99+k)}) {top}: precision and recall',fontsize=12,fontweight='bold');fs.finish_axis(ax,'x')
        ax.set_xlim(.25,1.04);ax.set_xticks([.3,.5,.7,.9,1]);ax.set_ylim(-.5,3.5)
        ax.set_yticks([])
        for j,m in enumerate(METHODS):
            for n,metric in enumerate(['precision_3','recall_3']):
                avg,half=ci(vals(top,m,metric));y=3-j+(.105 if n==0 else -.105)
                ax.errorbar(avg,y,xerr=half,fmt=MARK[m],color=MC[m],mfc=MC[m] if n==0 else 'white',
                            ms=3.4,mew=.7,capsize=1.7,elinewidth=.65)
                record('main_recovery','cde'[k],top+':'+m+':'+metric,[j],[avg],[half])
    handles=[Line2D([],[],color=MC[m],marker=MARK[m],lw=0,markersize=4,label=m) for m in METHODS]
    handles += [Line2D([],[],marker='o',color='#5A6770',lw=0,mfc='#5A6770' if i==0 else 'white',label=label,ms=4) for i,label in enumerate(['Precision','Recall'])]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.006),ncol=6,fontsize=9)
    positions=[list(ax.get_position().bounds) for ax in axes]
    reference=json.loads((ROOT/'figure3_reference_geometry.json').read_text())['positions']
    assert np.allclose(positions,reference,atol=1e-12)
    (ROOT/'figure2_reference_geometry.json').write_text(json.dumps({'layout':'same five equal plotting areas as Figure 3','matches_figure3_positions':True,'panel_labels':list('abcde'),'positions':positions,'source_width_mm':fig.get_figwidth()*25.4,'source_height_mm':fig.get_figheight()*25.4},indent=2))
    save(fig,'main_recovery')

def make_calibration():
    import reference_parameter_panels as par
    import reference_feedback_panels as feed
    import reference_equal_panels as layout
    import original_figure_style as fs
    fs.apply_style()
    plt.rcParams.update({'savefig.bbox':None,'pdf.fonttype':42,'svg.fonttype':'path'})
    fig,axes=layout.create_equal_panel_axes()
    # Preserve all normalized positions and the aspect ratio from the specified original.
    ratio=fig.get_figheight()/fig.get_figwidth()
    fig._height_mm=fig.get_figheight()*25.4/EXPORT_SCALE;fig._name='parameter_structure_feedback'
    reverse={v:k for k,v in RAW.items()};rows=[]
    for _,row in MAIN.iterrows():
        rows.append({'topology':row.topology,'seed':int(row.seed),'method':reverse[row.method],
            'r0_relative_rmse':row.baseline_error,'r0_relative_rmse_mf':row.initial_baseline_error,
            'B_relative_error':row.B_error,'theta2_full_nrmse':row.w2_error,'theta3_full_nrmse':row.w3_error,'f1_3':row.f1_3})
    slot=axes[0].get_position().frozen();par.plot_heatmap(rows,axes[0]);axes[0].set_position(slot)
    ca=axes[0].collections[0].colorbar.ax
    ca.set_position((slot.x1+.10/fig.get_figwidth(),slot.y0,.13/fig.get_figwidth(),slot.height))
    par.plot_r0_before_after(rows,axes[1])
    ax=axes[2]
    for top in TOPS:
        q=HISTORY[HISTORY.topology==top].groupby('round').B.mean()
        ax.plot(q.index,q.values,color=TC[top],marker=TM[top],ms=4,lw=1.35,label=top)
        record(fig._name,'c',top,q.index,q.values,np.zeros(len(q)))
    ax.axhline(1,color='#777777',ls='--',lw=.8);ax.axvline(3,color='#777777',ls='--',lw=.8)
    ax.set_xticks(range(9),['Init']+list(map(str,range(1,9))))
    ax.set_xlabel('Feedback stage');ax.set_ylabel(r'Shared-parameter estimate $\hat B$')
    ax.set_title(r'Eight-round correction trajectory of $B$');fs.finish_axis(ax)
    ax.legend(loc='lower right',ncol=3,fontsize=8.5,columnspacing=.8)
    par.plot_error_f1(rows,axes[3]);axes[3].axvline(1,color='#888888',ls='--',lw=.7)
    structure=[];trials={};effects={}
    for top in TOPS:
        for kind,df in [(feed.FULL,MAIN[(MAIN.topology==top)&(MAIN.method=='SPCR')]),(feed.OFF,NOFB[NOFB.topology==top])]:
            for _,r in df.iterrows():
                rr={'topology':top,'seed':int(r.seed),'method':kind,'precision_3':float(r.precision_3),'recall_3':float(r.recall_3)}
                structure.append(rr);trials[top,int(r.seed),kind]=rr
        for metric in ['precision_3','recall_3']:
            old=NOFB[NOFB.topology==top].sort_values('seed')[metric].to_numpy();mean,half=paired_ci(vals(top,'SPCR',metric)-old)
            effects[top,metric]={'mean_gain':mean,'ci_low':mean-half,'ci_high':mean+half}
            record(fig._name,'e',top+':'+metric,[TOPS.index(top)],[100*mean],[100*half])
        for kind,df in [('SPCR',MAIN[(MAIN.topology==top)&(MAIN.method=='SPCR')]),('Without feedback',NOFB[NOFB.topology==top])]:
            x,ex=ci(df.recall_3);y,ey=ci(df.precision_3)
            record(fig._name,'e_absolute',top+':'+kind+':precision',[x],[y],[ey])
            record(fig._name,'e_absolute',top+':'+kind+':recall',[0],[x],[ex])
    feed.plot_absolute_structure_feedback(axes[4],structure)
    axes[4].set_title('Structure feedback: precision and recall')
    layout.add_feedback_inset(axes[4],trials,effects)
    for label,ax in zip('abcde',axes):fs.set_title(ax,f'({label})',ax.get_title())
    table=np.array([[vals(top,m,field).mean() for top in TOPS for m in METHODS] for field in ['baseline_error','B_error','w2_error','w3_error']])
    record(fig._name,'a','heatmap',range(12),table,np.zeros_like(table))
    for top in TOPS:
        q=MAIN[(MAIN.topology==top)&(MAIN.method=='SPCR')].sort_values('seed')
        for kind,col in [('initial','initial_baseline_error'),('final','baseline_error')]:
            record(fig._name,'b',top+':'+kind,q.seed,q[col],np.zeros(len(q)))
        for m in METHODS:
            x=vals(top,m,'w3_error');y=vals(top,m,'f1_3');record(fig._name,'d',top+':'+m,x,y,np.zeros(len(x)))
    fig.canvas.draw();dimensions=[(ax.get_position().width,ax.get_position().height) for ax in axes]
    assert np.allclose(dimensions,dimensions[0],atol=1e-10)
    (ROOT/'figure3_reference_geometry.json').write_text(json.dumps({'reference_layout':'compact five equal plotting areas; original subplot aspect ratios preserved','all_five_plotting_areas_equal':True,'a_to_b_width_ratio':dimensions[0][0]/dimensions[1][0],'a_to_b_height_ratio':dimensions[0][1]/dimensions[1][1],'positions':[list(ax.get_position().bounds) for ax in axes],'reference_function_preserved':False,'compact_gaps_authorized':True},indent=2))
    save(fig,'parameter_structure_feedback')





def save(fig, name):
    fig.savefig(OUT / (name + '.pdf'))
    plt.close(fig)
