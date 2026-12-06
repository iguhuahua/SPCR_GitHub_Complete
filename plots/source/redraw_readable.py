"""Replot the existing result tables; no simulations or inference are run.

Every output is sized for 180-mm inclusion in both manuscripts. Data arrays,
standard deviations and paired confidence intervals are preserved exactly.
"""
from pathlib import Path
import os, json, re
R=Path(os.environ['SPCR_PLOT_OUTPUT'])
os.environ['MPLCONFIGDIR']=str(R/'mpl_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.collections import LineCollection,PathCollection
from matplotlib.ticker import ScalarFormatter,MaxNLocator
from matplotlib import font_manager
from matplotlib.transforms import Bbox

for filename in ['arialbd.ttf','times.ttf','timesbd.ttf']:
    path=Path('C:/Windows/Fonts')/filename
    if path.exists():font_manager.fontManager.addfont(path)

W=180.;CURRENT='';CALLS=[];AUDIT=[]
SAVE=Figure.savefig;ERRORBAR=Axes.errorbar
def errorbar(self,x,y,*args,**kw):
    result=ERRORBAR(self,x,y,*args,**kw)
    CALLS.append({'figure':CURRENT,**{n:None if v is None else np.asarray(v,dtype=float).tolist() for n,v in [('x',x),('y',y),('xerr',kw.get('xerr')),('yerr',kw.get('yerr'))]}})
    if not hasattr(self,'_bounds'):self._bounds=[]
    for n,v in [('x',x),('y',y)]:
        e=kw.get(n+'err')
        if e is not None:
            e=np.asarray(e,dtype=float);v=np.asarray(v,dtype=float)
            lo=v-(e[0] if e.ndim==2 else e);hi=v+(e[1] if e.ndim==2 else e)
            self._bounds.append((n,float(np.min(lo)),float(np.max(hi))))
    return result
Axes.errorbar=errorbar

def pos(fig,ax,x,y,w,h):
    ax.set_axes_locator(None)
    ax.set_position([x/W,y/fig._h,w/W,h/fig._h])

def legend(fig,handles,labels,x,y,ncol=1,size=8.5,loc='upper center',**kw):
    keys=[]
    for h in handles:
        if isinstance(h,Line2D):
            h=Line2D([],[],color=h.get_color(),linestyle=h.get_linestyle(),lw=.95,
                marker=h.get_marker(),markersize=3.8,markerfacecolor=h.get_markerfacecolor(),
                markeredgecolor=h.get_markeredgecolor(),markeredgewidth=.6)
            if h.get_linestyle()=='--':h.set_dashes([2.5,1.5])
        keys.append(h)
    return fig.legend(keys,labels,loc=loc,bbox_to_anchor=(x/W,y/fig._h),
        bbox_transform=fig.transFigure,ncol=ncol,fontsize=size,frameon=False,
        handlelength=1.7,handletextpad=.4,columnspacing=.95,borderaxespad=0,
        borderpad=0,labelspacing=.3,**kw)

def handles_for(ax):
    old=ax.get_legend()
    if old is None:return [],[]
    return list(old.legend_handles),[t.get_text() for t in old.get_texts()]

def panel(fig,ax,label):
    ax.set_title('');ax.set_title('',loc='left');ax.set_title('',loc='right')
    p=ax.get_position()
    return fig.text(p.x0,(p.y1*fig._h+2)/fig._h,'('+label+')',
        family='Arial',fontweight='bold',fontsize=10,ha='left',va='bottom')

def preserve_error_ranges(fig):
    for ax in fig.axes:
        bd=getattr(ax,'_bounds',[])
        if ax.get_yscale()=='log' and any(n=='y' and lo<=0 for n,lo,hi in bd):
            lo=min(lo for n,lo,hi in bd if n=='y');hi=max(hi for n,lo,hi in bd if n=='y')
            span=hi-min(lo,0);ax.set_yscale('linear');ax.set_ylim(min(lo,0)-.04*span,hi+.08*span)
            ax.set_ylabel(ax.get_ylabel().replace(' (log scale)',''))
            f=ScalarFormatter(useMathText=True);f.set_powerlimits((-3,3));ax.yaxis.set_major_formatter(f)
        for n in ['x','y']:
            bounds=[(lo,hi) for dim,lo,hi in bd if dim==n]
            if not bounds:continue
            lo=min(v[0] for v in bounds);hi=max(v[1] for v in bounds)
            limits=ax.get_xlim() if n=='x' else ax.get_ylim()
            if limits[0]<limits[1] and (lo<limits[0] or hi>limits[1]):
                span=max(hi,limits[1])-min(lo,limits[0])
                (ax.set_xlim if n=='x' else ax.set_ylim)(min(lo-.02*span,limits[0]),max(hi+.02*span,limits[1]))

def common(fig):
    plt.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'path','savefig.bbox':None})
    for artist in fig.findobj():
        if isinstance(artist,Text):
            artist.set_fontfamily('Liberation Serif');artist.set_fontsize(8.5)
        elif isinstance(artist,Line2D):
            if artist.get_linestyle() not in ['None','none','',' ']:
                artist.set_linewidth(.95)
            if artist.get_marker() not in [None,'None','none','',' ']:
                artist.set_markersize(3.5);artist.set_markeredgewidth(.6)
        elif isinstance(artist,LineCollection):artist.set_linewidth(.65)
        elif isinstance(artist,PathCollection):
            artist.set_sizes(np.minimum(np.asarray(artist.get_sizes()),16))
            artist.set_linewidths(np.minimum(np.asarray(artist.get_linewidths()),.45))
    allaxes=fig.axes+[child for ax in fig.axes for child in ax.child_axes]
    for ax in allaxes:
        for spine in ax.spines.values():spine.set_linewidth(.75)
        ax.tick_params(axis='both',labelsize=8.5,width=.6,length=2.5,pad=2)
        for tick in ax.get_xticklabels()+ax.get_yticklabels():tick.set_fontweight('normal')
        for axis in [ax.xaxis,ax.yaxis]:
            axis.label.set_fontsize(9.5);axis.label.set_fontweight('bold')
            axis.set_tick_params(which='minor',width=.5,length=1.5)
            axis.get_offset_text().set_fontsize(8)
            if axis is ax.yaxis:
                axis.get_offset_text().set_x(1);axis.get_offset_text().set_ha('right')
        for grid in ax.get_xgridlines()+ax.get_ygridlines():grid.set_linewidth(.35)
        ax.xaxis.labelpad=3;ax.yaxis.labelpad=3

def layout(fig,name):
    fig._h={'main_recovery':128,'parameter_structure_feedback':183,
            'noise_sample_size':143,'perturbation_coverage':83,'cross_topology':157}[name]
    fig.set_size_inches(W/25.4,fig._h/25.4,forward=True)
    legends={ax:handles_for(ax) for ax in fig.axes}
    figkeys=[(list(l.legend_handles),[t.get_text() for t in l.get_texts()]) for l in fig.legends]
    for l in list(fig.legends):l.remove()
    for ax in fig.axes:
        if ax.get_legend():ax.get_legend().remove()
    preserve_error_ranges(fig);common(fig)
    axes=fig.axes
    if name=='main_recovery':
        for ax,box in zip(axes,[(23,77,60,41),(111,77,60,41),(14,22,44,39),(73,22,44,39),(132,22,44,39)]):pos(fig,ax,*box)
        axes[1].set_xlabel(r'$\Delta F_1^{(3)}$ (SPCR $-$ comparator)')
        h,l=figkeys[0];legend(fig,h,l,90,6,ncol=6,loc='lower center')
        for ax in axes[2:]:ax.set_xlabel('Precision / recall')
    elif name=='parameter_structure_feedback':
        # Full-width heatmap, then two rows of two plots. Panel (e)'s paired
        # comparison is given a separate reserved strip instead of covering data.
        boxes=[(28,150,140,22),(16,93,63,34),(111,93,63,34),(16,40,63,33),(111,40,63,33)]
        for ax,box in zip(axes[:5],boxes):pos(fig,ax,*box)
        heat=axes[0];ca=axes[5]
        pos(fig,ca,171,150,2.5,22)
        ca.set_ylabel('');ca.set_yticks([.001,.01,.1,1]);ca.set_yticklabels([r'$10^{-3}$',r'$10^{-2}$',r'$10^{-1}$',r'$1$'])
        ca.tick_params(labelsize=8)
        heat.set_yticklabels([r'$E_{r_0}$',r'$E_B$',r'$\mathrm{NRMSE}_{w^{(2)}}$',r'$\mathrm{NRMSE}_{w^{(3)}}$'],fontsize=8.5)
        heat.set_xticklabels(['SPCR','NNLS','Signal Lasso','SINDy']*3,rotation=40,ha='right',fontsize=8)
        heat.set_xlabel('');heat.tick_params(axis='x',length=0,pad=2)
        for i,t in enumerate(['ER','BA','WS']):heat.text(1.5+4*i,1.08,t,transform=heat.get_xaxis_transform(),ha='center',fontsize=9,fontweight='bold')
        for tx in heat.texts:
            if tx.get_transform()==heat.transData:
                value=float(tx.get_text())
                tx.set_text(f'{value:.3f}' if value>=.001 else r'$'+f'{value/10**np.floor(np.log10(value)):.1f}'+r'\!\times\!10^{'+str(int(np.floor(np.log10(value))))+'}$')
                tx.set_fontsize(7.8)
        h,l=legends[axes[1]];l=['Mean-field','SPCR final'];legend(fig,h,l,48,136,ncol=2,size=8.5)
        axes[1].set_ylabel(r'$E_{r_0}$');axes[1].set_xlabel('Topology')
        h,l=legends[axes[2]];legend(fig,h,l,144,136,ncol=3)
        axes[2].set_ylabel(r'Feedback estimate $\hat B$');axes[2].set_xlabel('Feedback round')
        axes[2].set_xticks([0,2,4,6,8],['Init','2','4','6','8'])
        h,l=legends[axes[3]];legend(fig,h,l,48,26,ncol=2,loc='upper center',size=8.5)
        axes[3].set_xlabel(r'Third-order coefficient NRMSE')
        h,l=legends[axes[4]];legend(fig,h,l,144,83,ncol=3,size=8)
        axes[4].set_xticks([.65,.8,.95]);axes[4].set_yticks([.8,.9,1.0])
        child=axes[4].child_axes[0]
        ch,cl=handles_for(child)
        if child.get_legend():child.get_legend().remove()
        pos(fig,child,111,10,63,15)
        child.set_title('');child.set_ylabel(r'$\Delta$ (pp)',fontsize=8.5)
        child.set_yticks([-8,-4,0,4,8]);child.tick_params(labelsize=8)
        legend(fig,ch,cl,144,30,ncol=2,size=8)
    elif name=='noise_sample_size':
        for i,ax in enumerate(axes):pos(fig,ax,[14,74,134][i%3],[82,20][i//3],42,38)
        h,l=legends[axes[1]];legend(fig,h[:3],l[:3],90,140,ncol=3)
        for i in [1,2,4,5]:
            h,l=legends[axes[i]];p=axes[i].get_position()
            legend(fig,h[3:],l[3:],p.x0*W+24,(p.y1*fig._h)+8.5,ncol=2,size=8)
        for ax in axes[:3]:ax.set_xlabel('SNR (dB)')
        for ax in axes[3:]:ax.set_xlabel(r'Steady-state samples $M$')
        for ax in axes:ax.yaxis.set_major_locator(MaxNLocator(4)) if ax.get_yscale()=='linear' else None
    elif name=='perturbation_coverage':
        for ax,x in zip(axes,[14,74,134]):pos(fig,ax,x,19,42,44)
        h,l=legends[axes[1]];legend(fig,h[:3],['ER','BA','WS'],90,81,ncol=3)
        legend(fig,[h[0],h[3]],['Precision','Recall'],95,72,ncol=2,size=8)
        h,l=legends[axes[2]];legend(fig,[h[0],h[3]],[r'$r_0$ RMSE',r'$B$ error'],155,72,ncol=2,size=8)
        for ax in axes:ax.set_xlabel('Perturbation coverage')
        axes[1].set_ylabel('Precision / recall')
        axes[2].set_ylabel('Parameter error')
    elif name=='cross_topology':
        for i,ax in enumerate(axes):pos(fig,ax,[15,105][i%2],[88,20][i//2],70,44)
        h,l=legends[axes[0]];legend(fig,h,l,90,155,ncol=4)
        h,l=legends[axes[1]];legend(fig,h[4:],l[4:],140,144,ncol=3,size=8)
        h,l=legends[axes[3]];legend(fig,h[4:],l[4:],140,7,ncol=3,size=8,loc='lower center')
        upper=max([1.08]+[hi+.02 for dim,lo,hi in getattr(axes[0],'_bounds',[]) if dim=='y'])
        axes[0].set_ylim(0,upper)
        # Retain every precision/recall operating point when the new data extend
        # beyond the previous figure's manually selected limits.
        points=[np.asarray(collection.get_offsets()) for collection in axes[1].collections if isinstance(collection,PathCollection)]
        if points:
            points=np.concatenate(points)
            axes[1].set_xlim(min(.25,float(points[:,0].min())-.03),1.03)
            axes[1].set_ylim(min(.25,float(points[:,1].min())-.03),1.03)
        for ax in [axes[0],axes[2]]:
            ax.set_xticklabels(['ER','BA','WS','High\nSchool','Karate'],fontsize=8.5)
        axes[0].set_yticks([0,.25,.5,.75,1])
    # Panel letters are the only titles; scientific descriptions remain in captions.
    nmain=5 if name in ['main_recovery','parameter_structure_feedback'] else len(axes)
    for ax,l in zip(axes[:nmain],'abcdef'):panel(fig,ax,l)
    fig.canvas.draw()

def checks(fig,name):
    renderer=fig.canvas.get_renderer();outside=[]
    clipped=[]
    for index,ax in enumerate(fig.axes+[c for a in fig.axes for c in a.child_axes]):
        for dim,lo,hi in getattr(ax,'_bounds',[]):
            limits=ax.get_xlim() if dim=='x' else ax.get_ylim()
            if lo<min(limits)-1e-10 or hi>max(limits)+1e-10:
                clipped.append({'axis':index,'dimension':dim,'extent':[lo,hi],'limits':list(limits)})
    ignored=set()
    for ax in fig.axes+[c for a in fig.axes for c in a.child_axes]:
        for axis,limits in [(ax.xaxis,ax.get_xlim()),(ax.yaxis,ax.get_ylim())]:
            lo,hi=sorted(limits)
            for t in axis.get_major_ticks()+axis.get_minor_ticks():
                if not lo-1e-10<=t.get_loc()<=hi+1e-10:ignored.update([id(t.label1),id(t.label2)])
    for tx in fig.findobj(match=Text):
        if not tx.get_visible() or not tx.get_text() or id(tx) in ignored:continue
        box=tx.get_window_extent(renderer)
        if box.width and box.height and (box.x0<-.5 or box.y0<-.5 or box.x1>fig.bbox.width+.5 or box.y1>fig.bbox.height+.5):outside.append(tx.get_text())
    legend_plot_overlaps=[]
    for leg in fig.legends:
        lb=leg.get_window_extent(renderer)
        for i,ax in enumerate(fig.axes):
            if lb.overlaps(ax.get_window_extent(renderer)):legend_plot_overlaps.append(i)
    AUDIT.append({'figure':name,'width_mm':W,'height_mm':fig._h,'axis_font_pt':9.5,
        'tick_font_pt':8.5,'legend_font_pt':8.5,'panel_font_pt':10,
        'text_outside_canvas':outside,'legend_over_plot_axes':legend_plot_overlaps,'clipped_errorbars':clipped})
    if outside:print('OUTSIDE',name,outside,flush=True)
    if legend_plot_overlaps:print('LEGEND-OVERLAP',name,legend_plot_overlaps,flush=True)
    if clipped:print('CLIPPED-ERRORBARS',name,clipped,flush=True)

def savefig(self,*args,**kw):
    if getattr(self,'_readable_saved',False):return
    self._readable_saved=True
    name=CURRENT
    layout(self,name);checks(self,name)
    for ext in ['pdf','svg']:SAVE(self,R/'figures'/f'{name}.{ext}',bbox_inches=None)
    SAVE(self,R/'figures'/f'{name}_preview.png',dpi=180,bbox_inches=None)
    SAVE(self,R/'figures'/f'{name}_600dpi.png',dpi=600,bbox_inches=None)
    print(name,'saved',flush=True)
Figure.savefig=savefig

import selected,noise,coverage,cross
def selected_save(fig,name):
    fig.savefig(R/'figures'/f'{name}.pdf');plt.close(fig)
selected.save=selected_save
for name,fun in [('parameter_structure_feedback',selected.make_calibration),('main_recovery',selected.make_main),('noise_sample_size',noise.main),('perturbation_coverage',coverage.build_figure_s3),('cross_topology',cross.main)]:
    CURRENT=name;fun()
(R/'rendered_errorbars.json').write_text(json.dumps(CALLS,indent=2))
(R/'style_audit.json').write_text(json.dumps(AUDIT,indent=2))
(R/'selected_values.json').write_text(json.dumps(selected.VALUES,indent=2))
print('Replotted errorbar calls:',len(CALLS),flush=True)
