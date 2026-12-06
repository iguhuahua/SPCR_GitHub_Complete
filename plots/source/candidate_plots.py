"""Candidate comparison and supplementary heterogeneous-result plots only."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT = None
TOPS = ['ER', 'BA', 'WS']
METHODS = ['SPCR', 'NNLS', 'Signal Lasso', 'SINDy']
COLORS = {'SPCR':'#ff7f0e','Closed-only':'#1f77b4','NNLS':'#1f77b4',
          'Signal Lasso':'#2ca02c','SINDy':'#9467bd'}

def plots(summary):
    for name in ['arialbd.ttf','times.ttf','timesbd.ttf']:
        path=Path('C:/Windows/Fonts')/name
        if path.exists():font_manager.fontManager.addfont(path)
    plt.rcParams.update({'font.family':'Liberation Serif','font.size':8.5,'mathtext.fontset':'stix',
        'axes.labelsize':9.5,'axes.labelweight':'bold','xtick.labelsize':8.5,'ytick.labelsize':8.5,
        'axes.linewidth':.75,'lines.linewidth':.95,'xtick.direction':'in','ytick.direction':'in',
        'pdf.fonttype':42,'svg.fonttype':'path','figure.facecolor':'white','savefig.facecolor':'white'})
    def panel(fig,box,label):
        ax=fig.add_axes(box);ax.grid(axis='y',ls=':',lw=.35,color='#cccccc',zorder=0);ax.set_axisbelow(True)
        fig.text(box[0],box[1]+box[3]+.025,'('+label+')',fontfamily='Arial',fontweight='bold',fontsize=10)
        ax.tick_params(width=.6,length=2.5);ax.set_xticks(range(3),TOPS)
        return ax
    def bars(ax,regime,field,labels):
        width=.72/len(labels)
        for j,label in enumerate(labels):
            g=summary[(summary.regime==regime)&(summary.method==label)].set_index('topology').loc[TOPS]
            x=np.arange(3)+(j-(len(labels)-1)/2)*width
            ax.bar(x,g[field+'_mean'],width*.94,color=COLORS[label],alpha=.65,zorder=2,label=label)
            ax.errorbar(x,g[field+'_mean'],yerr=g[field+'_sd'],fmt='none',ecolor='#333333',elinewidth=.65,capsize=2,capthick=.65,zorder=3)
    def save(fig,name):
        for ext in ['pdf','svg']:fig.savefig(OUT/(name+'.'+ext))
        fig.savefig(OUT/(name+'_preview.png'),dpi=180);fig.savefig(OUT/(name+'_600dpi.png'),dpi=600)
        plt.close(fig)
    fig=plt.figure(figsize=(180/25.4,82/25.4))
    for i,(metric,ylabel) in enumerate([('f1_3',r'$F_1^{(3)}$'),('closed_recall','Closed-triple recall'),('nonclosed_recall','Non-closed-triple recall')]):
        ax=panel(fig,[.075+i*.32,.19,.23,.57],'abc'[i]);bars(ax,'homogeneous',metric,['SPCR','Closed-only']);ax.set_ylabel(ylabel);ax.set_ylim(0,1.1);ax.set_yticks([0,.25,.5,.75,1])
    handles,labels=fig.axes[0].get_legend_handles_labels();fig.legend(handles,['SPCR (two-star candidates)','Closed-only candidates'],loc='upper center',bbox_to_anchor=(.5,.98),ncol=2,frameon=False,fontsize=8.5)
    save(fig,'closed_candidate_comparison')
    fig=plt.figure(figsize=(180/25.4,88/25.4))
    for i,(metric,ylabel) in enumerate([('f1_3',r'Third-order $F_1^{(3)}$'),('w3_error','Full-space third-order NRMSE')]):
        ax=panel(fig,[.085+i*.49,.19,.385,.59],'ab'[i]);bars(ax,'heterogeneous',metric,METHODS);ax.set_ylabel(ylabel)
        if i==0:ax.set_ylim(0,1.1);ax.set_yticks([0,.25,.5,.75,1])
    handles,labels=fig.axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.98),ncol=4,frameon=False,fontsize=8.5)
    save(fig,'heterogeneous_weight_comparison')

