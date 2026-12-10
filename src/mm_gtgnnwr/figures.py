"""Selected study statistical encodings, accepting user-authorized source tables."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

BLUE='#3B4CC0';RED='#B40426'

def save_figure(figure,stem):
    stem=Path(stem);stem.parent.mkdir(parents=True,exist_ok=True)
    for ext in ['pdf','svg','png']:figure.savefig(stem.with_suffix('.'+ext),dpi=600,facecolor='white',bbox_inches='tight')

def calibration(frame,stem):
    """All supplied observed/predicted pairs, logarithmic counts and1:1 agreement."""
    fig,ax=plt.subplots(figsize=(3.4,3.4));q=ax.hexbin(frame.observed,frame.predicted,gridsize=30,
            mincnt=1,cmap='coolwarm',norm=LogNorm(1),linewidths=0,rasterized=True)
    lo=min(frame.observed.min(),frame.predicted.min());hi=max(frame.observed.max(),frame.predicted.max())
    ax.plot([lo,hi],[lo,hi],color='#333333',linestyle='--',linewidth=.8)
    e=frame.predicted.to_numpy()-frame.observed.to_numpy();y=frame.observed.to_numpy()
    r2=1-(e*e).sum()/np.square(y-y.mean()).sum()
    ax.text(.04,.96,f'R² = {r2:.3f}\nRMSE = {np.sqrt(np.mean(e*e)):.2f} pp\nMAE = {np.mean(abs(e)):.2f} pp',
            transform=ax.transAxes,va='top',fontsize=8)
    ax.set(xlabel='Published prevalence (%)',ylabel='Predicted prevalence (%)',xlim=(lo,hi),ylim=(lo,hi))
    ax.set_box_aspect(1);fig.colorbar(q,ax=ax,label='Count');save_figure(fig,stem);plt.close(fig)

def paired_comparison(scores,stem,primary='MM'):
    """Every paired direction; no truncation or confidence-interval invention."""
    q=scores.pivot(index='case',columns='model',values='rmse');names=[n for n in q if n!=primary]
    fig,ax=plt.subplots(figsize=(5,max(2,len(names)*.28)))
    for j,name in enumerate(names):
        v=q[name]-q[primary];pos=j+(np.arange(len(v))*.61803398875%1-.5)*.35
        ax.scatter(v,pos,s=7,color=BLUE,alpha=.4,linewidths=0)
        lo,med,hi=v.quantile([.25,.5,.75]);ax.plot([lo,hi],[j,j],color='#333333',linewidth=1)
        ax.scatter(med,j,s=18,facecolor='white',edgecolor=RED,zorder=3)
    ax.axvline(0,color='#777777',linewidth=.6);ax.set(yticks=range(len(names)),yticklabels=names,
            xlabel='Comparator minus full-model RMSE (pp)');save_figure(fig,stem);plt.close(fig)
