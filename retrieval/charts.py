"""Draw the six figures from the anonymized course tables."""
from pathlib import Path
import csv
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'summary'
OUT = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'figures'
OUT.mkdir(parents=True, exist_ok=True)
D = ['mooc','junyi','ednet']
N = ['MOOCCube','Junyi','EdNet']
ink, teal, rust, blue, muted, grid = '#173349','#00766C','#B84B24','#3259A0','#496272','#D3DFE3'
colors = [teal, rust, blue]
plt.rcParams.update({'font.family':['DejaVu Sans','Noto Sans CJK SC'], 'font.size':9.5,
 'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.edgecolor':grid,
 'axes.labelcolor':ink,'text.color':ink,'xtick.color':muted,'ytick.color':muted,
 'xtick.major.size':0,'ytick.major.size':0,'svg.fonttype':'path','svg.hashsalt':'retrieval'})
def rows(file,ds,**kw):
    with (DATA/(file+'.csv')).open() as f:
        return [r for r in csv.DictReader(f) if r['dataset']==ds and all(r[k]==str(v) for k,v in kw.items())]
def one(*a,**kw):
    r,=rows(*a,**kw)
    return r
def save(fig, name):
    fig.savefig(OUT/(name+'.svg'),metadata={'Date':None})
    fig.savefig(OUT/(name+'.png'),dpi=350)
    plt.close(fig)
def paths():
    fig=plt.figure(figsize=(7.1,2.10))
    ax=fig.add_axes([0,0,1,1],xlim=(0,100),ylim=(0,32))
    ax.axis('off')
    def box(x,y,w,t,small,c):
        ax.add_patch(FancyBboxPatch((x,y-4.7),w,9.4,boxstyle='round,pad=.06,rounding_size=.7',edgecolor=c,facecolor=c+'09',lw=.9))
        ax.text(x+w/2,y+1.8,t,ha='center',va='center',color=c,weight='bold',fontsize=10)
        ax.text(x+w/2,y-1.9,small,ha='center',va='center',fontsize=8.6)
    def line(x,y,x2,y2):
        ax.annotate('',xy=(x2,y2),xytext=(x,y),arrowprops=dict(arrowstyle='-|>',lw=1,color=muted,shrinkA=1,shrinkB=1))
    box(.5,15.5,18,'当前请求','历史图 H 与上下文',ink)
    box(24,23.7,49,'一次决策','立即选择   不加工具  /  L  /  S  /  L + S',blue)
    box(24,7.3,20.5,'两步决策','停止或先选一个工具',teal)
    box(51,7.3,22,'查看第一份结果','决定是否追加另一个',teal)
    box(79,15.5,20.5,'共享排序器','按所选组合输出前十',ink)
    line(18.5,15.5,24,23.7);line(18.5,15.5,24,7.3)
    line(73,23.7,79,15.5);line(73,7.3,79,15.5);line(44.5,7.3,51,7.3)
    ax.text(47.75,10.1,'已调',ha='center',fontsize=8,color=teal)
    ax.plot([34,34,74],[12.1,15.6,15.6],lw=.85,color=muted)
    line(74,15.6,79,15.6)
    ax.text(55,16.4,'首步即停，直接使用 H',color=muted,va='bottom',ha='center',fontsize=8.3)
    save(fig,'paths')
def profile():
    fig,axes=plt.subplots(1,3,figsize=(7.1,1.68))
    fig.subplots_adjust(left=.14,right=.995,top=.74,bottom=.05,wspace=.13)
    for k,(ax,title) in enumerate(zip(axes,['目标含多个物品','目标含目录外物品','最活跃一成用户的请求占比'])):
        ax.set_title(title,fontsize=9.3,color=ink,pad=8)
        for i,ds in enumerate(D):
            p,d=one('profile',ds),one('datasets',ds)
            v=[int(p['multi_target'])/int(d['resolved']),float(d['cold_query']),float(p['top10_share'])][k]*100
            ax.barh(2-i,100,color='#EAF0F2',height=.44)
            ax.barh(2-i,v,color=colors[i],height=.44)
            ax.text(129,2-i,f'{v:.2f}%',ha='right',va='center',fontsize=8.7)
        ax.set(xlim=(0,130),ylim=(-.55,2.55),xticks=[],yticks=[2,1,0],yticklabels=N if not k else ['']*3)
        ax.spines['bottom'].set_visible(False)
    save(fig,'profile')
def lines(price=False):
    fig,axes=plt.subplots(1,3,figsize=(7.1,1.99 if price else 1.74))
    fig.subplots_adjust(left=.056,right=.98,top=.81,bottom=.29 if price else .19,wspace=.30)
    for i,(ax,ds) in enumerate(zip(axes,D)):
        ax.set_title(N[i],fontweight='bold',color=ink,fontsize=10,pad=5)
        ax.grid(axis='y',lw=.6,color=grid)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8.4)
        if price:
            for name,c,m in [('Agent',teal,'o'),('Commit',blue,'s')]:
                data=[r for r in rows('policies',ds,method=name,seed=1729) if r['price_L']==r['price_S']]
                ax.plot([float(r['price_L'])*1000 for r in data],[float(r['calls']) for r in data],
                        color=c,marker=m,ms=3.8,lw=1.4,ls='-' if name=='Agent' else '--')
            ax.axvline(5,ls=':',lw=.9,color=rust)
            ax.set(ylim=(-.04,2.07),xlim=(-1,41),xticks=[0,5,10,20,30,40],yticks=[0,1,2])
        else:
            ce=[float(r['ce']) for r in rows('training',ds)]
            ax.plot(range(1,17),ce,color=colors[i],lw=1.6)
            ax.scatter([1,16],[ce[0],ce[-1]],color=colors[i],s=18)
            ax.set(ylim=(0,8.45),xticks=[1,4,8,12,16],yticks=[0,2,4,6,8])
            ax.text(15.7,ce[-1]+.55,f'{ce[-1]:.2f}',ha='right',va='bottom',color=colors[i],fontsize=9)
    if price:
        fig.legend(axes[0].lines[:2],['两步决策','一次决策'],ncol=2,frameon=False,loc='lower center',bbox_to_anchor=(.5,-.04))
    save(fig,'prices' if price else 'training')
def forest(ridge=False):
    fig,axes=plt.subplots(1,2,figsize=(7.1,1.86))
    fig.subplots_adjust(left=.15,right=.986,bottom=.19,top=.78,wspace=.16)
    for i,ax in enumerate(axes):
        ax.set_title((['原用户','换用户重训'] if ridge else ['两步决策 − 固定双调','两步决策 − 一次决策'])[i],fontsize=10.2,color=ink,pad=7)
        ax.grid(axis='x',color=grid,lw=.6)
        ax.axvline(0,color=muted,lw=.9)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=9)
        for j,ds in enumerate(D):
            if ridge:
                r=one('ablation',ds+('2' if i else ''),method='Ridge')
                v,l,h=[-1000*float(r[k]) for k in ('delta','hi95','lo95')]
            else:
                r=one('contrasts',ds,seed=1729,base=['Both','Commit'][i],method='Agent')
                v,l,h=[1000*float(r[k]) for k in ('delta','lo_adj','hi_adj')]
            c=[teal,blue][i]
            ax.errorbar(v,2-j,xerr=[[v-l],[h-v]],color=c,lw=1.55,capsize=3,fmt='o' if not i else 's',ms=5.2)
            ax.text(v,2-j+.24,f'{v:+.3f}'.replace('-','−'),color=c,ha='center',fontsize=8.6)
        ax.set(ylim=(-.44,2.68),yticks=[2,1,0],yticklabels=N if not i else ['']*3)
        if ridge:ax.set(xlim=(-1.15,2.55),xticks=[-1,0,1,2])
        else:ax.set(xlim=(-1.25,6.15),xticks=[-1,0,1,2,3,4,5,6])
    save(fig,'ridge' if ridge else 'forest')
if __name__=='__main__':
    paths()
    profile()
    lines()
    lines(True)
    forest()
    forest(True)
