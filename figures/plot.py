"""JMR production figures, 120 mm wide. From figures/, run python -B plot.py.
Requires Python 3.12 with matplotlib, numpy and pandas. Use the supplied
outlines.json (Natural Earth 1:10m), mechanism/, events/ and package/tables/.
All scientific inputs are local. PNG files are 720 dpi. PDF and EPS are vector.
"""
from pathlib import Path
import os
os.environ['MPLBACKEND']='Agg'
import numpy as np,pandas as pd,json
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm,ListedColormap
from matplotlib.collections import LineCollection
mpl.rcParams.update({'font.size':8.0, 'axes.labelsize':8.2,'axes.titlesize':8.2,
    'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,
    'legend.fontsize':7.8,'xtick.labelsize':7.8,'ytick.labelsize':7.8,
    'xtick.major.size':2.3,'ytick.major.size':2.3,'xtick.major.pad':2.2,
    'ytick.major.pad':2.5,'axes.linewidth':.6,'pdf.fonttype':42,'ps.fonttype':42,
    'font.family':'DejaVu Sans','axes.edgecolor':'#3d4b57','text.color':'#182b3b',
    'axes.titlecolor':'#152935','axes.labelcolor':'#172c3c','xtick.color':'#243341',
    'ytick.color':'#243341','legend.handletextpad':.5, 'legend.handlelength':1.8,
    'legend.columnspacing':1.6,'axes.labelpad':3.2,'axes.unicode_minus':True})
def canvas(h):
    return plt.figure(figsize=(120/25.4,h/25.4),dpi=144)
def panel(fig,left,bottom,width,height):
    fh=fig.get_size_inches()[1]*25.4
    return fig.add_axes([left/120,bottom/fh,width/120,height/fh])
def save(fig,name):
    for ext in ('png','pdf','eps'):
        fig.savefig(f'{name}.{ext}',dpi=720 if ext=='png' else 360,facecolor='white')
    plt.close(fig)
def grid(ax):
    ax.grid(axis='y',lw=.44,color='#d6dfe5')
    ax.set_axisbelow(True)
def label(ax,s):
    ax.set_title(s,loc='left',pad=5.2)
blue='#215e95';orange='#b54212';teal='#007765';dark='#1c3445';purple='#684c8f'
base=Path('../package');scores=base/'tables';ev=Path('../events')
C=pd.read_csv('../mechanism/size.csv')
fig=canvas(108)
for j,h in enumerate([24,48]):
    xx=16.7+j*55.05
    ax=panel(fig,xx,59,46.4,34.3);grid(ax)
    for k,l,c,marker in [('csg','CSG',dark,'o'),('adj','Raw, adjusted',teal,'s'),('emp','Raw, empirical',orange,'^')]:
        a=C[(C.lead==h)&(C.metric==k)]
        ax.plot(np.r_[a.n,51],np.r_[a.change*1e3,0],color=c,marker=marker,lw=1.16,ms=3.4,label=l)
    label(ax,'('+['a','b'][j]+f') +{h} h   Change in loss')
    ax.set_xlim(.4,54);ax.set_ylim(-1.4,15.6);ax.set_yticks([0,4,8,12]);ax.set_xticks([5,11,21,31,41,51])
    if j==0:
        ax.set_ylabel('ΔLoss (10⁻³ mm)',fontsize=10.6)
        fig.legend(*ax.get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.53,.999))
    ax=panel(fig,xx,11.7,46.4,34.9);grid(ax)
    for k,l,c,marker in [('d_adj','Adjusted',teal,'s'),('d_emp','Empirical',orange,'^')]:
        a=C[(C.lead==h)&(C.metric==k)]
        d=pd.read_csv('../points/intervals.csv')
        d=d[(d.lead==h)&(d.metric==k)].sort_values('n')
        y=d.D.to_numpy()*1000
        ci=np.stack([y-1000*d.lo.to_numpy(),1000*d.hi.to_numpy()-y])
        ax.errorbar(d.n+(-.85 if k=="d_adj" else .85),y,yerr=ci,capsize=1.9,elinewidth=.82,capthick=.8,color=c,marker=marker,lw=1.06,ms=3.1,label=l)
    ax.set_xlim(.4,54);ax.set_ylim(-17.7,8.1);ax.set_yticks([-15,-10,-5,0,5]);ax.set_xticks([5,11,21,31,41,51])
    ax.axhline(0,c=dark,lw=.66,ls='--')
    if j==0:ax.set_ylabel('CSG − raw (10⁻³ mm)',fontsize=10.6)
    ax.set_xlabel('Number of members')
    label(ax,'('+['c','d'][j]+f') +{h} h   Score difference')
save(fig,'Fig1')
u=pd.read_csv(scores/'unrestricted.csv');u=u[(u.lead==48)&(u.removed=='episode')].copy()
fig=canvas(89)
A=[panel(fig,16.5,43,101.5,36),panel(fig,16.5,11.6,101.5,25.5)]
ix=np.arange(1,117)
d=np.where(u.start=='2018-08-10')[0][0];k=np.where(u.start=='2017-01-12')[0][0]
for ax in A:
    grid(ax);ax.set_xlim(-2,119)
    for t in (d,k):ax.axvspan(ix[t]-1,ix[t]+1,color='#fbefdd',lw=0)
ax=A[0]
for name,l,c,mark in [('full_delta','51 members',blue,'o'),('mean_subset_delta','11 members',orange,'^'),('mean_shift','Change in difference',teal,'s')]:
    ax.scatter(ix,u[name]*1000,s=5,color=c,marker=mark,label=l,linewidth=0)
ax.axhline(0,ls='--',lw=.7,c=dark)
ax.set_ylabel('Difference (10⁻³ mm)',fontsize=10.6);ax.set_ylim(-1.64,2.1);ax.set_yticks(np.arange(-1.5,2.1,.5));ax.set_xticks([])
ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.025),frameon=False,handletextpad=.15,handlelength=1.2,markerscale=1.7,columnspacing=1.05)
ax=A[1];ax.scatter(ix,u.opposite_to_full,s=5,lw=0,c=purple)
for t,txt,pos in [(d,'10–11 Aug 2018',(51,22)),(k,'12–15 Jan 2017',(14,39))]:
    ax.scatter(ix[t],u.opposite_to_full.iloc[t],s=18,c=orange,zorder=3)
    ax.annotate(txt,(ix[t],u.opposite_to_full.iloc[t]),xytext=pos,arrowprops=dict(arrowstyle='-',color=orange,lw=.72),fontsize=8,va='center')
ax.set_ylim(-9,107);ax.set_yticks([0,25,50,75,100]);ax.set_ylabel('Reversals per 100')
ax.set_xticks([1,20,40,60,80,100,116]);ax.set_xlabel('Omitted episode in chronological order')
for i,ax in enumerate(A):ax.text(0.0,1.084 if i==0 else 1.054,['(a)','(b)'][i],weight='bold',transform=ax.transAxes)
save(fig,'Fig2')
sites=pd.read_csv(ev/'results/target_station.csv')
w=pd.read_csv(ev/'results/dutch_windows.csv')
kn=pd.read_csv(ev/'results/knmi_hourly.csv')
dates=['2017-01-13','2018-08-10'];stamps=['12 Jan 2017','9 Aug 2018']
fig=canvas(96)
for i,date in enumerate(dates):
    xx=12.6+54.8*i
    ax=panel(fig,xx,63,49.45,26.3);grid(ax)
    v=kn[kn.date==date].copy()
    a=(pd.to_datetime(v.utc)-pd.to_datetime(date)).dt.total_seconds()/3600
    ax.axvspan(-6,0,color='#fff0d8',zorder=0)
    ax.bar(a-.5,v.precip_mm,width=.9,color=dark)
    ax.set_xticks([-24,-18,-12,-6,0,6,12,18],['00','06','12','18','00','06','12','18'])
    ax.set_xlim(-24,18);ax.set_ylim(0,4.2);ax.set_yticks([0,1,2,3,4])
    label(ax,'('+['a','b'][i]+')  '+['12–13 Jan 2017','9–10 Aug 2018'][i]+' (UTC)')
    if i==0:ax.set_ylabel('Hourly total (mm)')
    ax=panel(fig,xx,19,49.45,31);grid(ax)
    v=w[w.date==date]
    ax.axvspan(-6,0,color='#fff0d8',zorder=0)
    z=v[v.lead==48]
    ax.plot(z.offset_h-3,z.obs_mm,'o-',lw=1.25,color=dark,ms=3.5,label='Observed')
    for h,c,m,dx in [(24,blue,'s',-.48),(48,orange,'^',.48)]:
        t=v[v.lead==h];x=t.offset_h-3+dx
        ax.vlines(x,t.q10_mm,t.q90_mm,lw=.95,color=c)
        ax.plot(x,t.ens_mean_mm,marker=m,c=c,ms=3.3,lw=1.0,label=f'+{h} h run')
    if i==0:ax.set_ylabel('Six-hour total (mm)')
    ax.set_xticks([-21,-15,-9,-3,3,9,15],['06','12','18','00','06','12','18']);ax.set_xlabel('End of interval (UTC)')
    ax.set_xlim(-24,18);ax.set_ylim(-1.0,20);ax.set_yticks([0,5,10,15,20])
    label(ax,'('+['c','d'][i]+')  '+['13 Jan','10 Aug'][i]+'   00 UTC target')
fig.legend(*ax.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.52,0),ncol=3,frameon=False)
save(fig,'Fig3')
out=json.loads(Path('outlines.json').read_text())
def coast(ax,clr='#677680'):
    ax.add_collection(LineCollection(out,colors=clr,lw=.40,zorder=1))
fig=canvas(106)
cmap=ListedColormap(['#f3f5f4','#c8e5ea','#82bfcd','#2b93a1','#135b89','#483979','#992652'])
bins=[0,1,3,5,8,12,16,24];norm=BoundaryNorm(bins,cmap.N,clip=True)
for i,d in enumerate(dates):
    for j,(h,key,name) in enumerate([(48,'obs_mm','Observed'),(48,'ens_mean_mm','+48 h'),(24,'ens_mean_mm','+24 h')]):
        ax=panel(fig,15.6+35.1*j,65.2-i*43.1,32.2,35.0)
        v=sites[(sites.date==d)&(sites.country=='netherlands')&(sites.lead==h)]
        coast(ax);im=ax.scatter(v.longitude,v.latitude,c=v[key],s=15.5,edgecolor='#273e53',linewidths=.40,norm=norm,cmap=cmap,zorder=2)
        ax.set_xlim(3.12,7.45);ax.set_ylim(50.72,53.64);ax.set_aspect(1.61)
        ax.set_xticks([4,5,6,7],['4°E','5°E','6°E','7°E'] if i else [])
        ax.set_yticks([51,52,53],['51°N','52°N','53°N'] if j==0 else [])
        if j==0:ax.set_ylabel(['13 Jan 2017','10 Aug 2018'][i],labelpad=3.0,weight='bold')
        label(ax,f'({"abcdef"[i*3+j]})  '+name)
        for sp in ax.spines.values():sp.set_visible(True)
fig.colorbar(im,cax=panel(fig,24,12,86,3.6),orientation='horizontal',extend='max',ticks=bins).set_label('Six-hour precipitation (mm)',labelpad=2)
save(fig,'Fig4')
fig=canvas(111)
for i,d in enumerate(dates):
    a=np.load(ev/f'data/era5_{d}.npz')
    for j,k in enumerate([2,4]):
        ax=panel(fig,13.15+55.1*j,64.75-45.35*i,46.2,39.8)
        coast(ax,'#334453')
        lon=a['longitude'];lat=a['latitude']
        v=a['msl'][k]/100
        im=ax.contourf(lon,lat,a['tcwv'][k],levels=np.arange(4,46,4),cmap=ListedColormap(plt.get_cmap('YlGnBu')(np.linspace(.05,.68,12))),extend='both',zorder=0)
        lines=ax.contour(lon,lat,v,levels=np.arange(976,1040,4),colors='#2d2b2b',linewidths=.65,zorder=2)
        ax.set_xlim(-6,12);ax.set_ylim(46,56);ax.set_aspect(1.55)
        ax.set_xticks([-5,0,5,10],['5°W','0°','5°E','10°E'] if i==1 else [])
        ax.set_yticks([47,50,53,56],['47°N','50°N','53°N','56°N'] if j==0 else [])
        for sp in ax.spines.values():sp.set_visible(True)
        label(ax,f'({"abcd"[i*2+j]})  '+[stamps[i]+' 18 UTC',['13 Jan 2017','10 Aug 2018'][i]+' 00 UTC'][j])
        positions=[[(0.4,49.2),(3.6,48.85),(8.8,49.9)],[(-1.7,52.5),(7.4,53.6),(5.1,50.6)], [(-3.5,51.0),(9.2,52.7)],[(-2.6,52.3),(-2.6,49.8),(8.3,53.6)]][2*i+j]
        for tx in ax.clabel(lines,fontsize=7.4,inline=False,fmt='%d',manual=positions):
            xx,yy=tx.get_position()
            if not (-4.3<xx<10.2 and 47<yy<55.1):tx.set_visible(False)
            tx.set_bbox(dict(facecolor='white',edgecolor='none',pad=.35))
fig.colorbar(im,cax=panel(fig,19,10.3,87,2.8),orientation='horizontal').set_label('Total column water vapor (kg m⁻²)',fontsize=10.6,labelpad=1.5)
save(fig,'FigS1')
