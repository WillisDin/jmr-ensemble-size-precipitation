"""Generate Fig. 5 from the two archived inputs using Python 3 and Matplotlib."""
from pathlib import Path
import os
import json
import csv
from math import radians, cos, pi
os.environ['MPLBACKEND']='Agg'
import matplotlib as mpl
from matplotlib.collections import LineCollection, PolyCollection
import matplotlib.pyplot as plt
import numpy as np

here=Path(__file__).resolve().parent
with (here.parent/'regional/results/stations.csv').open(encoding='utf-8-sig',newline='') as f:
    sites=list(csv.DictReader(f))
assert len({(r['country'],r['station_id']) for r in sites})==len(sites)==126
assert len({(r['lat'],r['lon']) for r in sites})==126
grid=[(float(r['cell_lat']),float(r['cell_lon'])) for r in sites]
assert len(set(grid))==124 and max(grid.count(t) for t in grid)==2
coast=[np.asarray(v) for v in json.loads((here/'outlines.json').read_text())]
blue='#215e95'
teal='#007765'
orange='#b54212'
dark='#1c3445'
mpl.rcParams.update({'font.size':8,'axes.labelsize':8.2,'xtick.labelsize':7.8,'ytick.labelsize':7.8,
    'xtick.major.size':2.3,'ytick.major.size':2.3,'xtick.major.pad':2.2,'ytick.major.pad':2.5,
    'axes.linewidth':.6,'pdf.fonttype':42,'ps.fonttype':42,'font.family':'DejaVu Sans',
    'axes.edgecolor':'#3d4b57','text.color':'#182b3b','axes.labelcolor':'#172c3c',
    'xtick.color':'#243341','ytick.color':'#243341','path.simplify':False})

# Equirectangular map with true scale at the middle parallel.
xmin,xmax=2.55,15.55
ymin,ymax=47.0,54.15
parallel=(ymax+ymin)/2
w,h=120.,77.
left,bottom,mh=10.8,7.0,68.
mw=mh*(xmax-xmin)*cos(radians(parallel))/(ymax-ymin)
fig=plt.figure(figsize=(w/25.4,h/25.4),dpi=144)
ax=fig.add_axes([left/w,bottom/h,mw/w,mh/h])
ax.set_facecolor('#deedf4')
ax.set_xlim(xmin,xmax)
ax.set_ylim(ymin,ymax)
# The Natural Earth polygons are preclipped well outside the displayed frame.
# Open segments used for filling have no artificial border stroke.
land=[p for p in coast if p[:,0].max()>=xmin and p[:,0].min()<=xmax and
      p[:,1].max()>=ymin and p[:,1].min()<=ymax]
ax.add_collection(PolyCollection(land,facecolors='#fafbf9',edgecolors='none',zorder=0))
xt=[4,6,8,10,12,14]
yt=[48,50,52,54]
ax.set_xticks(xt,[f'{x}°E' for x in xt])
ax.set_yticks(yt,[f'{y}°N' for y in yt])
ax.set_axisbelow('line')
ax.grid(True,color='#cbd7dd',lw=.36,linestyle=(0,(3,3)))
ax.add_collection(LineCollection(land,colors='#6c7f8c',lw=.48,zorder=2))
legend=fig.add_axes([(left+mw+2)/w,0,(w-left-mw-2)/w,1])
legend.set_axis_off()
legend.set_xlim(0,1)
legend.set_ylim(0,h)
for ypos,label in [(65,'Training sites'),(34,'Held-out sites')]:
    legend.text(.01,ypos,label,va='center',ha='left',fontsize=8.1,weight='bold',color=dark)
for group,marker,color,ct,region,ypos,ms in [
        ('NL','s',blue,28,'Netherlands',55,2.90),
        ('DE','o',teal,47,'Germany',44,3.10),
        ('newDE','^',orange,51,'Germany',24,3.75)]:
    subset=[p for p in sites if p['group']==group]
    assert len(subset)==ct
    x,y=np.array([(float(p['lon']),float(p['lat'])) for p in subset]).T
    assert xmin<x.min()<=x.max()<xmax and ymin<y.min()<=y.max()<ymax
    # Use unsnapped station coordinates, including for sites that share a grid cell.
    opts=dict(marker=marker,linestyle='none',mfc=color if marker=='^' else 'white',
              mec='white' if marker=='^' else color,mew=.27 if marker=='^' else .70)
    ax.plot(x,y,ms=ms,snap=False,zorder=3,**opts)
    legend.plot(.066,ypos,ms=ms+1.3,clip_on=False,**opts)
    legend.text(.16,ypos+2.0,region,ha='left',va='center',fontsize=7.9)
    legend.text(.16,ypos-2.0,f'{ct} stations',ha='left',va='center',color='#374e5e',fontsize=7.9)
# The scale bar uses the north–south scale, also the horizontal scale at the middle parallel.
b0,b1=3.25,3.25+(100/(6371.0*pi/180))/cos(radians(parallel))
ax.plot([b0,b1],[47.45,47.45],color=dark,lw=1.05,solid_capstyle='butt')
ax.vlines([b0,b1],47.39,47.51,color=dark,lw=.75)
ax.text((b0+b1)/2,47.62,'100 km',ha='center',va='bottom',fontsize=7.9)
for ext in ['png','pdf','eps']:
    fig.savefig(here/('Fig5.'+ext),dpi=720 if ext=='png' else 360,facecolor='white')
plt.close(fig)
