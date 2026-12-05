"""Self-contained Matplotlib schematic for Supporting Figure S5 (Physical Diagnostic Framework)."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, PathPatch, Rectangle
from matplotlib.path import Path as MPath

HERE = Path(__file__).resolve().parent
OUT = HERE / 'figures'

def main() -> None:
    OUT.mkdir(exist_ok=True)
    for _font in Path('/mnt/c/Windows/Fonts').glob('times*.ttf'):
        font_manager.fontManager.addfont(str(_font))
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':8,'mathtext.fontset':'custom','mathtext.rm':'Times New Roman','mathtext.it':'Times New Roman:italic','mathtext.bf':'Times New Roman:bold','mathtext.sf':'Times New Roman','mathtext.cal':'Times New Roman','mathtext.tt':'Times New Roman','mathtext.fallback':'stix','svg.fonttype':'none','pdf.fonttype':42,'savefig.dpi':600})
    INK='#20313D';BLUE='#286E9A';TEAL='#427F88';WIND='#AE7528';EDGE='#A3B1BA';LAND='#EDF0F2';WATER='#EAF4FA'
    W,H=396,408
    fig=plt.figure(figsize=(W/72,H/72),facecolor='white')
    
    def panel(name,rect,title):
     x,y,w,h=rect;ax=fig.add_axes([x/W,y/H,w/W,h/H]);ax.set_xlim(0,w);ax.set_ylim(0,h);ax.set_axis_off();ax.set_gid('panel_'+name)
     ax.text(0,h-3,f'({name})',fontsize=9.5,fontweight='bold',va='top',color=INK)
     ax.text(18,h-3,title,fontsize=9,fontweight='bold',va='top',color=INK)
     return ax
    
    def txt(ax,x,y,t,size=8,ha='left',va='center',**kwargs):
     return ax.text(x,y,t,fontsize=size,color=INK,ha=ha,va=va,**kwargs)
    
    def line(ax,x,y,**kw):
     return ax.plot(x,y,color=kw.pop('color',EDGE),lw=kw.pop('lw',.7),**kw)
    
    def arrow(ax,start,end,color=BLUE,lw=1.15,style='-|>',ms=7,**kw):
     patch=FancyArrowPatch(start,end,arrowstyle=style,mutation_scale=ms,color=color,lw=lw,shrinkA=0,shrinkB=0,**kw);ax.add_patch(patch);return patch
    
    def box(ax,x,y,w,h,fc,ec='none',lw=.6):
     ax.add_patch(Rectangle((x,y),w,h,facecolor=fc,edgecolor=ec,lw=lw))
    
    def channel(ax):
     # A generic plan-view coordinate sketch, not a specific passage or measured flow.
     box(ax,45,60,84,65,WATER)
     box(ax,41,60,5,65,LAND);box(ax,128,60,5,65,LAND)
     line(ax,[46,46],[60,125],color=EDGE);line(ax,[128,128],[60,125],color=EDGE)
    
    a=panel('a',(8,300,380,100),'Reconstruct hydrostatic pressure')
    # Finite water column with discrete illustrative depth layers.
    for yy,hh,cc in [(15,15,'#CADFEA'),(30,15,'#DBEAF3'),(45,15,WATER)]:box(a,8,yy,108,hh,cc)
    line(a,[8,116],[15,15],color=EDGE)
    wave=MPath([(8,60),(35,65),(62,55),(88,62),(116,60)],[MPath.MOVETO,MPath.CURVE3,MPath.CURVE3,MPath.CURVE3,MPath.CURVE3]);a.add_patch(PathPatch(wave,fill=False,edgecolor=BLUE,lw=1.2))
    txt(a,10,75,r'Sea level $\eta\prime$',9)
    txt(a,62,43,'3-D temperature',ha='center');txt(a,62,31,'and salinity',ha='center')
    arrow(a,(122,37),(158,37),color=BLUE)
    txt(a,140,52,r'$\rho\prime$',10,ha='center')
    txt(a,177,68,'SSH + water-column density',8.5)
    txt(a,177,43,r"$p\prime=\rho_0 g\eta\prime+\mathrm{density\ term}$",10)
    txt(a,177,17,'Resolve the horizontal pressure gradient',8)
    line(a,[0,380],[1,1],color='#D4DDE3')
    
    b=panel('b',(8,128,184,160),'Transport state')
    txt(b,0,135,'Cross-channel pressure structure',8)
    channel(b)
    arrow(b,(87,64),(87,119),color=INK,lw=.75,ms=6)
    txt(b,96,117,r'$\hat{\mathbf{s}}$',9.5)
    arrow(b,(56,91),(117,91),color=BLUE,lw=1.5,style='<->',ms=7)
    txt(b,140,91,r'$G_n$',10)
    txt(b,87,49,'Local channel coordinates',8,ha='center')
    txt(b,92,30,r"$f u_s\prime\simeq-G_n/\rho_0$",10,ha='center')
    box(b,0,1,184,17,'#EAF2F7')
    txt(b,92,9.5,r'$G_n$ vs. $Q$  (same layer)',9,ha='center')
    
    c=panel('c',(204,128,184,160),'Daily transport change')
    txt(c,0,135,'Along-channel pressure acceleration',8)
    channel(c)
    origin=np.array([81.,67.]);v=np.array([0.,49.]);n=np.array([.36,np.sqrt(1-.36**2)]);projected=(v@n)*n
    # Section line and normal; projection is the actual orthogonal vector projection.
    tangent=np.array([n[1],-n[0]])
    p1=origin-36*tangent;p2=origin+45*tangent
    line(c,[p1[0],p2[0]],[p1[1],p2[1]],color=INK,lw=.8)
    arrow(c,origin,origin+v,color=BLUE,lw=1.6,ms=7)
    arrow(c,origin,origin+projected,color=INK,lw=.9,ms=6)
    line(c,[*(origin+v)[0:1],*(origin+projected)[0:1]],[*(origin+v)[1:2],*(origin+projected)[1:2]],color=EDGE,lw=.6,ls='--')
    txt(c,65,113,r'$\mathbf{a}_{p,s}$',9.5,ha='right')
    txt(c,110,103,r'$\hat{\mathbf{n}}_Q$',9.5)
    txt(c,139,57,'Section',8)
    txt(c,92,43,'Project and integrate over the layer',8,ha='center')
    txt(c,92,27,r'$\mathbf{a}_{p,s}=-(G_s/\rho_0)\hat{\mathbf{s}}$',9.2,ha='center')
    box(c,0,1,184,17,'#EAF2F7')
    txt(c,92,9.5,r'$\Delta Q_p$ vs. $\Delta Q$',9,ha='center')
    
    d=panel('d',(8,8,380,108),'Wind forcing and vertical structure')
    txt(d,86,78,'Same wind stress',8,ha='center')
    for x,depth,name in [(22,24,'Shallow'),(112,44,'Deep')]:
     box(d,x,62-depth,53,depth,WATER,EDGE)
     arrow(d,(x+3,69),(x+48,69),color=WIND,lw=1.7,ms=7)
     line(d,[x,x+53],[62,62],color=BLUE,lw=1)
     for yy in np.arange(62-depth+12,61,12):line(d,[x,x+53],[yy,yy],color='#CEDFE9',lw=.5)
     txt(d,x+26.5,8,name,8,ha='center')
     arrow(d,(x-6,62-depth),(x-6,62),color=INK,lw=.65,style='|-|',ms=3)
     txt(d,x-10,62-depth/2,r'$H$',9,ha='right')
    txt(d,195,74,r'$\bar{a}_{w}=\tau_s/(\rho_0 H)$',10)
    txt(d,195,53,'Smaller depth, larger',8)
    txt(d,195,41,'depth-mean wind acceleration',8)
    txt(d,195,19,'Layer and full-depth relationships',8)
    txt(d,195,7,'can differ.',8)
    
    fig.canvas.draw()
    # The two central diagnostic panels are the comparable group. Full-width setup
    # and wind panels intentionally span two columns and have different heights.
    fig.savefig(OUT/'physical_framework.pdf')
    plt.close(fig)
    print('Exported Supporting Figure S5.')

if __name__ == '__main__':
    main()
