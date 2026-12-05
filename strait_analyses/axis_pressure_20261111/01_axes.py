"""Bathymetric centerline estimate, independent of pressure/transport correlations.
Fits depth-weighted wet cross-section centroids over +/-0.5 degree normal to
the published section. Sensitivity +/-0.25, +/-0.75 degree and depth weights H,H^2.
These are effective local axes, not velocity-derived or optimized axes.
"""
from pathlib import Path
import numpy as np, json, pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
P=Path(__file__).resolve().parent
DEFS={'java':('v',112.4,-6.9,-3.3,1),'makassar':('h',.8,119,120.3,-1),'maluku':('h',1.1,125,127.5,1),'halmahera':('h',-.9,128.3,130.4,-1),'timor':('v',126,-14.4,-9,-1),'ombai':('v',124.9,-9.1,-8.3,-1),'lombok':('h',-8.5,115.5,116.1,-1),'torres':('v',142.5,-10.9,-9.2,-1)}
b=np.load(P/'bathymetry.npz');lon,lat,z=[b[k] for k in ['lon','lat','z']]
if lat[1]<lat[0]:lat=lat[::-1];z=z[::-1]
if lon[1]<lon[0]:lon=lon[::-1];z=z[:,::-1]
ip=RegularGridInterpolator((lat,lon),z,bounds_error=False,fill_value=np.nan)
def axis(name,extent,power):
 h,pos,lo,hi,sign=DEFS[name];s=np.arange(pos-extent,pos+extent+.0001,1/60);t=np.linspace(lo,hi,int((hi-lo)*60)+1)
 ss,tt=np.meshgrid(s,t,indexing='ij');yy,xx=(ss,tt) if h=='h' else (tt,ss)
 dep=np.maximum(-ip(np.stack([yy,xx],axis=-1)),0);w=dep**power
 mean=np.divide((w*tt).sum(axis=1),w.sum(axis=1),out=np.full(len(s),np.nan),where=w.sum(axis=1)>0)
 good=np.isfinite(mean);slope,inter=np.polyfit(s[good]-pos,mean[good],1)
 center=(inter,pos) if h=='h' else (pos,inter);cos=np.cos(np.deg2rad(center[1]))
 e=np.array([slope*cos,1.]) if h=='h' else np.array([cos,slope]);e=e/np.linalg.norm(e)*sign;n=np.array([-e[1],e[0]])
 theta=float(np.degrees(np.arctan2(e[1],e[0]))%360)
 return dict(strait=name,section=list(DEFS[name]),extent_deg=extent,depth_weight_power=power,center=list(center),axis_east_north=e.tolist(),left_normal_east_north=n.tolist(),angle_ccw_from_east_deg=theta,centroid_s=s.tolist(),centroid_t=mean.tolist())
rows=[];chosen={};fig,axs=plt.subplots(2,4,figsize=(17,10),layout='constrained')
for ax,name in zip(axs.ravel(),DEFS):
 candidates=[axis(name,x,p) for x in [.25,.5,.75] for p in [1,2]];a=next(x for x in candidates if x['extent_deg']==.5 and x['depth_weight_power']==1);chosen[name]=a
 angles=np.array([x['angle_ccw_from_east_deg'] for x in candidates]);delta=(angles-a['angle_ccw_from_east_deg']+180)%360-180
 a['max_sensitivity_angle_deg']=float(max(abs(delta)));a['axis_quality']='sensitive' if max(abs(delta))>15 else 'stable_in_tested_windows'
 for c in candidates:rows.append({k:v for k,v in c.items() if k not in ['centroid_s','centroid_t']})
 h,pos,lo,hi,sign=DEFS[name];cx,cy=a['center'];bounds=(lo-.35,hi+.35,pos-1,pos+1) if h=='h' else (pos-1,pos+1,lo-.35,hi+.35)
 ix=(lon>=bounds[0])&(lon<=bounds[1]);iy=(lat>=bounds[2])&(lat<=bounds[3]);zz=z[np.ix_(iy,ix)];xx,yy=np.meshgrid(lon[ix],lat[iy])
 pcm=ax.pcolormesh(xx,yy,np.ma.masked_where(zz>=0,-zz),cmap='Blues',vmin=0,vmax=4000,shading='auto',rasterized=True)
 ax.contourf(xx,yy,zz,levels=[0,10000],colors=['#d7d7d7']);ax.contour(xx,yy,zz,levels=[-2000,-1000,-200,0],colors=['#849caf'],linewidths=.4)
 if h=='h':ax.plot([lo,hi],[pos,pos],color='#151515',lw=2,label='Model section');ax.plot(a['centroid_t'],a['centroid_s'],'.',color='#e89b23',ms=2,label='Depth-weighted centers')
 else:ax.plot([pos,pos],[lo,hi],color='#151515',lw=2,label='Model section');ax.plot(a['centroid_s'],a['centroid_t'],'.',color='#e89b23',ms=2,label='Depth-weighted centers')
 for vec,col,label in [(a['axis_east_north'],'#d32634','Along (+)'),(a['left_normal_east_north'],'#138f78','Cross: left (+)')]:
  dx,dy=np.array(vec)*.45;dx/=np.cos(np.deg2rad(cy));ax.arrow(cx,cy,dx,dy,width=.012,head_width=.09,length_includes_head=True,color=col,label=label)
 ax.set(xlim=bounds[:2],ylim=bounds[2:],xlabel='Longitude (E)',ylabel='Latitude (N)',title=f"{name.title()} | {a['angle_ccw_from_east_deg']:.1f} deg\nwindow/weight sensitivity +/-{max(abs(delta)):.1f} deg")
 ax.set_aspect(1/np.cos(np.deg2rad(cy)));ax.tick_params(labelsize=8)
axs[0,0].legend(fontsize=7,loc='lower left');fig.suptitle('Local bathymetric axis estimates; no correlation-based direction selection',fontsize=15)
fig.colorbar(pcm,ax=axs.ravel().tolist(),label='Depth (m)',extend='max',fraction=.018,pad=.02)
fig.savefig(P/'axis_maps.png',dpi=160);fig.savefig(P/'axis_maps.pdf')
(P/'axes.json').write_text(json.dumps(chosen,indent=2),encoding='utf-8');pd.DataFrame(rows).to_csv(P/'axis_sensitivity.csv',index=False)
print(pd.DataFrame([{k:a[k] for k in ['strait','angle_ccw_from_east_deg','max_sensitivity_angle_deg','axis_quality']} for a in chosen.values()]).to_string(index=False))
