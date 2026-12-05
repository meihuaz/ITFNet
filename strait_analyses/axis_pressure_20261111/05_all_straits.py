"""Remote recomputation from complete existing strips or original daily NC.
Both geographic derivatives are evaluated on the SAME five-point stencil.
Axis definitions are fixed before accessing time correlations.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import json,time,importlib.util,argparse,sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'multi_strait_pressure_20261105/.packages'))
import numpy as np,pandas as pd,gsw
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).resolve().parent;BASE=P.parent;OUT=P/'output';OUT.mkdir(parents=True,exist_ok=True)
spec=importlib.util.spec_from_file_location('extract',BASE/'multi_strait_pressure_20261105/01_extract_and_integrate.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
AXES=json.loads((P/'axes.json').read_text());RHO=1025.;G=9.81;EARTH=6371000.
BANDS={'0_100':(0,100),'100_300':(100,300),'300_500':(300,500),'500_1000':(500,1000),'1000_1500':(1000,1500),'1500_2000':(1500,2000),'2000_bottom':(2000,6000),'full':(0,6000)}
def calculate(ts,eta,vel,g,name,extra=False):
 z=g['depth'];lat=g['lat'];lon=g['lon'];h=g['axis']=='h';sign=AXES[name]['section'][4];e=np.array(AXES[name]['axis_east_north']);n=np.array([-e[1],e[0]])
 wet=np.isfinite(ts[0]);vw=np.isfinite(vel);assert np.array_equal(wet,np.isfinite(ts[1]));assert np.all(np.diff(wet.astype(int),axis=0)<=0)
 if 'wet_ref' in g:assert np.array_equal(wet,g['wet_ref']) and np.array_equal(vw,g['vw_ref']),name+' changing masks'
 mask=wet[:,3,1:-1]&wet[:,3,:-2]&wet[:,3,2:]&wet[:,2,1:-1]&wet[:,4,1:-1]&vw[:,1:-1]
 press=gsw.p_from_z(-z[:,None,None],lat[None]);sa=gsw.SA_from_SP(ts[0].astype(float),press,lon[None],lat[None]);rho=gsw.rho(sa,gsw.CT_from_pt(sa,ts[1].astype(float)),press)
 dr=np.nan_to_num(rho-RHO);integ=np.empty_like(dr);integ[0]=dr[0]*z[0];integ[1:]=integ[:1]+np.cumsum((dr[1:]+dr[:-1])*.5*np.diff(z)[:,None,None],axis=0)
 den=G*integ;sur=np.broadcast_to(RHO*G*eta[None].astype(float),den.shape)
 if h:
  dx=(lon[3,2:]-lon[3,:-2])*np.pi/180*EARTH*np.cos(np.deg2rad(lat[3,1:-1]));dy=(lat[4,1:-1]-lat[2,1:-1])*np.pi/180*EARTH
 else:
  dx=(lon[4,1:-1]-lon[2,1:-1])*np.pi/180*EARTH*np.cos(np.deg2rad(lat[3,1:-1]));dy=(lat[3,2:]-lat[3,:-2])*np.pi/180*EARTH
 grads={}
 for term,p in [('surface',sur),('density',den),('total',sur+den)]:
  gx=(p[:,3,2:]-p[:,3,:-2] if h else p[:,4,1:-1]-p[:,2,1:-1])/dx[None]
  gy=((p[:,4,1:-1]-p[:,2,1:-1]) if h else p[:,3,2:]-p[:,3,:-2])/dy[None]
  gs=e[0]*gx+e[1]*gy;gn=n[0]*gx+n[1]*gy
  assert np.allclose(gx**2+gy**2,gs**2+gn**2,atol=1e-9,rtol=1e-9,equal_nan=True)
  grads[term]=(gx,gy,gs,gn)
 row={};geometry=[];v=vel.astype(float)*sign;cn=e[1 if h else 0]*sign;nn=n[1 if h else 0]*sign
 for layer,(lo,hi) in BANDS.items():
  dz=np.maximum(0,np.minimum(g['interfaces'][1:],hi)-np.maximum(g['interfaces'][:-1],lo));area=dz[:,None]*g['width'][None,1:-1];covered=(area*mask).sum();original=(dz[:,None]*g['width'][None]*vw).sum()
  def avg(x):return float(np.sum(np.where(mask,x,0)*area)/covered) if covered else np.nan
  row['Qnormal_'+layer]=avg(v[:,1:-1])*covered/1e6 if covered else np.nan
  row['Qoriginal_'+layer]=float(np.nansum(v*dz[:,None]*g['width'][None])/1e6)
  for term,gg in grads.items():
   for dire,grad in zip(['east','north','along','cross_left'],gg):row[f'G_{dire}_{term}_{layer}']=avg(grad)
   row[f'F_along_{term}_{layer}']=-avg(gg[2])*covered/RHO*86400/1e6 if covered else np.nan
   row[f'F_cross_{term}_{layer}']=-avg(gg[3])*covered/RHO*86400/1e6 if covered else np.nan
   row[f'F_along_to_normal_{term}_{layer}']=row[f'F_along_{term}_{layer}']*cn
   row[f'F_cross_to_normal_{term}_{layer}']=row[f'F_cross_{term}_{layer}']*nn
   fnormal=-avg(gg[1 if h else 0])*sign*covered/RHO*86400/1e6 if covered else np.nan
   assert np.isclose(row[f'F_along_to_normal_{term}_{layer}']+row[f'F_cross_to_normal_{term}_{layer}'],fnormal,atol=1e-8,equal_nan=True)
  for dire in ['east','north','along','cross_left']:
   assert np.isclose(row[f'G_{dire}_surface_{layer}']+row[f'G_{dire}_density_{layer}'],row[f'G_{dire}_total_{layer}'],atol=1e-8,equal_nan=True)
  geometry.append(dict(strait=name,layer=layer,area_m2=float(covered),original_area_m2=float(original),coverage=float(covered/original) if original else 0,axis_normal_projection=float(cn)))
 assert np.isclose(sum(row['Qoriginal_'+l] for l in list(BANDS)[:-1]),row['Qoriginal_full'],atol=1e-8)
 return row,geometry
def save(name,dates,values,cols,geom):
 pd.DataFrame(values,index=pd.DatetimeIndex(dates),columns=cols).to_csv(OUT/f'{name}_raw.csv',index_label='date');pd.DataFrame(geom).to_csv(OUT/f'{name}_coverage.csv',index=False)
def cached():
 for name in ['makassar','halmahera','timor','ombai']:
  if (OUT/f'{name}_complete.json').exists():continue
  source=BASE/'multi_strait_pressure_20261105'/name;g=dict(np.load(source/'coordinates.npz'));g.update(json.loads((source/'geometry_definition.json').read_text()));dates=g['dates'];ts=np.load(source/'TS.npy',mmap_mode='r');eta=np.load(source/'SSH.npy',mmap_mode='r');v=np.load(source/'velocity.npy',mmap_mode='r')
  assert np.load(source.parent/'completed.npy').all();g['wet_ref']=np.isfinite(ts[0,0]);g['vw_ref']=np.isfinite(v[0]);sample,geom=calculate(ts[0],eta[0],v[0],g,name,True);cols=list(sample);values=np.full((len(dates),len(cols)),np.nan)
  t=time.time()
  for i in range(len(dates)):
   row,_=calculate(ts[i],eta[i],v[i],g,name);values[i]=[row[k] for k in cols]
   if i%1000==0:print(name,i,len(dates),round(time.time()-t,1),flush=True)
  save(name,dates,values,cols,geom);(OUT/f'{name}_complete.json').write_text(json.dumps({'days':len(dates),'elapsed':time.time()-t,'source':str(source)}));print(name,'DONE',flush=True)
def worker(task):
 import netCDF4 as nc
 i,path,geoms=task;out={}
 with nc.Dataset(path) as ds:
  for key in ['so','thetao','uo','vo','zos']:ds[key].set_var_chunk_cache(64*1024**2,1009,.75)
  day=nc.num2date(ds['time'][0],ds['time'].units).strftime('%Y-%m-%d')
  for name,g in geoms.items():
   ts,ssh,v=extract_shallow(ds,g);out[name]=calculate(ts,ssh,v,g,name)[0]
 return i,day,out
def extract_shallow(ds,g):
 c=g['center'];i,j=g['i0'],g['i1'];h=g['axis']=='h';nz=len(g['depth']);ts=[]
 for key in ['so','thetao']:
  a=np.ma.filled(ds[key][0,:nz,c-3:c+4,i:j] if h else ds[key][0,:nz,i:j,c-3:c+4],np.nan).astype('float32');ts.append(a if h else a.transpose(0,2,1))
 eta=np.ma.filled(ds['zos'][0,c-3:c+4,i:j] if h else ds['zos'][0,i:j,c-3:c+4],np.nan).astype('float32');eta=eta if h else eta.T
 vv=np.ma.filled(ds['vo' if h else 'uo'][0,:nz,c,i:j] if h else ds['uo'][0,:nz,i:j,c],np.nan).astype('float32')
 return np.stack(ts),eta,vv
def missing(pilot=False,workers=8):
 import netCDF4 as nc
 manifest=json.loads((BASE/'maluku_full_depth_20261103/manifest.json').read_text());dates=np.array([r['date'] for r in manifest],dtype='datetime64[D]')
 old.DEFS={n:tuple(AXES[n]['section'][:4]) for n in ['java','lombok','torres']};path=next(r['path'] for r in manifest if r['date']=='2022-01-01');geoms=old.geometry(path);cols={};coverage={}
 with nc.Dataset(path) as ds:
  for name,g in geoms.items():
   ts,eta,v=old.extract(ds,g);fullrow,_=calculate(ts,eta,v,g,name,True);nz=int(np.flatnonzero(np.isfinite(v).any(axis=1))[-1])+1
   g['depth']=g['depth'][:nz];g['interfaces']=g['interfaces'][:nz+1];ts=ts[:,:nz];v=v[:nz];g['wet_ref']=np.isfinite(ts[0]);g['vw_ref']=np.isfinite(v);row,geo=calculate(ts,eta,v,g,name,True);cols[name]=list(row);coverage[name]=geo
   assert np.allclose(list(row.values()),list(fullrow.values()),equal_nan=True,atol=1e-8), 'depth truncation changed results'
   np.savez_compressed(P/f'{name}_pilot.npz',TS=ts,SSH=eta,velocity=v,**{k:x for k,x in g.items() if isinstance(x,np.ndarray)})
   print('pilot',name,'Q',row['Qoriginal_full'],'coverage',geo[-1]['coverage'],flush=True)
 (OUT/'missing_pilot.json').write_text(json.dumps(coverage,indent=2))
 if pilot:return
 arrays={};dp=P/'missing_completed.npy';done=np.load(dp) if dp.exists() else np.zeros(len(dates),bool)
 for name in geoms:
  f=P/f'{name}_metrics.npy';arrays[name]=np.lib.format.open_memmap(f,mode='r+' if f.exists() else 'w+',dtype='float64',shape=(len(dates),len(cols[name])))
 todo=np.flatnonzero(~done).tolist();t=time.time()
 with ProcessPoolExecutor(max_workers=workers) as pool:
  for st in range(0,len(todo),96):
   batch=todo[st:st+96]
   for i,day,out in pool.map(worker,[(i,manifest[i]['path'],geoms) for i in batch]):
    assert day==str(dates[i])
    for n,row in out.items():arrays[n][i]=[row[k] for k in cols[n]]
   for arr in arrays.values():arr.flush()
   done[batch]=True;np.save(dp,done);status={'complete_days':int(done.sum()),'total':len(dates),'elapsed':time.time()-t};(OUT/'missing_progress.json').write_text(json.dumps(status));print('missing',status,flush=True)
 for n in geoms:
  save(n,dates,arrays[n],cols[n],coverage[n]);(OUT/f'{n}_complete.json').write_text(json.dumps({'days':len(dates),'source_manifest':str(BASE/'maluku_full_depth_20261103/manifest.json')}))
 (OUT/'missing_complete.json').write_text(json.dumps(status))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['cached','missing','pilot']);ap.add_argument('--workers',type=int,default=8);a=ap.parse_args()
 if a.mode=='cached':cached()
 else:missing(a.mode=='pilot',a.workers)
