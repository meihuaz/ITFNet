"""Read missing vo only; fixed Timor pressure mask/axis, original NC unchanged."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import json,time,argparse
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
SOURCE=BASE/'multi_strait_pressure_20261105/timor'
BANDS={'0_100':(0,100),'100_300':(100,300),'300_500':(300,500),'500_1000':(500,1000),'1000_1500':(1000,1500),'1500_2000':(1500,2000),'2000_bottom':(2000,6000),'full':(0,6000)}
GEO=None

def setup():
 global GEO
 GEO=dict(np.load(SOURCE/'coordinates.npz'));GEO.update(json.loads((SOURCE/'geometry_definition.json').read_text()))

def read_day(task):
 import netCDF4 as nc
 i,date,path,check=task
 g=GEO;c=g['center'];a,b=g['i0'],g['i1']
 t=time.time()
 with nc.Dataset(path) as d:
  assert nc.num2date(d['time'][0],d['time'].units).strftime('%Y-%m-%d')==date
  d['vo'].set_var_chunk_cache(8*1024**2,1009,.75)
  v=np.ma.filled(d['vo'][0,:,a:b,c],np.nan).astype('float32')
  u=None
  if check:
   assert np.allclose(d['depth'][:],g['depth'])
   assert np.allclose(d['latitude'][a:b],g['lat'][3])
   assert np.allclose(d['longitude'][c],g['lon'][3])
   u=np.ma.filled(d['uo'][0,:,a:b,c],np.nan).astype('float32')
 return i,v,u,time.time()-t

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');ap.add_argument('--workers',type=int,default=8);args=ap.parse_args()
 setup();g=GEO;dates=g['dates'];m=json.loads((BASE/'maluku_full_depth_20261103/manifest.json').read_text());assert [x['date'] for x in m]==[str(d) for d in dates]
 axis=json.loads((BASE/'axis_pressure_20261111/axes.json').read_text())['timor'];e=np.array(axis['axis_east_north']);left=np.array([-e[1],e[0]]);cn=-e[0];nn=-left[0]
 u=np.load(SOURCE/'velocity.npy',mmap_mode='r');ts=np.load(SOURCE/'TS.npy',mmap_mode='r');wet=np.isfinite(ts[0,0]);mask=wet[:,3,1:-1]&wet[:,3,:-2]&wet[:,3,2:]&wet[:,2,1:-1]&wet[:,4,1:-1]&np.isfinite(u[0,:,1:-1])
 f=2*7.292115e-5*np.sin(np.deg2rad(g['lat'][3,1:-1]))
 areas={}
 for l,(lo,hi) in BANDS.items():
  dz=np.maximum(0,np.minimum(g['interfaces'][1:],hi)-np.maximum(g['interfaces'][:-1],lo));areas[l]=dz[:,None]*g['width'][None,1:-1]*mask
 def metrics(i,v):
  uu=u[i,:,1:-1].astype(float);vv=v[:,1:-1].astype(float)
  assert np.isfinite(uu[mask]).all() and np.isfinite(vv[mask]).all(),('velocity missing on pressure mask',i)
  us=e[0]*uu+e[1]*vv;un=left[0]*uu+left[1]*vv
  # Coriolis acceleration on RHS: (f*v,-f*u), hence C_along=f*u_left.
  cs=f[None]*un;cc=-f[None]*us
  assert np.allclose((cs*cn+cc*nn)[mask],(-f[None]*vv)[mask],atol=1e-12)
  row={}
  for l,ar in areas.items():
   def integ(a):return float(np.sum(np.where(mask,a,0)*ar)/1e6)
   row['C_along_'+l]=integ(cs)*86400
   row['C_along_to_normal_'+l]=row['C_along_'+l]*cn
   row['C_cross_to_normal_'+l]=integ(cc)*86400*nn
   row['C_normal_'+l]=integ(-f[None]*vv)*86400
   row['Q_axis_'+l]=integ(us)
   row['Q_left_'+l]=integ(un)
   row['Qnormal_'+l]=integ(-uu)
  return row
 pilots=[0,next(i for i,r in enumerate(m) if r['date']=='2022-01-01'),next(i for i,r in enumerate(m) if r['date']=='2024-01-01')]
 checks=[]
 for i in pilots:
  _,v,uu,seconds=read_day((i,m[i]['date'],m[i]['path'],True));assert np.allclose(uu,u[i],equal_nan=True,atol=1e-7)
  row=metrics(i,v);checks.append({'date':m[i]['date'],'read_seconds':seconds,'matched_cells':int(mask.sum()),'Qnormal_full':row['Qnormal_full']})
  np.savez_compressed(ROOT/('pilot_'+m[i]['date']+'.npz'),u=uu,v=v,mask=mask,latitude=g['lat'][3],axis=e)
 print('PILOT',checks,flush=True)
 np.savez_compressed(ROOT/'geometry.npz',**g,mask=mask,axis_vector=e)
 (ROOT/'pilot.json').write_text(json.dumps({'checks':checks,'axis':e.tolist(),'mask':'same five-point pressure stencil as axis_pressure_20261111','area_m2':{l:float(ar.sum()) for l,ar in areas.items()},'coriolis_rhs':'(f*v,-f*u); along=f*u_left','units':'C in Sv/day, Q in Sv'},indent=2))
 if args.pilot:return
 vp=ROOT/'vo.npy';dp=ROOT/'done.npy';mp=ROOT/'metrics.npy';cols=list(row)
 vcache=np.lib.format.open_memmap(vp,mode='r+' if vp.exists() else 'w+',dtype='float32',shape=u.shape)
 arr=np.lib.format.open_memmap(mp,mode='r+' if mp.exists() else 'w+',dtype='float64',shape=(len(dates),len(cols)))
 done=np.load(dp) if dp.exists() else np.zeros(len(dates),bool);todo=np.flatnonzero(~done);t=time.time();start=int(done.sum())
 with ProcessPoolExecutor(max_workers=args.workers,initializer=setup) as pool:
  for st in range(0,len(todo),64):
   batch=todo[st:st+64]
   for i,v,uu,seconds in pool.map(read_day,[(int(i),m[i]['date'],m[i]['path'],False) for i in batch]):
    row=metrics(i,v);vcache[i]=v;arr[i]=[row[k] for k in cols]
   vcache.flush();arr.flush();done[batch]=True;np.save(dp,done)
   out={'complete_days':int(done.sum()),'total_days':len(done),'elapsed_seconds':time.time()-t,'new_days_per_second':(done.sum()-start)/max(1,time.time()-t)}
   (ROOT/'progress.json').write_text(json.dumps(out));print('PROGRESS',out,flush=True)
 pd.DataFrame(arr,index=pd.DatetimeIndex(dates),columns=cols).to_csv(ROOT/'coriolis_raw.csv',index_label='date')
 (ROOT/'complete.json').write_text(json.dumps({'status':'complete',**out},indent=2));print('COMPLETE',flush=True)

if __name__=='__main__':main()
