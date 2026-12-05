"""Read original fields; daily ocean-only indices, no correlation-based selection."""
import json,re,hashlib,time,zipfile,io
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import RegularGridInterpolator
from config import *

def operator(lat,lon,wet,box):
 x0,x1,y0,y1=box
 yy,xx=np.where(wet & (lat[:,None]>=y0)&(lat[:,None]<=y1)&(lon[None,:]>=x0)&(lon[None,:]<=x1))
 if len(yy)<2: raise ValueError(('insufficient ocean cells',box,len(yy)))
 w=np.cos(np.deg2rad(lat[yy]));w/=w.sum()
 return yy,xx,w

def mean(a,op):
 y,x,w=op;v=a[y,x];ok=np.isfinite(v)
 return float(np.sum(v[ok]*w[ok])/w[ok].sum()) if w[ok].sum()>=.95 else np.nan

def description(lat,lon,op):
 y,x,w=op
 return {'wet_cells':len(y),'centroid_lon':float(lon[x]@w),'centroid_lat':float(lat[y]@w)}

def hashfile(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 setup();t=time.time()
 lat=np.load(SSH/'lat.npy');lon=np.load(SSH/'lon.npy')
 files={re.search(r'mean_(\d{8})',p.name)[1]:p for p in SSH.glob('mercator*.npy')}
 sample=np.load(files['19930101']).squeeze();wet=np.isfinite(sample)
 wl=np.load(WIND/'lat.npy');wx=np.load(WIND/'lon.npy')
 assert np.all(np.diff(lat)>0) and np.all(np.diff(lon)>0)
 # Wind may be stored north-to-south. Verify against a coordinate-bearing raw day.
 raw=Path('E:/Data/ITF/SSW/raw/taux/instantaneous_eastward_turbulent_surface_stress.19930101.nc')
 if zipfile.is_zipfile(raw):
  with zipfile.ZipFile(raw) as z:ds=xr.open_dataset(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith('.nc')))))
 else:ds=xr.open_dataset(raw)
 with ds:
  assert ds.iews.attrs['units']=='N m**-2'
  original=ds.iews.sel(latitude=xr.DataArray(wl,dims='latitude'),longitude=xr.DataArray(wx,dims='longitude')).values
  stored=np.load(WIND/'taux/19930101.npy')
  assert np.allclose(original,stored,atol=1e-7,equal_nan=True)
 iy=np.argsort(wl);ix=np.argsort(wx);wl=wl[iy];wx=wx[ix]
 wetwind=RegularGridInterpolator((lat,lon),wet.astype(float),method='nearest',bounds_error=False,fill_value=0)(np.stack(np.meshgrid(wl,wx,indexing='ij'),-1))>.5
 # Derivatives only south of 2 S; do not divide by f near the equator.
 south=wl<=-2;sl=wl[south];ww=wetwind[south]
 ops={k:operator(lat,lon,wet,b) for k,b in BOXES.items()}
 wops={k:operator(sl,wx,ww,BOXES[k]) for k in WIND_BOXES}
 al=np.load(AVISO/'lat.npy');ax=np.load(AVISO/'lon.npy');av=np.load(AVISO/'sla.npy',mmap_mode='r')
 ad=pd.DatetimeIndex(np.load(AVISO/'dates.npy'));adi={d.strftime('%Y%m%d'):i for i,d in enumerate(ad)}
 aops={k:operator(al,ax,np.isfinite(av[0]),b) for k,b in BOXES.items()}
 # Full nominal model sections, fine SSH-grid wet-cell widths with clipped end cells.
 sections={}
 for name,coords,fixed,lo,hi in [('lombok',lon,-8.5,115.5,116.1),('timor',lat,126.,-14.4,-9.)]:
  edges=np.r_[coords[0]-(coords[1]-coords[0])/2,(coords[:-1]+coords[1:])/2,coords[-1]+(coords[-1]-coords[-2])/2]
  widths=np.maximum(0,np.minimum(edges[1:],hi)-np.maximum(edges[:-1],lo))
  if name=='lombok':
   j=np.argmin(abs(lat-fixed));mask=wet[j];points=np.c_[np.full(len(lon),lat[j]),lon]
   widths*=R*np.pi/180*np.cos(np.deg2rad(lat[j]));f=np.full(len(lon),2*OMEGA*np.sin(np.deg2rad(lat[j])))
  else:
   j=np.argmin(abs(lon-fixed));mask=wet[:,j];points=np.c_[lat,np.full(len(lat),lon[j])]
   widths*=R*np.pi/180;f=2*OMEGA*np.sin(np.deg2rad(lat))
  sel=(widths>0)&mask
  sections[name]=(points[sel],widths[sel],f[sel])
 # Store geometry for independent mapping and reproducibility.
 geometry={'boxes':BOXES,'glorys':{k:description(lat,lon,v) for k,v in ops.items()},'aviso':{k:description(al,ax,v) for k,v in aops.items()},'wind':{k:description(sl,wx,v) for k,v in wops.items()},'sections':{k:{'points_lat_lon':p.tolist(),'widths_m':w.tolist(),'wet_width_km':float(w.sum()/1000)} for k,(p,w,f) in sections.items()}}
 (ROOT/'qa/geometry.json').write_text(json.dumps(geometry,indent=2))
 np.savez_compressed(ROOT/'data/grid_masks.npz',lat=lat,lon=lon,wet=wet,wind_lat=sl,wind_lon=wx,wind_wet=ww)
 dates=pd.date_range(START,END);jobs=[d.strftime('%Y%m%d') for d in dates]
 def day(key):
  row={'date':str(pd.Timestamp(key).date())};errors=[]
  try:
   a=np.load(files[key]).squeeze()
   for k,op in ops.items():row['ssh_'+k]=mean(a,op)
  except Exception as e:errors.append('ssh: '+repr(e))
  try:
   a=av[adi[key]]
   for k,op in aops.items():row['aviso_'+k]=mean(a,op)
  except Exception as e:errors.append('aviso: '+repr(e))
  try:
   tx=np.load(WIND/'taux'/f'{key}.npy').mean(axis=0)[iy][:,ix]
   ty=np.load(WIND/'tauy'/f'{key}.npy').mean(axis=0)[iy][:,ix]
   for name,(p,w,f) in sections.items():
    field=tx if name=='lombok' else ty
    v=RegularGridInterpolator((wl,wx),field)(p)
    # South positive at Lombok; west positive at Timor.
    row['ekman_'+name]=float(np.sum((v/(RHO*f) if name=='lombok' else -v/(RHO*f))*w)*1e-6)
   tx,ty=tx[south],ty[south]
   phi=np.deg2rad(sl);lam=np.deg2rad(wx);cos=np.cos(phi)[:,None];f=2*OMEGA*np.sin(phi)[:,None]
   curl=(np.gradient(ty,lam,axis=1,edge_order=2)-np.gradient(tx*cos,phi,axis=0,edge_order=2))/(R*cos)
   mx,my=ty/(RHO*f),-tx/(RHO*f)
   pump=(np.gradient(mx,lam,axis=1,edge_order=2)+np.gradient(my*cos,phi,axis=0,edge_order=2))/(R*cos)
   for k,op in wops.items():
    for n,a in [('taux',tx),('tauy',ty),('curl',curl),('wek',pump*86400)]:row[n+'_'+k]=mean(a,op)
  except Exception as e:errors.append('wind: '+repr(e))
  if errors:row['read_error']='; '.join(errors)
  return row
 dest=ROOT/'data/physical_indices_raw.csv';done=pd.read_csv(dest) if dest.exists() else pd.DataFrame()
 # Restart only complete dates; failed days are retried and errors remain explicit.
 if len(done):done=done[done.get('read_error',pd.Series(index=done.index,dtype=str)).isna()]
 have=set(done.date) if len(done) else set();pending=[k for k in jobs if str(pd.Timestamp(k).date()) not in have]
 rows=done.to_dict('records')
 with ThreadPoolExecutor(max_workers=6) as pool:
  for i,row in enumerate(pool.map(day,pending)):
   rows.append(row)
   if (i+1)%500==0:
    pd.DataFrame(rows).sort_values('date').to_csv(dest,index=False)
    print(f'{i+1}/{len(pending)} days; {time.time()-t:.1f}s',flush=True)
 result=pd.DataFrame(rows).sort_values('date');result.to_csv(dest,index=False)
 manifest={'period':[START,END],'rows':len(result),'sources':{'ssh':str(SSH),'wind':str(WIND),'aviso':str(AVISO)},'wind_raw_crop_verification':'1993-01-01 all 8 time samples match coordinate-bearing raw iews within 1e-7 N m-2','wind_aggregation':'mean of 8 samples per day','ssh_units':'m','wind_units':'N m-2','ekman_units':'Sv, south/west positive','wek_units':'m/day, upward positive','curl_units':'N m-3','missing_by_column':result.isna().sum().to_dict(),'sample_sha256':{str(p):hashfile(p) for p in [files['19930101'],WIND/'taux/19930101.npy',WIND/'tauy/19930101.npy']},'three_dimensional_data':'Only one packed 3D date found in E:/Data/glory reanalysis; no continuous 3D velocity/temperature input available for layered transport or momentum closure.'}
 (ROOT/'qa/extraction.json').write_text(json.dumps(manifest,indent=2))
 print('COMPLETE',len(result),time.time()-t,flush=True)
if __name__=='__main__':main()
