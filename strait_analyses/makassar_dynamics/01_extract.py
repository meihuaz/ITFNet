"""Step 1: geometry first, then extract fixed daily indices from original products."""
from config import *
import re, sys, importlib.util, hashlib, time
from concurrent.futures import ThreadPoolExecutor
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import label
import h5py

def operator(lat,lon,wet,box=None):
    m=wet.copy()
    if box is not None:
        x0,x1,y0,y1=box
        m &= (lat[:,None]>=y0)&(lat[:,None]<=y1)&(lon[None,:]>=x0)&(lon[None,:]<=x1)
        # Small coastal isolated pixels are not a separate ocean branch.
        if box in BOXES.values():
            labs,n=label(m)
            if n>1:
                largest=np.argmax(np.bincount(labs.ravel())[1:])+1
                m=labs==largest
    y,x=np.where(m);assert len(y)>=4,(box,len(y))
    return y,x,np.cos(np.deg2rad(lat[y].astype(float)))

def avg(field,op):
    y,x,w=op;v=field[y,x];ok=np.isfinite(v)
    assert w[ok].sum()/w.sum()>=.95
    return float(np.average(v[ok],weights=w[ok]))

def describe(lat,lon,op):
    y,x,w=op;m=np.zeros((len(lat),len(lon)),bool);m[y,x]=True
    labs,n=label(m);sizes=np.bincount(labs.ravel())[1:]
    return dict(cells=len(y),centroid_lat=float(np.average(lat[y],weights=w)),centroid_lon=float(np.average(lon[x],weights=w)),components=n,largest_component_fraction=float(sizes.max()/len(y)),points_lat_lon=np.c_[lat[y],lon[x]].tolist())

def main(geometry_only=False):
    setup();start=time.monotonic()
    slat,slon=[np.load(SSH/(x+'.npy')) for x in ['lat','lon']]
    inventory=list(SSH.glob('mercator*.npy'))
    keys=[re.search(r'mean_(\d{8})',p.name)[1] for p in inventory];assert len(set(keys))==len(keys)
    files=dict(zip(keys,inventory));original=np.isfinite(np.load(files['19930101']).squeeze())
    with h5py.File(BATHY) as f:bl,bx,bz=[np.asarray(f[n]) for n in ['latitude','longitude','z']]
    iy,ix=np.argsort(bl),np.argsort(bx);bl,bx,bz=bl[iy],bx[ix],bz[np.ix_(iy,ix)]
    bi=RegularGridInterpolator((bl,bx),bz,bounds_error=False,fill_value=np.nan)
    def ocean(lat,lon):
        yy,xx=np.meshgrid(lat,lon,indexing='ij');return bi(np.c_[yy.ravel(),xx.ravel()]).reshape(yy.shape)<0
    swet=original&ocean(slat,slon)
    alat,alon=[np.load(AVISO/(x+'.npy')) for x in ['lat','lon']]
    av=np.load(AVISO/'sla.npy',mmap_mode='r');ad=pd.DatetimeIndex(np.load(AVISO/'dates.npy'))
    native=np.isfinite(av[ad.get_loc(DATES[0])].squeeze())
    ay=np.argmin(abs(slat[:,None]-alat[None,:]),axis=0);ax=np.argmin(abs(slon[:,None]-alon[None,:]),axis=0)
    awet=native&original[np.ix_(ay,ax)]&ocean(alat,alon)
    regions=np.load(PROJECT/'dataset/EOF/ssh_glorys/features/region_label_map.npy')
    aregions=regions[np.ix_(ay,ax)]
    ops={};geom={'boxes':BOXES,'wind_boxes':WIND_BOXES,'products':{}}
    for prod,lat,lon,wet,reg in [('glorys',slat,slon,swet,regions),('aviso',alat,alon,awet,aregions),('aviso_native',alat,alon,native,aregions)]:
        ops[prod]={n:operator(lat,lon,wet,b) for n,b in BOXES.items()}
        if prod!='aviso_native':
            ops[prod].update({f'R{r}':operator(lat,lon,wet&(reg==r)) for r in REGIONS})
        geom['products'][prod]={n:describe(lat,lon,o) for n,o in ops[prod].items()}
    wlat,wlon=[np.load(WIND/(x+'.npy')) for x in ['lat','lon']]
    wy=np.argmin(abs(slat[:,None]-wlat[None,:]),axis=0);wx=np.argmin(abs(slon[:,None]-wlon[None,:]),axis=0)
    wwet=original[np.ix_(wy,wx)]
    wops={}
    for n,b in WIND_BOXES.items():
        mask=wwet.copy()
        if n!='local':
            if b[1]!=140:mask &= wlon[None,:]<b[1]
            if b[3]!=10:mask &= wlat[:,None]<b[3]
        wops[n]=operator(wlat,wlon,mask,b)
    geom['wind']={n:describe(wlat,wlon,o) for n,o in wops.items()}
    src=PROJECT/'itf_data_organized/01_download_obtain_data/extract_ITF_data_from_nc.py'
    spec=importlib.util.spec_from_file_location('original_itf_geometry',src);mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    passage=next(p for p in mod.PASSAGES if p.key=='makassar')
    pairs,ds,sx,sy=mod.build_transect_geometry(slat,slon,passage);pairs=np.asarray(pairs)
    wet=original[pairs[:,0],pairs[:,1]];points=np.c_[np.asarray(sy)[wet],np.asarray(sx)[wet]];widths=np.asarray(ds)[wet]
    nx,ny=mod.transect_unit_normal(passage);assert np.isclose(nx,0) and np.isclose(ny,1)
    depths=-bi(points)
    geom['section']=dict(requested=[119,.8,120.3,.8],sample_points=points.tolist(),widths_m=widths.tolist(),wet_width_km=float(widths.sum()/1000),depth_m=depths.tolist(),median_reference_depth_m=float(np.median(depths[depths>0])),max_reference_depth_m=float(depths.max()),land_mismatch=int((depths<=0).sum()),original_positive='north',analysis_positive='south')
    write_json(ROOT/'qa/geometry.json',geom)
    yy=(bl>=-7)&(bl<=5);xx=(bx>=114)&(bx<=124)
    np.savez_compressed(ROOT/'data/grid_masks.npz',lat=slat,lon=slon,wet=swet,regions=regions,aviso_lat=alat,aviso_lon=alon,aviso_wet=awet,wind_lat=wlat,wind_lon=wlon,wind_wet=wwet,bathy_lat=bl[yy],bathy_lon=bx[xx],bathy_z=bz[np.ix_(yy,xx)],section_lat=points[:,0],section_lon=points[:,1],section_depth=depths)
    print(json.dumps({p:{n:{k:v for k,v in s.items() if k!='points_lat_lon'} for n,s in rows.items()} for p,rows in geom['products'].items()},indent=2),flush=True)
    if geometry_only:return
    paths=[PROJECT/'dataset/transport'/n for n in ['train_timeseries_all_depth.csv','validation_timeseries_all_depth.csv','test_timeseries_all_depth_common_dates_2022-2024-12-15.csv']]
    frames=[]
    for p in paths:
        f=pd.read_csv(p);f['time']=pd.to_datetime(f.time,format='mixed');frames.append(f.set_index('time')[['makassar']])
    q=pd.concat(frames);assert q.index.equals(DATES) and q.index.is_unique
    raw=pd.DataFrame({'Q_Sv':-q.makassar})
    pcpath=PROJECT/'dataset/EOF/windstress_era5/features/SSW_ERA5_EOF_features_100E-140E_15S-10N.csv'
    pcs=pd.read_csv(pcpath,index_col=0,parse_dates=True)
    for pc in PCS:raw[pc]=pcs.loc[DATES,pc]
    def extract(d):
        s=np.load(files[f'{d:%Y%m%d}'],mmap_mode='r').squeeze();a=av[ad.get_loc(d)].squeeze();row={'date':d}
        for prod,oo in ops.items():
            for n,o in oo.items():row[f'{prod}_{n}']=avg(s if prod=='glorys' else a,o)
        for comp in ['taux','tauy']:
            f=np.load(WIND/comp/f'{d:%Y%m%d}.npy').mean(axis=0,dtype=float)
            for n,o in wops.items():row[f'{comp}_{n}']=avg(f,o)
        return row
    rows=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,row in enumerate(pool.map(extract,DATES),1):
            rows.append(row)
            if i%2000==0:print('extracted',i,'days',round(time.monotonic()-start,1),'s',flush=True)
    raw=raw.join(pd.DataFrame(rows).set_index('date'),validate='one_to_one')
    for prod in ops:
        raw[prod+'_along']=raw[prod+'_north']-raw[prod+'_south']
        raw[prod+'_cross']=raw[prod+'_west']-raw[prod+'_east']
    raw['southward_wind_local']=-raw.tauy_local
    assert raw.index.equals(DATES) and np.isfinite(raw.to_numpy()).all()
    a,c=anomalies(raw)
    raw.to_csv(ROOT/'data/daily_raw.csv',index_label='date');a.to_csv(ROOT/'data/daily_anomalies.csv',index_label='date');c.to_csv(ROOT/'data/train_climatology.csv',index_label='month_day')
    prov=paths+[pcpath,src,ROOT/'config.py',ROOT/'protocol.txt']
    write_json(ROOT/'qa/extraction.json',dict(status='passed',rows=len(raw),columns=len(raw.columns),units={'Q':'Sv','SSH':'m','wind':'N/m2'},fixed_weighting='cos(latitude), finite coverage >=95%',aviso_mask='native & nearest GLORYS ocean & ETOPO ocean; native sensitivity also saved',sources=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in prov],elapsed_seconds=time.monotonic()-start))
    print('Extraction complete',raw.shape,flush=True)

if __name__=='__main__':main('--geometry-only' in sys.argv)
