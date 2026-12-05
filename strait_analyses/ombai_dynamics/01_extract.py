"""Extract SSH boxes and verify existing wind cache against original data."""
from config import *
from concurrent.futures import ThreadPoolExecutor
from scipy.interpolate import RegularGridInterpolator
import importlib.util,sys,hashlib,re,time
import h5py

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def operator(lat,lon,wet,box):
    x0,x1,y0,y1=box
    m=wet&(lat[:,None]>=y0)&(lat[:,None]<=y1)&(lon[None,:]>=x0)&(lon[None,:]<=x1)
    y,x=np.where(m); assert len(y)>=4,(box,len(y))
    w=np.cos(np.deg2rad(lat[y])).astype(float)
    return y,x,w

def avg(field,op):
    y,x,w=op;v=field[y,x];ok=np.isfinite(v)
    assert w[ok].sum()/w.sum()>=.95
    return float(np.average(v[ok],weights=w[ok]))

def describe(lat,lon,op):
    y,x,w=op
    return dict(n_cells=len(y),latitude=float(np.average(lat[y],weights=w)),longitude=float(np.average(lon[x],weights=w)),points_lat_lon=np.c_[lat[y],lon[x]].tolist())

def main():
    setup();start=time.monotonic()
    paths=[PROJECT/'dataset/transport'/n for n in ['train_timeseries_all_depth.csv','validation_timeseries_all_depth.csv','test_timeseries_all_depth_common_dates_2022-2024-12-15.csv']]
    q=pd.concat([pd.read_csv(p,parse_dates=['time']).set_index('time')[['ombai']] for p in paths])
    assert q.index.is_unique and q.index.equals(DATES)
    cache=pd.read_csv(CACHE,index_col=0,parse_dates=True).loc[DATES]
    assert cache.index.is_unique
    raw=pd.DataFrame({'Q_Sv':-q.ombai,'westward_wind':-cache.taux_ombai_local,'northward_wind':cache.tauy_ombai_local})
    pcpath=PROJECT/'dataset/EOF/ssh_glorys/features/SSH_GLORYS_EOF_features_100E-140E_15S-10N.csv'
    pc=pd.read_csv(pcpath,index_col=0,parse_dates=True)
    assert pc.index.is_unique and DATES.isin(pc.index).all()
    for col in PCS:raw[col]=pc.loc[DATES,col.removeprefix('ssh_')]
    slat,slon=[np.load(SSH/(x+'.npy')) for x in ['lat','lon']]
    inventory=list(SSH.glob('mercator*.npy'))
    keys=[re.search(r'mean_(\d{8})',p.name)[1] for p in inventory]
    assert len(keys)==len(set(keys))
    files=dict(zip(keys,inventory)); assert all(f'{d:%Y%m%d}' in files for d in DATES)
    original_wet=np.isfinite(np.load(files['19930101']).squeeze())
    with h5py.File(BATHY) as f:bl,bx,bz=np.asarray(f['latitude']),np.asarray(f['longitude']),np.asarray(f['z'])
    iy,ix=np.argsort(bl),np.argsort(bx);bl,bx,bz=bl[iy],bx[ix],bz[np.ix_(iy,ix)]
    bathy_interp=RegularGridInterpolator((bl,bx),bz,bounds_error=False,fill_value=np.nan)
    def bathy_ocean(lat,lon):
        yy,xx=np.meshgrid(lat,lon,indexing='ij')
        return bathy_interp(np.c_[yy.ravel(),xx.ravel()]).reshape(yy.shape)<0
    wet=original_wet&bathy_ocean(slat,slon)
    alat,alon=[np.load(AVISO/(x+'.npy')) for x in ['lat','lon']]
    av=np.load(AVISO/'sla.npy',mmap_mode='r');ad=pd.DatetimeIndex(np.load(AVISO/'dates.npy'))
    assert ad.is_unique and ad.is_monotonic_increasing and DATES.isin(ad).all()
    native=np.isfinite(av[ad.get_loc(DATES[0])].squeeze())
    yi=np.argmin(abs(slat[:,None]-alat[None,:]),axis=0);xi=np.argmin(abs(slon[:,None]-alon[None,:]),axis=0)
    awet=native&original_wet[np.ix_(yi,xi)]&bathy_ocean(alat,alon)
    ops={prod:{n:operator(lat,lon,w,b) for n,b in BOXES.items()} for prod,lat,lon,w in [('glorys',slat,slon,wet),('aviso',alat,alon,awet),('aviso_native',alat,alon,native)]}
    wlat,wlon=[np.load(WIND/(x+'.npy')) for x in ['lat','lon']]
    wy=np.argmin(abs(slat[:,None]-wlat[None,:]),axis=0);wx=np.argmin(abs(slon[:,None]-wlon[None,:]),axis=0)
    wop=operator(wlat,wlon,original_wet[np.ix_(wy,wx)],WIND_BOX)
    legacy_ops={n:operator(slat,slon,original_wet,b) for n,b in {'west':[121,124,-10,-8],'east':[126,129,-10,-8]}.items()}
    geometry={'boxes':BOXES,'wind_box':WIND_BOX,'products':{p:{n:describe(lat,lon,o) for n,o in oo.items()} for p,lat,lon,oo in [('glorys',slat,slon,ops['glorys']),('aviso',alat,alon,ops['aviso']),('aviso_native',alat,alon,ops['aviso_native'])]}}
    source=PROJECT/'itf_data_organized/01_download_obtain_data/extract_ITF_data_from_nc.py'
    spec=importlib.util.spec_from_file_location('ombai_geometry_original',source);mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    passage=next(p for p in mod.PASSAGES if p.key=='ombai')
    pairs,ds,sx,sy=mod.build_transect_geometry(slat,slon,passage)
    pairs=np.asarray(pairs);owet=original_wet[pairs[:,0],pairs[:,1]]
    points=np.c_[np.asarray(sy)[owet],np.asarray(sx)[owet]];widths=np.asarray(ds)[owet]
    nx,ny=mod.transect_unit_normal(passage);assert np.isclose(nx,1) and np.isclose(ny,0)
    depth=-bathy_interp(points)
    geometry['section']={'requested_lon':124.9,'requested_lat_range':[-9.1,-8.3],'original_positive':'east','analysis_positive':'west','points_lat_lon':points.tolist(),'widths_m':widths.tolist(),'wet_width_km':float(widths.sum()/1000),'depth_m':depth.tolist(),'ocean_depth_median':float(np.median(depth[depth>0])),'ocean_depth_max':float(depth.max()),'bathy_land_mismatch':int((depth<=0).sum())}
    write_json(ROOT/'qa/geometry.json',geometry)
    yy=(bl>=-11)&(bl<=-7);xx=(bx>=120)&(bx<=130)
    np.savez_compressed(ROOT/'data/grid_masks.npz',lat=slat,lon=slon,wet=wet,aviso_lat=alat,aviso_lon=alon,aviso_wet=awet,bathy_lat=bl[yy],bathy_lon=bx[xx],bathy_z=bz[np.ix_(yy,xx)],section_lat=points[:,0],section_lon=points[:,1],section_depth=depth)
    checks=[]; probes=set(pd.to_datetime(['1993-01-01','2000-02-29','2010-07-15','2019-12-31','2022-01-01','2024-12-15']))
    sample_hashes=[]
    def extract(d):
        field=np.load(files[f'{d:%Y%m%d}'],mmap_mode='r').squeeze();af=av[ad.get_loc(d)].squeeze()
        row={'date':d}
        for p,oo in ops.items():
            for n,o in oo.items():row[f'{p}_{n}']=avg(field if p=='glorys' else af,o)
        chk=[];hashes=[]
        if d in probes:
            for n in ['east','west']:
                err=avg(field,legacy_ops[n])-cache.loc[d,'ssh_ombai_'+n]
                assert abs(err)<1e-12;chk.append({'date':str(d.date()),'variable':'cached_ssh_'+n,'error':err})
            for comp,sign,col in [('taux',-1,'westward_wind'),('tauy',1,'northward_wind')]:
                p=WIND/comp/f'{d:%Y%m%d}.npy';v=np.load(p).mean(axis=0,dtype=float)
                err=sign*avg(v,wop)-raw.loc[d,col];assert abs(err)<1e-12
                chk.append({'date':str(d.date()),'variable':col,'error':float(err)});hashes.append({'path':str(p),'sha256':sha(p)})
            hashes.append({'path':str(files[f'{d:%Y%m%d}']),'sha256':sha(files[f'{d:%Y%m%d}'])})
        return row,chk,hashes
    rows=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,(row,chk,hsh) in enumerate(pool.map(extract,DATES),1):
            rows.append(row);checks.extend(chk);sample_hashes.extend(hsh)
            if i==1 or i%1000==0:print(f'Extracted {i}/{len(DATES)} dates; {time.monotonic()-start:.1f}s',flush=True)
    raw=raw.join(pd.DataFrame(rows).set_index('date'),validate='one_to_one')
    for p in ops:
        raw[p+'_along']=raw[p+'_east']-raw[p+'_west']
        raw[p+'_cross']=raw[p+'_south']-raw[p+'_north']
        g=geometry['products'][p]
        lx=(g['east']['longitude']-g['west']['longitude'])*111194.9266*np.cos(np.deg2rad((g['east']['latitude']+g['west']['latitude'])/2))
        ly=(g['north']['latitude']-g['south']['latitude'])*111194.9266
        f=2*7.292115e-5*np.sin(np.deg2rad((g['north']['latitude']+g['south']['latitude'])/2))
        assert lx>0 and ly>0 and f<0
        geometry['products'][p].update({'along_distance_m':lx,'cross_distance_m':ly,'coriolis_s_1':f})
        raw[p+'_pressure_west_m_s2']=9.81*raw[p+'_along']/lx
        raw[p+'_geostrophic_west_m_s']=-9.81/f*raw[p+'_cross']/ly
    assert raw.index.equals(DATES) and np.isfinite(raw.to_numpy()).all()
    a,c=anomalies(raw)
    raw.to_csv(ROOT/'data/daily_raw.csv',index_label='date');a.to_csv(ROOT/'data/daily_anomalies.csv',index_label='date');c.to_csv(ROOT/'data/train_climatology.csv',index_label='month_day')
    pd.DataFrame(checks).to_csv(ROOT/'qa/cache_spot_checks.csv',index=False)
    write_json(ROOT/'qa/geometry.json',geometry)
    prov=paths+[CACHE,pcpath,source,BATHY,ROOT/'protocol.txt',ROOT/'config.py']+[b/(x+'.npy') for b in [SSH,AVISO,WIND] for x in ['lat','lon']]+[AVISO/'dates.npy']
    write_json(ROOT/'qa/extraction.json',{'status':'passed','rows':len(raw),'missing':raw.isna().sum().to_dict(),'date_start':str(DATES[0].date()),'date_end':str(DATES[-1].date()),'original_transport_sign_reversed':True,'regional_weighting':'fixed ocean mask and cos latitude; >=95% weighted valid coverage','aviso_mask':'native finite mask intersect nearest GLORYS ocean mask; native sensitivity saved','units':{'Q':'Sv','SSH':'m','wind':'N/m2','pressure':'m/s2','geostrophic_surface_proxy':'m/s'},'sources':[{'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)} for p in prov],'source_samples':sample_hashes,'aviso_array_inventory':{'path':str(AVISO/'sla.npy'),'bytes':(AVISO/'sla.npy').stat().st_size},'probe_count':len(checks),'elapsed_seconds':time.monotonic()-start})
    print('Extraction passed',raw.shape,flush=True)

if __name__=='__main__':main()
