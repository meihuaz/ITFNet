"""Global fields are required: Torres is outside the EOF input domain."""
from config import *
import h5py,re,sys,importlib.util,time
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
from scipy.interpolate import RegularGridInterpolator

def wind_one(args):
    day,path,ops,points,widths,wlat,wlon=args
    if path is None or Path(path).stat().st_size==0:return {'date':day,'wind_available':False,'error':'missing or zero-byte file'}
    try:
        with h5py.File(path) as f:
            lat=np.array(f['latitude']);lon=np.array(f['longitude'])
            yi=np.where((lat>=-13)&(lat<=-8))[0];xi=np.where((lon>=139)&(lon<=145.5))[0]
            field=np.asarray(f['iews'][:,yi[0]:yi[-1]+1,xi[0]:xi[-1]+1],dtype=float).mean(axis=0)
    except OSError as exc:
        return {'date':day,'wind_available':False,'error':str(exc),'path':path}
    la,lo=lat[yi],lon[xi];assert np.array_equal(la,wlat) and np.array_equal(lo,wlon)
    out={'date':day,'wind_available':True}
    for k,op in ops.items():out['westward_stress_'+k]=-mean(field,op)
    stress=RegularGridInterpolator((la[::-1],lo),field[::-1])(points)
    assert np.isfinite(stress).all();out['Fwind_west_Sv_day']=float(-stress@widths/1025*86400/1e6)
    return out

def main():
    setup();start=time.time();raw=pd.DataFrame(index=DATES)
    qp=[PROJECT/'dataset/transport'/n for n in ['train_timeseries_all_depth.csv','validation_timeseries_all_depth.csv','test_timeseries_all_depth_common_dates_2022-2024-12-15.csv']]
    q=pd.concat([read(p).torres for p in qp]);assert q.index.equals(DATES);raw['Q_Sv']=-q
    for folder,name,pcs,prefix in [('ssh_glorys','SSH_GLORYS',SSH_PCS,'ssh_'),('windstress_era5','SSW_ERA5',WIND_PCS,'')]:
        p=PROJECT/f'dataset/EOF/{folder}/features/{name}_EOF_features_100E-140E_15S-10N.csv';f=read(p);f.columns=[prefix+c for c in f.columns];raw=raw.join(f[pcs],validate='one_to_one')
    cache=read(ROOT.parent/'lombok_timor_dynamics/data/physical_indices_raw.csv')
    raw['westward_stress_W6']=-cache.taux_W6;raw['northward_stress_W6']=cache.tauy_W6;raw['westward_stress_W5']=-cache.taux_W5
    reg=read(ROOT.parent/'ombai_fig4_alignment/data/daily_raw.csv')
    raw['glorys_R8']=reg.glorys_R8;raw['aviso_R8']=reg.aviso_R8
    files={re.search(r'mean_(\d{8})',p.name)[1]:p for p in SSH.rglob('*.npy') if re.search(r'mean_(\d{8})',p.name)}
    assert all(f'{d:%Y%m%d}' in files for d in DATES)
    lat=np.linspace(-80,90,2041);lon=np.arange(4320)/12-180
    sy=np.where((lat>=-13)&(lat<=-8))[0];sx=np.where((lon>=139)&(lon<=145.5))[0]
    la,lo=lat[sy],lon[sx];wet=np.isfinite(np.load(files['19930101'],mmap_mode='r').squeeze()[sy[0]:sy[-1]+1,sx[0]:sx[-1]+1])
    ops={k:operator(la,lo,wet,b) for k,b in BOXES.items()}
    source=PROJECT/'itf_data_organized/01_download_obtain_data/extract_ITF_data_from_nc.py';sp=importlib.util.spec_from_file_location('source_geometry',source);mod=importlib.util.module_from_spec(sp);sys.modules[sp.name]=mod;sp.loader.exec_module(mod)
    passage=next(p for p in mod.PASSAGES if p.key=='torres');pairs,ds,gx,gy=mod.build_transect_geometry(la,lo,passage);pairs=np.asarray(pairs);keep=wet[pairs[:,0],pairs[:,1]]
    normal=mod.transect_unit_normal(passage);assert np.allclose(normal,[1,0])
    points=np.c_[np.asarray(gy)[keep],np.asarray(gx)[keep]];widths=np.asarray(ds)[keep]
    with h5py.File(BATHY) as f:bl,bx,bz=[np.asarray(f[k]) for k in ['latitude','longitude','z']]
    yi,xi=np.argsort(bl),np.argsort(bx);bl,bx,bz=bl[yi],bx[xi],bz[np.ix_(yi,xi)]
    depth=-RegularGridInterpolator((bl,bx),bz)(points)
    np.savez_compressed(ROOT/'data/grid.npz',lat=la,lon=lo,wet=wet,section_lat=points[:,0],section_lon=points[:,1],section_width_m=widths,depth_m=depth,bathy_lat=bl,bathy_lon=bx,bathy_z=bz)
    geo={'section':[142.5,-9.2,142.5,-10.9],'positive':'west','snapped_lon':float(points[0,1]),'wet_cells':len(points),'wet_width_km':widths.sum()/1000,'reference_depth_m':dict(zip(['min','median','max'],np.percentile(depth[depth>0],[0,50,100]).tolist())),'bathy_land_mismatches':int((depth<=0).sum()),'boxes':BOXES,'selection':'fixed by geographic position before correlations; not optimized'}
    save_json(ROOT/'qa/geometry.json',geo)
    def one(d):
        f=np.load(files[f'{d:%Y%m%d}'],mmap_mode='r').squeeze()[sy[0]:sy[-1]+1,sx[0]:sx[-1]+1]
        return {'date':d,**{'glorys_'+k:mean(f,o) for k,o in ops.items()}}
    gp=ROOT/'data/cache_glorys.csv'
    if gp.exists():gg=read(gp)
    else:
        rows=[]
        with ThreadPoolExecutor(max_workers=6) as ex:
            for i,r in enumerate(ex.map(one,DATES)):
                rows.append(r)
                if (i+1)%2000==0:print('GLORYS',i+1,flush=True)
        gg=pd.DataFrame(rows).set_index('date');gg.to_csv(gp,index_label='date')
    raw=raw.join(gg);print('Global GLORYS SSH done',flush=True)
    avrows=[];ap=ROOT/'data/cache_aviso.csv'
    for year in ([] if ap.exists() else range(1993,2025)):
        p=AVISO/f'sla_global_daily_0125deg_{year}.nc'
        with h5py.File(p) as f:
            alat,alon=np.asarray(f['latitude']),np.asarray(f['longitude']);iy=np.where((alat>=-13)&(alat<=-8))[0];ix=np.where((alon>=139)&(alon<=145.5))[0]
            arr=np.asarray(f['sla'][:,iy[0]:iy[-1]+1,ix[0]:ix[-1]+1]);missing=arr==f['sla'].attrs['_FillValue'][0];arr=arr.astype(float)*float(f['sla'].attrs['scale_factor'][0]);arr[missing]=np.nan
            units=f['time'].attrs['units'];units=units.decode() if isinstance(units,bytes) else str(units);origin=pd.Timestamp(units.split('since ')[1]);dates=origin+pd.to_timedelta(np.asarray(f['time']),unit='D' if units.startswith('days') else 's')
        if year==1993:aops={k:operator(alat[iy],alon[ix],np.isfinite(arr[0]),b) for k,b in BOXES.items()}
        avrows.extend({'date':d,**{'aviso_'+k:mean(field,o) for k,o in aops.items()}} for d,field in zip(dates,arr) if d in DATES)
    if ap.exists():aa=read(ap)
    else:aa=pd.DataFrame(avrows).set_index('date');aa.to_csv(ap,index_label='date')
    raw=raw.join(aa);print('Global AVISO SSH done',flush=True)
    wfiles={re.search(r'(\d{8})',p.name)[1]:str(p) for p in WIND.glob('*.nc')};sample=next(Path(p) for p in wfiles.values() if Path(p).stat().st_size>0)
    with h5py.File(sample) as f:wl,wx=np.asarray(f['latitude']),np.asarray(f['longitude'])
    wlat=wl[(wl>=-13)&(wl<=-8)];wlon=wx[(wx>=139)&(wx<=145.5)]
    my=np.abs(la[:,None]-wlat).argmin(axis=0);mx=np.abs(lo[:,None]-wlon).argmin(axis=0);wwet=wet[np.ix_(my,mx)]
    wops={k:operator(wlat,wlon,wwet,b) for k,b in BOXES.items()}
    checkpoint=ROOT/'data/cache_wind.csv';previous=read(checkpoint) if checkpoint.exists() else pd.DataFrame()
    pending=DATES.difference(previous.index)
    args=[(d,wfiles.get(f'{d:%Y%m%d}'),wops,points,widths,wlat,wlon) for d in pending]
    rows=previous.reset_index(names='date').to_dict('records') if len(previous) else []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for i,row in enumerate(ex.map(wind_one,args,chunksize=16)):
            rows.append(row)
            if (i+1)%1000==0:
                pd.DataFrame(rows).set_index('date').sort_index().to_csv(checkpoint,index_label='date');print('Wind',len(rows),'/',len(DATES),'seconds',round(time.time()-start),flush=True)
    w=pd.DataFrame(rows).set_index('date').sort_index();w.to_csv(checkpoint,index_label='date');raw=raw.join(w[[k for k in w if k.startswith('westward_stress_') or k=='Fwind_west_Sv_day']])
    bad=w[~w.wind_available];missing=bad.index;bad.to_csv(ROOT/'qa/missing_raw_wind_dates.csv',index_label='date')
    for prod in ['glorys','aviso']:raw[prod+'_head_EW']=raw[prod+'_east']-raw[prod+'_west']
    pcs=SSH_PCS+WIND_PCS;a=anomaly(raw.drop(columns=pcs)).join(raw[pcs]);raw.to_csv(ROOT/'data/daily_raw.csv',index_label='date');a.to_csv(ROOT/'data/daily_anomalies.csv',index_label='date')
    assert np.isfinite(raw[['Q_Sv','glorys_head_EW','aviso_head_EW']].to_numpy()).all()
    assert np.isfinite(a[pcs].to_numpy()).all()
    save_json(ROOT/'qa/extraction.json',dict(status='passed',days=len(raw),missing_wind_total=len(missing),missing_wind_test=int(TEST.isin(missing).sum()),wind_missing_policy='no fill; paired valid days only; retain calendar gaps in statistics',global_SSH=str(SSH),global_AVISO=str(AVISO),raw_wind=str(WIND),target_hashes={str(p):sha(p) for p in qp},elapsed_seconds=time.time()-start))
    print('Extraction done',flush=True)

if __name__=='__main__':main()
