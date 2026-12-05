"""Extract fixed physical indices, model features and section geometry."""
from config import *
from concurrent.futures import ThreadPoolExecutor
from scipy.interpolate import RegularGridInterpolator
import h5py, importlib.util, sys, re

def main():
    setup()
    source=[]
    qpaths=[PROJECT/'dataset/transport'/n for n in ['train_timeseries_all_depth.csv','validation_timeseries_all_depth.csv','test_timeseries_all_depth_common_dates_2022-2024-12-15.csv']]
    q=pd.concat([read(p).halmahera for p in qpaths]);assert q.index.equals(DATES)
    raw=(-q).rename('Q_Sv').to_frame();source+=qpaths
    for folder,name,pcs,prefix in [('ssh_glorys','SSH_GLORYS',SSH_PCS,'ssh_'),('windstress_era5','SSW_ERA5',WIND_PCS,'')]:
        p=PROJECT/f'dataset/EOF/{folder}/features/{name}_EOF_features_100E-140E_15S-10N.csv'
        f=read(p);f.columns=[prefix+c for c in f.columns]
        raw=raw.join(f[pcs],validate='one_to_one');source.append(p)
    # Existing regional means use the same fields and fixed masks; spot-checked below.
    rp=ROOT.parent/'ombai_fig4_alignment/data/daily_raw.csv'
    rc=[f'{p}_R{k}' for p in ['glorys','aviso'] for k in [1,8]]
    raw=raw.join(read(rp)[rc],validate='one_to_one');source.append(rp)
    wp=ROOT.parent/'lombok_timor_dynamics/data/physical_indices_raw.csv'
    raw=raw.join(read(wp)[['taux_W5','taux_W6']],validate='one_to_one');source.append(wp)
    lat,lon=[np.load(SSH/f'{n}.npy') for n in ['lat','lon']]
    paths=list(SSH.glob('mercator*.npy'))
    sf={re.search(r'mean_(\d{8})',p.name)[1]:p for p in paths}
    assert len(sf)==len(paths) and all(f'{d:%Y%m%d}' in sf for d in DATES)
    wet=np.isfinite(np.load(sf['19930101']).squeeze())
    wlat,wlon=[np.load(WIND/f'{n}.npy') for n in ['lat','lon']]
    wy=np.abs(lat[:,None]-wlat).argmin(axis=0);wx=np.abs(lon[:,None]-wlon).argmin(axis=0)
    wwet=wet[np.ix_(wy,wx)];wo=operator(wlat,wlon,wwet,LOCAL)
    w3o=operator(wlat,wlon,wwet,[127,140,-2,10])
    alat,alon=[np.load(AVISO/f'{n}.npy') for n in ['lat','lon']]
    av=np.load(AVISO/'sla.npy',mmap_mode='r');ad=pd.DatetimeIndex(np.load(AVISO/'dates.npy'))
    assert ad.is_unique and DATES.isin(ad).all()
    awet=np.isfinite(av[ad.get_loc(DATES[0])].squeeze())
    so={n:operator(lat,lon,wet,b) for n,b in BOXES.items()}
    ao={n:operator(alat,alon,awet,b) for n,b in BOXES.items()}
    p=PROJECT/'itf_data_organized/01_download_obtain_data/extract_ITF_data_from_nc.py';source.append(p)
    spec=importlib.util.spec_from_file_location('original_geometry',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    passage=next(p for p in m.PASSAGES if p.key=='halmahera')
    pairs,ds,sx,sy=m.build_transect_geometry(lat,lon,passage)
    nx,ny=m.transect_unit_normal(passage);assert abs(nx)<1e-12 and abs(ny-1)<1e-12
    pairs=np.asarray(pairs);keep=wet[pairs[:,0],pairs[:,1]]
    points=np.c_[np.asarray(sy)[keep],np.asarray(sx)[keep]];widths=np.asarray(ds)[keep]
    # Independent endpoint-clipped widths on a latitude circle.
    edges=np.r_[lon[0]-(lon[1]-lon[0])/2,(lon[:-1]+lon[1:])/2,lon[-1]+(lon[-1]-lon[-2])/2]
    overlap=np.maximum(0,np.minimum(edges[1:],130.4)-np.maximum(edges[:-1],128.3))
    independent=overlap[pairs[keep,1]]*np.pi/180*6371000*np.cos(np.deg2rad(-.9))
    assert np.allclose(widths,independent,rtol=1e-3),np.max(abs(widths-independent))
    with h5py.File(BATHY) as f:
        bl,bx,bz=[np.array(f[n]) for n in ['latitude','longitude','z']]
    yi,xi=np.argsort(bl),np.argsort(bx);bl,bx,bz=bl[yi],bx[xi],bz[np.ix_(yi,xi)]
    depth=-RegularGridInterpolator((bl,bx),bz)(points)
    bkeep=(bl>=-4)&(bl<=3);xkeep=(bx>=126)&(bx<=133)
    np.savez_compressed(ROOT/'data/grid.npz',lat=lat,lon=lon,wet=wet,labels=np.load(LABEL),
        section_lat=points[:,0],section_lon=points[:,1],section_width_m=widths,depth_m=depth,
        bathy_lat=bl[bkeep],bathy_lon=bx[xkeep],bathy_z=bz[np.ix_(bkeep,xkeep)])
    geo={'section_endpoints':[128.3,-.9,130.4,-.9],'positive':'south','source_positive':'north','snapped_lat':float(points[0,0]),
         'wet_width_km':float(widths.sum()/1000),'wet_cells':len(widths),'reference_depth_m':dict(zip(['min','median','max'],np.percentile(depth[depth>0],[0,50,100]).tolist())),
         'bathy_land_mismatches':int((depth<=0).sum()),'boxes':BOXES,'local_wind':LOCAL,'bathy_source':str(BATHY),
         'sampling':{p:{n:{'cells':len(o[0]),'centroid_lat':float(np.average(la[o[0]],weights=o[2])),'centroid_lon':float(np.average(lo[o[1]],weights=o[2]))} for n,o in ops.items()} for p,la,lo,ops in [('glorys',lat,lon,so),('aviso',alat,alon,ao)]}}
    # Common GLORYS south-to-north distance; pressure proxy, not a local budget.
    gs=geo['sampling']['glorys'];dy=(gs['north']['centroid_lat']-gs['south']['centroid_lat'])*np.pi/180*6371000
    geo['north_south_meridional_distance_m']=dy;save_json(ROOT/'qa/geometry.json',geo)
    yi,xi=np.argsort(wlat),np.argsort(wlon)
    checks=[];probes=set(pd.to_datetime(['1993-01-01','2000-02-29','2019-12-31','2022-01-01','2024-12-15']))
    # Reconstruct existing regional mask to validate cached SSH means.
    cg=np.load(ROOT.parent/'ombai_dynamics/data/grid_masks.npz');labels=np.load(LABEL)
    ay=np.abs(lat[:,None]-alat).argmin(axis=0);ax=np.abs(lon[:,None]-alon).argmin(axis=0)
    rops={}
    for prod,la,lo,lm,wetmask in [('glorys',lat,lon,labels,cg['wet']),('aviso',alat,alon,labels[np.ix_(ay,ax)],cg['aviso_wet'])]:
        for k in [1,8]:
            y,x=np.where((lm==k)&wetmask);rops[prod,k]=(y,x,np.cos(np.deg2rad(la[y])))
    def one(d):
        s=np.load(sf[f'{d:%Y%m%d}'],mmap_mode='r').squeeze();a=av[ad.get_loc(d)].squeeze()
        ty=np.load(WIND/'tauy'/f'{d:%Y%m%d}.npy',mmap_mode='r').mean(axis=0,dtype=float)
        tx=np.load(WIND/'taux'/f'{d:%Y%m%d}.npy',mmap_mode='r').mean(axis=0,dtype=float)
        stress=RegularGridInterpolator((wlat[yi],wlon[xi]),ty[np.ix_(yi,xi)])(points)
        assert np.isfinite(stress).all()
        row={'date':d,'tauy_local':mean(ty,wo),'taux_local':mean(tx,wo),'taux_W3':mean(tx,w3o),'tauy_W3':mean(ty,w3o),'section_tauy':float(stress@widths/widths.sum()),'Fwind_Sv_day':float(-stress@widths/1025*86400/1e6)}
        for prod,field,ops in [('glorys',s,so),('aviso',a,ao)]:
            row.update({f'{prod}_{n}':mean(field,o) for n,o in ops.items()})
            if d in probes:
                for k in [1,8]:
                    error=mean(field,rops[prod,k])-raw.loc[d,f'{prod}_R{k}']
                    # Historical AVISO cache stored float32 weighted means;
                    # 1 micrometre tolerance is far below physical precision.
                    assert abs(error)<1e-6,(d,prod,k,error)
                    checks.append({'date':str(d.date()),'variable':f'{prod}_R{k}','error':float(error)})
        if d in probes:
            # Independent two-stage interpolation at each section point.
            st=ty[np.ix_(yi,xi)];v=np.array([np.interp(pt[0],wlat[yi],[np.interp(pt[1],wlon[xi],r) for r in st]) for pt in points])
            assert np.allclose(stress,v,atol=1e-13)
            checks.append({'date':str(d.date()),'variable':'section_interpolation','error':float(np.max(abs(stress-v)))})
        return row
    print(f'Extracting {len(DATES)} days; {len(widths)} section wet cells; width {widths.sum()/1000:.2f} km',flush=True)
    rows=[]
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i,row in enumerate(ex.map(one,DATES)):
            rows.append(row)
            if (i+1)%1000==0:print(f'{i+1}/{len(DATES)}',flush=True)
    raw=raw.join(pd.DataFrame(rows).set_index('date'),validate='one_to_one')
    for prod in ['glorys','aviso']:
        raw[prod+'_head_SN']=raw[prod+'_south']-raw[prod+'_north']
        raw[prod+'_head_EW']=raw[prod+'_east']-raw[prod+'_west']
        raw[prod+'_accel_north']=9.81*raw[prod+'_head_SN']/dy
    assert raw.index.equals(DATES) and np.isfinite(raw.to_numpy()).all()
    raw.to_csv(ROOT/'data/daily_raw.csv',index_label='date')
    pcs=SSH_PCS+WIND_PCS
    an=anomaly(raw.drop(columns=pcs)).join(raw[pcs]);an.to_csv(ROOT/'data/daily_anomalies.csv',index_label='date')
    pd.DataFrame(checks).to_csv(ROOT/'qa/source_checks.csv',index=False)
    source += [EDGE,LABEL,SSH/'lat.npy',SSH/'lon.npy',WIND/'lat.npy',WIND/'lon.npy']
    save_json(ROOT/'qa/extraction.json',{'status':'passed','days':len(raw),'missing_values':0,'checks':len(checks),
        'source_hashes':{str(p):sha(p) for p in source},'field_roots':list(map(str,[SSH,WIND,AVISO])),
        'AVISO_version':'Legacy 0.125-degree report cache; identical source used by Java original report.',
        'wind_units':'N m-2; mean of 8 daily instantaneous stress samples',
        'transport':'Southward-positive Q = minus original GLORYS halmahera column; source unchanged',
        'anomaly':'1993-2019 month-day mean,365-day circular31-day smoothing,Feb29 neighbor interpolation; PCs unchanged',
        'region_selection':'Fixed geometry before computing correlations; no search for highest correlation'})
    print('Extraction passed',flush=True)

if __name__=='__main__':main()
