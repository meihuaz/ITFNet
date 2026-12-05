"""Read original 50-level NC once per day; fixed four-section geometry.
Save local strips and pressure/transport integrals. No credentials or source mutation.
"""
from pathlib import Path
import sys,os,json,time,argparse
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'.packages'))
import numpy as np
import gsw
from concurrent.futures import ProcessPoolExecutor
RHO=1025.;G=9.81;EARTH=6371000.
DEFS={'makassar':('h',.8,119.,120.3),'halmahera':('h',-.9,128.3,130.4),'timor':('v',126.,-14.4,-9.),'ombai':('v',124.9,-9.1,-8.3)}
BANDS={'0_100':(0,100),'100_300':(100,300),'300_500':(300,500),'500_1000':(500,1000),'1000_1500':(1000,1500),'1500_2000':(1500,2000),'2000_bottom':(2000,6000),'0_300':(0,300),'0_500':(0,500),'full':(0,6000)}
def overlap(coord,lo,hi):
    e=np.r_[coord[0]-(coord[1]-coord[0])/2,(coord[:-1]+coord[1:])/2,coord[-1]+(coord[-1]-coord[-2])/2]
    w=np.maximum(0,np.minimum(e[1:],hi)-np.maximum(e[:-1],lo));ix=np.flatnonzero(w>1e-8);return ix,w[ix]
def geometry(path):
    import netCDF4 as nc
    with nc.Dataset(path) as ds:
        z=np.asarray(ds['depth'][:],float);lat=np.asarray(ds['latitude'][:],float);lon=np.asarray(ds['longitude'][:],float)
    assert len(z)==50
    out={};edges=np.r_[0,(z[:-1]+z[1:])/2,z[-1]+(z[-1]-z[-2])/2]
    for name,(axis,pos,lo,hi) in DEFS.items():
        coord=lon if axis=='h' else lat;ix,w=overlap(coord,lo,hi);normal=lat if axis=='h' else lon;center=int(abs(normal-pos).argmin())
        width=w*np.pi/180*EARTH*(np.cos(np.deg2rad(normal[center])) if axis=='h' else 1)
        if axis=='h':yy,xx=np.meshgrid(lat[center-3:center+4],lon[ix],indexing='ij')
        else:xx,yy=np.meshgrid(lon[center-3:center+4],lat[ix],indexing='ij')
        c=coord[ix];dx=np.diff(c)*np.pi/180*EARTH*(np.cos(np.deg2rad(normal[center])) if axis=='h' else 1)
        fw=np.maximum(0,np.minimum(c[1:],hi)-np.maximum(c[:-1],lo))*np.pi/180*EARTH*(np.cos(np.deg2rad(normal[center])) if axis=='h' else 1)
        out[name]={'axis':axis,'center':center,'i0':int(ix[0]),'i1':int(ix[-1])+1,'depth':z,'interfaces':edges,'lat':yy,'lon':xx,'width':width,'dx':dx,'face_width':fw}
    return out
def extract(ds,g):
    c=g['center'];i,j=g['i0'],g['i1'];h=g['axis']=='h';out=[]
    for key in ['so','thetao']:
        v=ds[key];v.set_var_chunk_cache(8*1024**2,1009,.5)
        a=np.ma.filled(v[0,:,c-3:c+4,i:j] if h else v[0,:,i:j,c-3:c+4],np.nan).astype('float32')
        out.append(a if h else a.transpose(0,2,1))
    eta=np.ma.filled(ds['zos'][0,c-3:c+4,i:j] if h else ds['zos'][0,i:j,c-3:c+4],np.nan).astype('float32');eta=eta if h else eta.T
    key='vo' if h else 'uo';v=ds[key];v.set_var_chunk_cache(8*1024**2,1009,.5)
    vel=np.ma.filled(v[0,:,c,i:j] if h else v[0,:,i:j,c],np.nan).astype('float32')
    return np.stack(out),eta,vel
def integrate(ts,eta,vel,g,extra=False):
    z=g['depth'];lat=g['lat'];lon=g['lon'];wet=np.isfinite(ts[0]);vw=np.isfinite(vel);wc=wet[:,3]&vw;face=wc[:,:-1]&wc[:,1:];h=g['axis']=='h'
    assert np.array_equal(wet,np.isfinite(ts[1])), 'temperature/salinity mask mismatch'
    if 'wet_reference' in g:assert np.array_equal(wet,g['wet_reference']) and np.array_equal(vw,g['velocity_wet_reference']), 'time-varying ocean mask'
    assert np.all(np.diff(wet.astype(int),axis=0)<=0), 'noncontiguous vertical water column'
    assert np.isfinite(eta[wet[0]]).all()
    press=gsw.p_from_z(-z[:,None,None],lat[None]);sa=gsw.SA_from_SP(ts[0].astype(float),press,lon[None],lat[None]);ct=gsw.CT_from_pt(sa,ts[1].astype(float));rho=gsw.rho(sa,ct,press)
    dr=np.nan_to_num(rho-RHO);integ=np.empty_like(dr);integ[0]=dr[0]*z[0];integ[1:]=integ[:1]+np.cumsum((dr[1:]+dr[:-1])*.5*np.diff(z)[:,None,None],axis=0)
    den=G*integ;sur=np.broadcast_to(RHO*G*eta.astype(float)[None],den.shape);total=sur+den
    terms={'surface':sur,'density':den,'total':total};v=-vel.astype(float) # south or west positive
    # Cross-sectional geostrophic-equivalent velocity, sign aligned with diagnosed Q.
    f=gsw.f(lat[3]);ff=(f[:-1]+f[1:])/2;crosssign=-1 if h else 1
    normals={s:wet[:,3-s:4+s].all(axis=1)&vw for s in [1,3]}
    L={s:((lat[3+s]-lat[3-s]) if h else (lon[3+s]-lon[3-s])*np.cos(np.deg2rad(lat[3])))*np.pi/180*EARTH for s in [1,3]}
    row={};geo=[]
    for layer,(lo,hi) in BANDS.items():
        dz=np.maximum(0,np.minimum(g['interfaces'][1:],hi)-np.maximum(g['interfaces'][:-1],lo));area=dz[:,None]*g['width'][None];fa=dz[:,None]*g['face_width'][None];original=float((area*vw).sum());crossarea=float((fa*face).sum())
        row['Q_'+layer]=float(np.nansum(v*area)/1e6)
        row['Qcross_'+layer]=float(np.sum(np.where(face,(v[:,:-1]+v[:,1:])/2,0)*fa)/1e6) if crossarea else np.nan
        for term,pp in terms.items():
            grad=np.diff(pp[:,3],axis=1)/g['dx'][None]
            row[f'Gcross_{term}_{layer}']=float(np.sum(np.where(face,grad,0)*fa)/crossarea) if crossarea else np.nan
            row[f'Qg_{term}_{layer}']=float(np.sum(np.where(face,crosssign*grad/(RHO*ff[None]),0)*fa)/1e6) if crossarea else np.nan
        for s,mask in normals.items():
            cover=float((area*mask).sum());row[f'Qalong{s}_{layer}']=float(np.sum(np.where(mask,v,0)*area)/1e6) if cover else np.nan
            for term,pp in terms.items():
                accel=(pp[:,3+s]-pp[:,3-s])/(RHO*L[s][None]);row[f'F{s}_{term}_{layer}']=float(np.sum(np.where(mask,accel,0)*area)*86400/1e6) if cover else np.nan
            if extra:geo.append({'layer':layer,'kind':'along','span':s,'covered_area_m2':cover,'original_area_m2':original,'coverage':cover/original if original else None})
        if extra:geo.append({'layer':layer,'kind':'cross','span':0,'covered_area_m2':crossarea,'original_area_m2':original,'coverage':crossarea/original if original else None})
    for k in ['Qg','F1','F3']:
        for layer in BANDS:
            assert np.isclose(row[f'{k}_surface_{layer}']+row[f'{k}_density_{layer}'],row[f'{k}_total_{layer}'],atol=1e-7,equal_nan=True)
    assert np.isclose(sum(row['Q_'+l] for l in list(BANDS)[:7]),row['Q_full'],atol=1e-9)
    # Independent dynamic-height integration at each column (pilot only, then separately all cache).
    checks={}
    if extra:
        k=int(np.flatnonzero(z>=500)[0]);jj=np.flatnonzero(face[k])
        if len(jj):
            j=int(jj[0]);dif=rho[:k+1,3,j+1]-rho[:k+1,3,j];man=G*np.trapz(np.r_[dif[0],dif],np.r_[0,z[:k+1]])+sur[k,3,j+1]-sur[k,3,j];checks['scalar_pressure_error_Pa']=float(abs(man-(total[k,3,j+1]-total[k,3,j])));assert checks['scalar_pressure_error_Pa']<1e-6
        checks['wet_cells']=int(wc.sum());checks['velocity_TS_mask_difference']=int(np.sum(wet[:,3]!=vw));checks['deepest_wet_center_m']=float(np.max(np.where(vw,z[:,None],0)));checks['f_range']=[float(f.min()),float(f.max())]
    return row,geo,checks
def day_job(task):
    import netCDF4 as nc
    i,path,geoms=task;out={}
    with nc.Dataset(path) as ds:
        day=nc.num2date(ds['time'][0],ds['time'].units).strftime('%Y-%m-%d')
        for name,g in geoms.items():
            ts,ssh,v=extract(ds,g);row,_,_=integrate(ts,ssh,v,g);out[name]=(ts,ssh,v,row)
    return i,day,out
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');ap.add_argument('--workers',type=int,default=6);a=ap.parse_args();start=time.time()
    manifest=json.loads((ROOT.parent/'maluku_full_depth_20261103/manifest.json').read_text());dates=np.array([r['date'] for r in manifest],dtype='datetime64[D]');assert len(dates)==11672
    geoms=geometry(next(r['path'] for r in manifest if r['date']=='2022-01-01'));(ROOT/'manifest.json').write_text(json.dumps(manifest))
    for name,g in geoms.items():
        d=ROOT/name;d.mkdir(exist_ok=True);np.savez_compressed(d/'coordinates.npz',dates=dates,**{k:v for k,v in g.items() if isinstance(v,np.ndarray)});meta={k:v for k,v in g.items() if not isinstance(v,np.ndarray)};meta.update(requested=DEFS[name],positive='south' if g['axis']=='h' else 'west');(d/'geometry_definition.json').write_text(json.dumps(meta))
    if a.pilot:
        pilots=[]
        for day in ['1993-01-01','2022-01-01','2024-01-01']:
            i=int(np.flatnonzero(dates==np.datetime64(day))[0]);t=time.time();_,actual,out=day_job((i,manifest[i]['path'],geoms));assert actual==day
            for name,(ts,ssh,v,row) in out.items():
                _,geo,checks=integrate(ts,ssh,v,geoms[name],True);np.savez_compressed(ROOT/name/f'pilot_{day}.npz',TS=ts,SSH=ssh,velocity=v);(ROOT/name/'coverage.json').write_text(json.dumps(geo,indent=2));pilots.append({'strait':name,'date':day,'checks':checks,'Q_full':row['Q_full'],'seconds_day_all_straits':time.time()-t})
            print('pilot',day,round(time.time()-t,1),flush=True)
        (ROOT/'pilot.json').write_text(json.dumps(pilots,indent=2));print(json.dumps(pilots));return
    arrays={};metrics={};columns={}
    for name,g in geoms.items():
        d=ROOT/name;n=len(g['width']);arrays[name]={}
        for key,shape in [('TS',(len(dates),2,50,7,n)),('SSH',(len(dates),7,n)),('velocity',(len(dates),50,n))]:
            p=d/(key+'.npy');old=p.exists();arr=np.lib.format.open_memmap(p,mode='r+' if old else 'w+',dtype='float32',shape=shape)
            if not old:arr[:]=np.nan;arr.flush()
            arrays[name][key]=arr
        pilot=np.load(d/'pilot_2022-01-01.npz');g['wet_reference']=np.isfinite(pilot['TS'][0]);g['velocity_wet_reference']=np.isfinite(pilot['velocity']);row,_,_=integrate(pilot['TS'],pilot['SSH'],pilot['velocity'],g);columns[name]=list(row);(d/'columns.json').write_text(json.dumps(columns[name]));p=d/'raw_metrics.npy';old=p.exists();metrics[name]=np.lib.format.open_memmap(p,mode='r+' if old else 'w+',dtype='float64',shape=(len(dates),len(row)))
        if not old:metrics[name][:]=np.nan;metrics[name].flush()
    dp=ROOT/'completed.npy';done=np.load(dp) if dp.exists() else np.zeros(len(dates),bool)
    pending=[i for lo,hi in [('2020-01-01','2024-12-15'),('1993-01-01','2019-12-31')] for i in np.flatnonzero((dates>=np.datetime64(lo))&(dates<=np.datetime64(hi))&~done)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for st in range(0,len(pending),48):
            batch=pending[st:st+48]
            for i,day,out in pool.map(day_job,[(i,manifest[i]['path'],geoms) for i in batch]):
                assert day==str(dates[i])
                for name,(ts,ssh,v,row) in out.items():
                    arrays[name]['TS'][i]=ts;arrays[name]['SSH'][i]=ssh;arrays[name]['velocity'][i]=v;metrics[name][i]=[row[k] for k in columns[name]]
            for ars in arrays.values():
                for arr in ars.values():arr.flush()
            for arr in metrics.values():arr.flush()
            done[batch]=True;np.save(ROOT/'completed.tmp.npy',done);os.replace(ROOT/'completed.tmp.npy',dp)
            status={'complete_days':int(done.sum()),'total':len(dates),'elapsed_seconds':time.time()-start,'last_date':str(dates[batch[-1]])};(ROOT/'progress.json').write_text(json.dumps(status));print(json.dumps(status),flush=True)
    status['status']='complete';(ROOT/'complete.json').write_text(json.dumps(status));print('DONE',flush=True)
if __name__=='__main__':main()
