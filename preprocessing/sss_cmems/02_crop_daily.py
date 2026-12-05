"""第2步：按 SSS 原裁剪范围和坐标方向，从原始 NC 提取逐日海表盐度。"""
import numpy as np
import pandas as pd
import xarray as xr
from config import *

def main():
    CROP.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((RAW/'manifest.json').read_text(encoding='utf-8'))
    rows=[];lat0=lon0=None;units=set()
    for i,r in enumerate(manifest['files'],1):
        with xr.open_dataset(RAW/r['file'],engine='h5netcdf') as ds:
            assert ds.sos.dims==('time','depth','latitude','longitude')
            assert ds.sizes['time']==ds.sizes['depth']==1 and float(ds.depth.values[0])==0
            date=pd.Timestamp(ds.time.values[0]);assert str(date.date())==r['date']
            assert date==date.normalize()
            da=ds.sos.isel(time=0,depth=0)
            lon=((da.longitude.values+180)%360)-180
            da=da.assign_coords(longitude=lon).sortby('longitude').sortby('latitude')
            da=da.sel(latitude=slice(-15,10),longitude=slice(100,140))
            lat,lon=da.latitude.values,da.longitude.values
            if lat0 is None:
                lat0,lon0=lat.copy(),lon.copy()
                np.save(CROP/'lat.npy',lat);np.save(CROP/'lon.npy',lon)
            else:assert np.array_equal(lat,lat0) and np.array_equal(lon,lon0)
            values=np.asarray(da.values,dtype=np.float32)
            # Same sentinel handling as the existing CMEMS crop script; CF scaling decoded by xarray.
            for bad in [-9999.,-32767.]:values[np.isclose(values,bad)]=np.nan
            assert not np.isinf(values).any() and np.isfinite(values).any()
            assert np.nanmin(values)>=0 and np.nanmax(values)<=50
            units.add(ds.sos.attrs.get('units','unknown'))
            target=CROP/f'cmems_sss_{date:%Y%m%d}.npy'
            np.save(target,values)
            rows.append({'date':r['date'],'file':target.name,'raw_file':r['file'],'split':split_name(date)})
        if i%365==0:print(f'Crop {i}/{len(manifest["files"])}: {r["date"]}',flush=True)
    assert pd.DatetimeIndex([r['date'] for r in rows]).equals(pd.date_range(START,END))
    assert units=={'.001'},units
    save_json(CROP/'manifest.json',{'daily_files':rows,'shape':list(values.shape),'units':list(units),'cf_decoding':True,'start':START,'end':END})
    print(f'Crop complete: {len(rows)} days.',flush=True)

if __name__=='__main__':main()
