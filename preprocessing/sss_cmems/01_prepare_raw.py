"""第1步：核对重复日期，用同盘硬链接保存唯一日期的原始 NC。"""
from collections import defaultdict
import os
import re
import numpy as np
import pandas as pd
import xarray as xr
from config import *

def main():
    RAW.mkdir(parents=True,exist_ok=True)
    groups=defaultdict(list)
    for f in SOURCE.rglob('*.nc'):
        match=re.search(r'\d{4}-\d{2}-\d{2}',f.name)
        if not match:raise ValueError(f'No date: {f}')
        groups[match.group()].append(f)
    assert pd.DatetimeIndex(sorted(groups)).equals(pd.date_range(START,END))
    duplicates=[];rows=[]
    for i,(day,files) in enumerate(sorted(groups.items()),1):
        files=sorted(files,key=lambda p:('_(1)' in p.name,str(p)))
        selected=files[0]
        if len(files)>1:
            with xr.open_dataset(selected,engine='h5netcdf') as ref:
                for other in files[1:]:
                    with xr.open_dataset(other,engine='h5netcdf') as ds:
                        assert np.array_equal(ref.sos.values,ds.sos.values,equal_nan=True),f'Conflicting duplicates: {day}'
                        assert all(np.array_equal(ref[k],ds[k]) for k in ['time','depth','latitude','longitude'])
                    duplicates.append({'date':day,'selected':str(selected),'excluded':str(other),'decoded_values_coordinates_equal':True,
                                       'selected_sha256':sha(selected),'excluded_sha256':sha(other)})
        target=RAW/f'cmems_sss_{day.replace("-","")}.nc'
        if not target.exists():os.link(selected,target)
        assert os.path.samefile(selected,target),'Existing raw output does not reference selected source'
        rows.append({'date':day,'file':target.name,'source':str(selected),'bytes':selected.stat().st_size,'storage':'NTFS hardlink','samefile_verified':True})
        if i%1000==0:print(f'Raw {i}/{len(groups)}',flush=True)
    save_json(RAW/'manifest.json',{'files':rows,'duplicates':duplicates,'note':'Original NC data are shared by hardlinks; processing never edits them. Removing one link leaves other links valid.'})
    print(f'Raw complete: {len(rows)} unique daily files, {len(duplicates)} equivalent duplicates excluded.',flush=True)

if __name__=='__main__':main()
