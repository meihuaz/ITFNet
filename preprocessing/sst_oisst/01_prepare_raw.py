"""第1步：整理原始全球日数据、核对日期，并用硬链接避免重复占用约50GB。"""
import os
import re
import numpy as np
import pandas as pd
import xarray as xr
from config import *

def link_file(source, target):
    if target.exists():
        if not os.path.samefile(source, target):
            raise FileExistsError(f'Existing file is not the expected source link: {target}')
    else:
        os.link(source, target)

def main():
    RAW.mkdir(parents=True, exist_ok=True)
    found = {}
    for group in ['train', 'validation', 'test']:
        for path in sorted((SOURCE/group).glob('*.npy')):
            match = re.fullmatch(r'(\d{4})_(\d{3})', path.stem)
            if not match:
                raise ValueError(f'Unexpected source filename: {path}')
            year, doy = map(int, match.groups())
            date = pd.Timestamp(year=year, month=1, day=1) + pd.Timedelta(days=doy-1)
            assert date.year == year and date not in found, path
            assert split_name(date) == group, path
            found[date] = path
    dates = pd.date_range(START, END)
    assert sorted(found) == list(dates), 'Source dates are missing, duplicated or outside expected coverage'
    with xr.open_dataset(SOURCE_NC, engine='h5netcdf') as ds:
        lat, lon = ds.lat.values, ds.lon.values
        assert np.array_equal(lat, -89.875 + .25*np.arange(720))
        assert np.array_equal(lon, .125 + .25*np.arange(1440))
        assert ds.sst.attrs['units'] == 'degC'
        for day in ['2025-01-01', '2025-07-01', '2025-12-31']:
            assert np.array_equal(ds.sst.sel(time=day).values, np.load(found[pd.Timestamp(day)]), equal_nan=True), day
        np.save(RAW/'lat.npy', lat)
        np.save(RAW/'lon.npy', lon)
    records = []
    for date, source in sorted(found.items()):
        field = np.load(source, mmap_mode='r')
        assert field.shape == (720,1440) and field.dtype == np.float32, source
        del field
        name = f'oisst_{date:%Y%m%d}.npy'
        link_file(source, RAW/name)
        records.append({'date': str(date.date()), 'file': name, 'source': str(source), 'bytes': source.stat().st_size})
        if len(records) % 1000 == 0:
            print(f'Raw links {len(records)}/{len(dates)}', flush=True)
    link_file(SOURCE_NC, RAW/SOURCE_NC.name)
    save_json(RAW/'manifest.json', {
        'source': str(SOURCE), 'dates': [START,END], 'files': records,
        'storage': 'NTFS hardlinks; read-only use; writing either link alters the same underlying data',
        'units': 'degC', 'shape': [720,1440], 'latitude_order': 'south to north',
        'longitude_order': '0.125 to 359.875 east',
        'coordinate_provenance': '2025 NetCDF and original preprocess/crop code; original older NetCDF files not available here',
        'nc_sample_days_verified': ['2025-01-01','2025-07-01','2025-12-31'],
        'logical_npy_bytes': sum(r['bytes'] for r in records)})
    print(f'Raw daily files: {len(records)}; {START} to {END}', flush=True)

if __name__ == '__main__':
    main()
