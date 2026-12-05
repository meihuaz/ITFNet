"""Extract fixed Java Sea physical indices; no response-based spatial selection.

Reuses and independently spot-checks the existing GLORYS/ERA5 regional cache.
Original fields are read-only. All outputs remain in this directory.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import re
import sys
import time
import zipfile
import io

import h5py
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
import xarray as xr

from config import (
    ROOT, PROJECT, OLD, WIND, SSH, AVISO, BATHY, PC_PATH, PCS, DATES,
    WIND_BOXES, SSH_BOXES, RHO, setup, write_json, anomalies,
)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def provenance(path, hashed=True):
    s = path.stat()
    d = {'path': str(path), 'bytes': s.st_size, 'mtime_ns': s.st_mtime_ns}
    if hashed:
        d['sha256'] = sha(path)
    return d


def read_daily(path, columns):
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    assert isinstance(frame.index, pd.DatetimeIndex), str(path)
    assert frame.index.is_unique and frame.index.is_monotonic_increasing, str(path)
    assert DATES.isin(frame.index).all(), str(path)
    out = frame.loc[DATES, columns].copy()
    assert out.index.equals(DATES) and np.isfinite(out.to_numpy()).all(), str(path)
    return out


def make_operator(lat, lon, wet, box):
    x0, x1, y0, y1 = box
    mask = wet & (lat[:, None] >= y0) & (lat[:, None] <= y1)
    mask &= (lon[None, :] >= x0) & (lon[None, :] <= x1)
    yy, xx = np.where(mask)
    assert len(yy) > 5, (box, len(yy))
    weights = np.cos(np.deg2rad(lat[yy]))
    return yy, xx, weights


def regional_mean(field, op):
    y, x, weights = op
    values = field[y, x]
    ok = np.isfinite(values)
    assert weights[ok].sum() / weights.sum() >= .95, 'Insufficient valid weighted ocean coverage'
    return float(np.average(values[ok], weights=weights[ok]))


def describe(lat, lon, op):
    y, x, w = op
    w = w.astype(np.float64) / w.sum(dtype=np.float64)
    return {'wet_cells': len(y), 'centroid_lat': float(lat[y] @ w),
            'centroid_lon': float(lon[x] @ w)}


def main():
    setup()
    began = time.monotonic()
    print('Loading original transport, cached regional indices and wind PCs', flush=True)
    columns = ['taux_java_local', 'tauy_java_upstream', 'taux_java_upstream',
               'tauy_java_local', 'ssh_java_west', 'ssh_java_east']
    cache_path = OLD / 'data/physical_indices_raw.csv'
    raw = read_daily(cache_path, columns).rename(columns={
        'ssh_java_west': 'ssh_glorys_west', 'ssh_java_east': 'ssh_glorys_east'})
    paths = [PROJECT / 'dataset/transport' / n for n in [
        'train_timeseries_all_depth.csv', 'validation_timeseries_all_depth.csv',
        'test_timeseries_all_depth_common_dates_2022-2024-12-15.csv']]
    qs = []
    for path in paths:
        f = pd.read_csv(path, usecols=['time', 'java'], parse_dates=['time']).set_index('time')
        assert f.index.is_unique and f.index.is_monotonic_increasing
        qs.append(f)
    q = pd.concat(qs)
    assert q.index.is_unique and q.index.equals(DATES)
    cached_q = read_daily(OLD / 'data/transports.csv', ['java'])
    transport_max_error = float(np.max(np.abs(q.java.to_numpy() - cached_q.java.to_numpy())))
    assert transport_max_error < 1e-12, transport_max_error
    raw['Q_Sv'] = q.java
    pc = read_daily(PC_PATH, PCS)
    raw = raw.join(pc, validate='one_to_one')
    ssh_pc_path = PROJECT / 'dataset/EOF/ssh_glorys/features/SSH_GLORYS_EOF_features_100E-140E_15S-10N.csv'
    ssh_pc_names = ['ssh_cluster_3_pc1']
    raw = raw.join(read_daily(ssh_pc_path, ['cluster_3_pc1']).rename(columns={'cluster_3_pc1':'ssh_cluster_3_pc1'}), validate='one_to_one')
    assert raw.index.equals(DATES)

    slat, slon = [np.load(SSH / (n + '.npy')) for n in ['lat', 'lon']]
    wlat, wlon = [np.load(WIND / (n + '.npy')) for n in ['lat', 'lon']]
    assert np.all(np.diff(slat) > 0) and np.all(np.diff(slon) > 0)
    source_paths = list(SSH.glob('mercator*.npy'))
    source_days = [re.search(r'mean_(\d{8})', p.name)[1] for p in source_paths]
    assert len(source_days) == len(set(source_days)), 'Duplicate GLORYS source date; resolve product version explicitly'
    files = dict(zip(source_days, source_paths))
    assert all(f'{d:%Y%m%d}' in files for d in DATES)
    wet = np.isfinite(np.load(files['19930101'], mmap_mode='r').squeeze())
    near_y = np.argmin(np.abs(slat[:, None] - wlat[None, :]), axis=0)
    near_x = np.argmin(np.abs(slon[:, None] - wlon[None, :]), axis=0)
    wwet = wet[np.ix_(near_y, near_x)]
    sops = {n: make_operator(slat, slon, wet, b) for n, b in SSH_BOXES.items()}
    wops = {n: make_operator(wlat, wlon, wwet, b) for n, b in WIND_BOXES.items()}

    original_extractor = PROJECT / 'itf_data_organized/01_download_obtain_data/extract_ITF_data_from_nc.py'
    spec = importlib.util.spec_from_file_location('java_original_transport_geometry', original_extractor)
    original = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = original
    spec.loader.exec_module(original)
    passage = next(p for p in original.PASSAGES if p.key == 'java')
    pairs, ds, sx, sy = original.build_transect_geometry(slat, slon, passage)
    pairs = np.asarray(pairs)
    nx, ny = original.transect_unit_normal(passage)
    assert abs(nx - 1.) < 1e-12 and abs(ny) < 1e-12
    section_wet = wet[pairs[:, 0], pairs[:, 1]]
    points = np.c_[np.asarray(sy)[section_wet], np.asarray(sx)[section_wet]]
    widths = np.asarray(ds)[section_wet]
    assert (widths > 0).all() and len(widths) > 5
    # Independent clipped-cell quadrature agrees with the original extractor.
    edges = np.r_[slat[0]-(slat[1]-slat[0])/2, (slat[:-1]+slat[1:])/2,
                  slat[-1]+(slat[-1]-slat[-2])/2]
    overlap = np.maximum(0., np.minimum(edges[1:], -3.3)-np.maximum(edges[:-1], -6.9))
    independent_widths = overlap[pairs[section_wet, 0]] * 6371000. * np.pi / 180
    assert np.allclose(widths, independent_widths, atol=1e-8, rtol=0)
    section = {'requested_endpoints_lon_lat': [[112.4, -3.3], [112.4, -6.9]],
               'snapped_lon': float(points[0, 1]), 'positive_direction': 'east',
               'points_lat_lon': points.tolist(), 'widths_m': widths.tolist(),
               'wet_width_km': float(widths.sum()/1000), 'wet_cells': int(len(widths)),
               'nominal_width_km': float(np.sum(ds)/1000), 'normal_x': nx, 'normal_y': ny,
               'wet_mask_source': 'finite 1993-01-01 GLORYS SSH, surface ocean proxy',
               'quadrature': 'Original build_transect_geometry with endpoint-clipped cell widths'}

    al, ax = [np.load(AVISO / (n + '.npy')) for n in ['lat', 'lon']]
    av = np.load(AVISO / 'sla.npy', mmap_mode='r')
    ad = pd.DatetimeIndex(np.load(AVISO / 'dates.npy'))
    assert ad.is_unique and ad.is_monotonic_increasing and DATES.isin(ad).all()
    av_indices = ad.get_indexer(DATES)
    awet = np.isfinite(av[av_indices[0]].squeeze())
    aops = {n: make_operator(al, ax, awet, b) for n, b in SSH_BOXES.items()}

    with h5py.File(BATHY) as f:
        bl, bx = np.asarray(f['latitude']), np.asarray(f['longitude'])
        bz = np.asarray(f['z'])
        assert str(f['z'].attrs.get('units', 'm')) in ['m', 'meters']
    byi, bxi = np.argsort(bl), np.argsort(bx)
    bl, bx, bz = bl[byi], bx[bxi], bz[np.ix_(byi, bxi)]
    bathy_z = RegularGridInterpolator((bl, bx), bz)(points)
    depths = -bathy_z
    bathy_ocean = depths > 0
    bstats = {'source': str(BATHY), 'purpose': 'Topographic context only; not GLORYS wet mask or layer thickness',
              'sampling': 'Bilinear ETOPO elevation at same snapped GLORYS wet section points',
              'section_depth_m': depths.tolist(), 'ocean_points': int(bathy_ocean.sum()),
              'land_mismatch_points': int((~bathy_ocean).sum()),
              'ocean_depth_percentiles_m': dict(zip(['min','p10','p25','median','p75','p90','max'],
                  np.percentile(depths[bathy_ocean], [0,10,25,50,75,90,100]).tolist())),
              'wet_width_fraction_depth_lt_200m': float(widths[(depths>0)&(depths<200)].sum()/widths.sum())}
    write_json(ROOT / 'qa/bathymetry.json', bstats)
    bkeep_y, bkeep_x = (bl >= -9)&(bl <= 5), (bx >= 102)&(bx <= 120)
    np.savez_compressed(ROOT / 'data/grid_masks.npz', lat=slat, lon=slon, wet=wet,
        wind_lat=wlat, wind_lon=wlon, wind_wet=wwet, aviso_lat=al, aviso_lon=ax, aviso_wet=awet,
        section_lat=points[:, 0], section_lon=points[:, 1], section_widths_m=widths,
        section_bathy_depth_m=depths, bathy_lat=bl[bkeep_y], bathy_lon=bx[bkeep_x],
        bathy_z=bz[np.ix_(bkeep_y, bkeep_x)])
    write_json(ROOT / 'qa/geometry.json', {
        'section': section, 'boxes': {'wind': WIND_BOXES, 'ssh': SSH_BOXES},
        'glorys': {n: describe(slat, slon, o) for n, o in sops.items()},
        'wind': {n: describe(wlat, wlon, o) for n, o in wops.items()},
        'aviso': {n: describe(al, ax, o) for n, o in aops.items()}})

    # Read metadata from a coordinate-bearing original ERA5 day, not inferred units.
    raw_nc = WIND.parent / 'raw/taux/instantaneous_eastward_turbulent_surface_stress.19930101.nc'
    if zipfile.is_zipfile(raw_nc):
        with zipfile.ZipFile(raw_nc) as z:
            ds_nc = xr.open_dataset(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith('.nc')))))
    else:
        ds_nc = xr.open_dataset(raw_nc)
    with ds_nc:
        assert ds_nc.iews.attrs['units'] == 'N m**-2'
        actual = ds_nc.iews.sel(latitude=xr.DataArray(wlat, dims='latitude'),
                                  longitude=xr.DataArray(wlon, dims='longitude')).values
        stored = np.load(WIND / 'taux/19930101.npy')
        assert stored.shape == (8, len(wlat), len(wlon))
        assert np.allclose(actual, stored, atol=1e-7, rtol=0, equal_nan=True)

    print(f'Geometry verified: {len(widths)} wet points, {widths.sum()/1000:.3f} km; extracting daily forcing/AVISO', flush=True)
    yi, xi = np.argsort(wlat), np.argsort(wlon)
    sorted_lat, sorted_lon = wlat[yi], wlon[xi]
    probe_dates = set(pd.to_datetime(['1993-01-01','2000-02-29','2010-07-15','2019-12-31','2022-01-01','2024-12-15']))
    checks, source_samples = [], []

    def one_day(item):
        dt, ai = item
        wp = WIND / 'taux' / f'{dt:%Y%m%d}.npy'
        tx8 = np.load(wp, mmap_mode='r')
        assert tx8.shape == (8, len(wlat), len(wlon)), str(wp)
        tx = tx8.mean(axis=0, dtype=np.float64)
        sorted_tx = tx[np.ix_(yi, xi)]
        stress = RegularGridInterpolator((sorted_lat, sorted_lon), sorted_tx)(points)
        assert np.isfinite(stress).all()
        afield = av[ai].squeeze()
        row = {'date': dt, 'Fwind_Sv_day': float(stress @ widths / RHO * 86400 / 1e6),
               'section_taux_N_m2': float(stress @ widths / widths.sum()),
               'ssh_aviso_west': regional_mean(afield, aops['west']),
               'ssh_aviso_east': regional_mean(afield, aops['east'])}
        daychecks, samples = [], []
        if dt in probe_dates:
            sp = files[f'{dt:%Y%m%d}']
            sf = np.load(sp).squeeze()
            ty_path = WIND / 'tauy' / f'{dt:%Y%m%d}.npy'
            ty = np.load(ty_path).mean(axis=0, dtype=np.float64)
            for comp, field in [('taux', tx), ('tauy', ty)]:
                for n, op in wops.items():
                    name = f'{comp}_java_{n}'
                    value = regional_mean(field, op)
                    error = value - raw.loc[dt, name]
                    assert abs(error) < 1e-12, (dt, name, error)
                    daychecks.append({'date':str(dt.date()),'variable':name,'recomputed':value,
                                      'cached':float(raw.loc[dt,name]),'difference':float(error)})
            for n, op in sops.items():
                name = f'ssh_glorys_{n}'
                value = regional_mean(sf, op)
                error = value - raw.loc[dt, name]
                assert abs(error) < 1e-12, (dt, name, error)
                daychecks.append({'date':str(dt.date()),'variable':name,'recomputed':value,
                                  'cached':float(raw.loc[dt,name]),'difference':float(error)})
            # Independent two-stage 1-D linear interpolation avoids using the same RGI routine twice.
            at_lon = np.array([np.interp(points[0, 1], sorted_lon, v) for v in sorted_tx])
            independent_stress = np.interp(points[:, 0], sorted_lat, at_lon)
            assert np.allclose(stress, independent_stress, atol=1e-14, rtol=0)
            daychecks.append({'date':str(dt.date()),'variable':'section_interpolation_max_error',
                              'difference':float(np.max(np.abs(stress-independent_stress)))})
            samples = [provenance(p) for p in [wp, ty_path, sp]]
        return row, daychecks, samples

    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, (row, chk, samples) in enumerate(pool.map(one_day, zip(DATES, av_indices)), 1):
            rows.append(row)
            checks.extend(chk)
            source_samples.extend(samples)
            if i == 1 or i % 1000 == 0 or i == len(DATES):
                print(f'Extracted {i}/{len(DATES)} days; elapsed {time.monotonic()-began:.1f}s', flush=True)
    extra = pd.DataFrame(rows).set_index('date')
    assert extra.index.equals(DATES)
    raw = raw.join(extra, validate='one_to_one')
    raw['head_glorys'] = raw.ssh_glorys_west - raw.ssh_glorys_east
    raw['head_aviso'] = raw.ssh_aviso_west - raw.ssh_aviso_east
    raw['southward_upstream'] = -raw.tauy_java_upstream
    order = ['Q_Sv','taux_java_local','tauy_java_upstream','taux_java_upstream','tauy_java_local',
             'southward_upstream','ssh_glorys_west','ssh_glorys_east','head_glorys',
             'ssh_aviso_west','ssh_aviso_east','head_aviso','Fwind_Sv_day','section_taux_N_m2'] + PCS + ssh_pc_names
    raw = raw[order]
    assert raw.index.equals(DATES) and np.isfinite(raw.to_numpy()).all()
    anom, clim = anomalies(raw)
    assert np.isfinite(anom.to_numpy()).all()
    for frame, name in [(raw,'daily_raw.csv'), (anom,'daily_anomalies.csv')]:
        frame.to_csv(ROOT / 'data' / name, index_label='date')
    clim.to_csv(ROOT / 'data/train_climatology.csv', index_label='month_day')
    pd.DataFrame(checks).to_csv(ROOT / 'qa/cache_spot_checks.csv', index=False)
    unit_map = {n: ('Sv' if n == 'Q_Sv' else 'Sv/day' if n == 'Fwind_Sv_day' else
                    'model PC units' if n in PCS + ssh_pc_names else 'm' if n.startswith(('ssh_', 'head_')) else 'N/m2') for n in order}
    p = [cache_path, OLD/'data/transports.csv', PC_PATH, ssh_pc_path, original_extractor,
         PROJECT/'dataset/EOF/windstress_era5/features/SSW_ERA5_EOF_fit_metadata.json'] + paths
    p += [base/(n+'.npy') for base in [SSH,WIND,AVISO] for n in ['lat','lon']]
    p += [AVISO/'dates.npy', BATHY]
    write_json(ROOT / 'qa/extraction.json', {
        'status':'pass','date_start':str(DATES[0].date()),'date_end':str(DATES[-1].date()),
        'n':len(raw),'missing_by_column':raw.isna().sum().to_dict(),'units':unit_map,
        'transport_original_vs_cache_max_error_Sv':transport_max_error,
        'transport_sign':'east positive, original CSV unchanged',
        'head_sign':'west minus east; AVISO uses SLA, not absolute dynamic topography',
        'wind_daily_mean':'8 instantaneous samples averaged in float64',
        'wind_unit_check':'Original ERA5 iews metadata N m**-2; cropped values match raw 19930101 at 1e-7',
        'regional_mean':'finite ocean cosine-latitude area weights, fixed initial ocean mask; at least 95 percent weighted coverage',
        'section_Fwind':'positive integral(taux dy)/1025*86400/1e6; not Ekman volume transport',
        'pc_values':'daily_raw retains original model inputs; daily_anomalies re-anomalizes PCs for sensitivity',
        'ssh_pc_column_mapping':{'source':'cluster_3_pc1','model_and_output':'ssh_cluster_3_pc1'},
        'anomaly_method':'1993-2019 month-day climatology, 365 calendar days, 31-day circular smoothing, Feb29 interpolated after smoothing',
        'cache_probe_dates':sorted(str(d.date()) for d in probe_dates),
        'cache_probe_count':len(checks),'source_files_hashed':[provenance(x) for x in p],
        'source_sample_hashes':source_samples,'aviso_sla_file_inventory_only':provenance(AVISO/'sla.npy',False),
        'output_sha256':{n:sha(ROOT/'data'/n) for n in ['daily_raw.csv','daily_anomalies.csv','train_climatology.csv']},
        'elapsed_seconds':time.monotonic()-began})
    print(f'DONE: {len(raw)} daily rows x {len(raw.columns)} variables; all checks passed', flush=True)


if __name__ == '__main__':
    main()
