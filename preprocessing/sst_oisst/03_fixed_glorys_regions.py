"""第3步：复用 SST_GLORYS 的类别最近邻函数，固定最终版分区，不重新聚类。"""
import numpy as np
from config import *
import build_sst_glory_regional_eof as base

def main():
    FEATURES.mkdir(parents=True, exist_ok=True)
    source = np.load(GLORYS_MAP)
    slat, slon = np.load(GLORYS_GRID/'lat.npy'), np.load(GLORYS_GRID/'lon.npy')
    assert source.shape == (len(slat),len(slon))
    assert np.allclose(slat, np.linspace(-15,10,len(slat)), atol=1e-5)
    assert np.allclose(slon, np.linspace(100,140,len(slon)), atol=1e-5)
    lat, lon = np.load(CROP/'lat.npy'), np.load(CROP/'lon.npy')
    mapped = base._remap_region_map_to_target_grid(source,lat,lon,-15,10,100,140)
    assert set(np.unique(mapped)) == set(range(10))
    np.save(FEATURES/'fixed_glorys_regions_on_oisst_grid.npy', mapped)
    save_json(FEATURES/'region_mapping.json', {'source': str(GLORYS_MAP), 'source_sha256': sha(GLORYS_MAP),
        'method': 'original SST_GLORYS float32-coordinate nearest interpolation; no region growth',
        'source_shape': list(source.shape), 'target_shape': list(mapped.shape),
        'note': 'OISST training-valid mask may exclude cells; retained region labels are never reassigned'})
    print('Fixed GLORYS final regions mapped to OISST native grid.', flush=True)

if __name__ == '__main__':
    main()
