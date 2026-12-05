"""第3步：固定 GLORYS 当前模型分区，只做类别最近邻映射，不重新分区。"""
import numpy as np
from config import *

def nearest(source,target):
    # argmin 在等距时选择较低坐标，与原比较脚本一致。
    return np.abs(source[:,None]-target[None,:]).argmin(axis=0)

def main():
    FEATURES.mkdir(parents=True,exist_ok=True)
    source=np.load(GLORYS_MAP)
    slat,slon=np.load(GLORYS_GRID/'lat.npy'),np.load(GLORYS_GRID/'lon.npy')
    lat,lon=np.load(CROP/'lat.npy'),np.load(CROP/'lon.npy')
    assert source.shape==(len(slat),len(slon))
    assert slat.min()<=lat.min()<=lat.max()<=slat.max()
    assert slon.min()<=lon.min()<=lon.max()<=slon.max()
    mapped=source[np.ix_(nearest(slat,lat),nearest(slon,lon))]
    assert set(np.unique(mapped))==set(range(10))
    np.save(FEATURES/'fixed_glorys_regions_on_cmems_grid.npy',mapped)
    save_json(FEATURES/'region_mapping.json',{'source':str(GLORYS_MAP),'source_sha256':sha(GLORYS_MAP),
        'method':'fixed GLORYS model labels; coordinate nearest-neighbor; no region growth',
        'source_shape':list(source.shape),'target_shape':list(mapped.shape),
        'note':'CMEMS SSS training-period valid-ocean mask may exclude cells; retained labels never reassigned.'})
    print('Fixed GLORYS regions mapped to native CMEMS SSS grid.',flush=True)

if __name__ == '__main__':
    main()
