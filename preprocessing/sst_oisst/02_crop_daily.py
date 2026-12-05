"""第2步：由全球原始日场重新裁剪，保持原0.25度格点与摄氏度单位。"""
import numpy as np
from config import *

def main():
    CROP.mkdir(parents=True, exist_ok=True)
    records = json.loads((RAW/'manifest.json').read_text(encoding='utf-8'))['files']
    lat, lon = np.load(RAW/'lat.npy'), np.load(RAW/'lon.npy')
    iy = np.flatnonzero((lat >= -15) & (lat <= 10))
    ix = np.flatnonzero((lon >= 100) & (lon <= 140))
    np.save(CROP/'lat.npy', lat[iy])
    np.save(CROP/'lon.npy', lon[ix])
    minimum, maximum = np.inf, -np.inf
    for i, row in enumerate(records, 1):
        source = np.load(RAW/row['file'], mmap_mode='r')
        field = np.array(source[np.ix_(iy,ix)], dtype=np.float32)
        del source
        assert field.shape == (100,160) and not np.isinf(field).any()
        ok = np.isfinite(field)
        assert ok.any() and field[ok].min() >= -3 and field[ok].max() <= 45, row['file']
        minimum, maximum = min(minimum, float(field[ok].min())), max(maximum, float(field[ok].max()))
        np.save(CROP/row['file'], field)
        if i % 1000 == 0 or i == len(records):
            print(f'Crop {i}/{len(records)}', flush=True)
    save_json(CROP/'manifest.json', {'source': str(RAW), 'n_days': len(records), 'dates': [START, END],
        'shape': [100,160], 'bounds': [100,140,-15,10], 'native_spacing': .25, 'units': 'degC',
        'range': [minimum,maximum], 'method': 'native-grid coordinate selection; equivalent to original longitude wrap then crop'})

if __name__ == '__main__':
    main()
