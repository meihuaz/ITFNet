"""Fixed Java Sea diagnostics using existing data; no fitted forecast model."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

ROOT = Path(__file__).resolve().parent
PROJECT=next(p for p in Path(__file__).resolve().parents if (p/'dataset').is_dir())
OLD = PROJECT / 'java_ombai_process_study_20260908'
WIND = Path('E:/Data/ITF/SSW/cropped_100E-140E_15S-10N')
SSH = Path('E:/Data/ITF/SSH/SSH_glory_cropped_100E-140E_15S-10N')
AVISO = Path('D:/Data/SSH_AVISO/itf_aviso_0125deg/cropped')
BATHY = Path('E:/project/ITF_data_process/itf_region_pipeline/data/etopo1_itf_domain.nc')
PC_PATH = PROJECT / 'dataset/EOF/windstress_era5/features/SSW_ERA5_EOF_features_100E-140E_15S-10N.csv'
PCS = ['tauy_W1_pc1', 'taux_W4_pc1', 'taux_W1_pc1']
PERIODS = {'train': ('1993-01-01', '2019-12-31'), 'validation': ('2020-01-01', '2021-12-31'), 'test': ('2022-01-01', '2024-12-15')}
DATES = pd.date_range('1993-01-01', '2024-12-15')
WIND_BOXES = {'local': [108,114,-7,-4], 'upstream': [105,112,-3,3]}
SSH_BOXES = {'west': [108,111,-7,-4], 'east': [114,117,-7,-4]}
RHO = 1025.

def setup():
    for d in ['data','tables','figures','qa']:
        (ROOT/d).mkdir(exist_ok=True, parents=True)

def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')

def anomalies(df):
    # Same seasonal method as the existing Java study: a 365-day month-day
    # climatology, circular 31-day smoothing, Feb29 interpolated afterwards.
    cal = pd.date_range('2001-01-01','2001-12-31').strftime('%m-%d')
    train = df.loc['1993-01-01':'2019-12-31']
    c = train.groupby(train.index.strftime('%m-%d')).mean().reindex(cal)
    assert c.notna().all().all()
    c[:] = uniform_filter1d(c.to_numpy(), size=31, axis=0, mode='wrap')
    c.loc['02-29'] = (c.loc['02-28']+c.loc['03-01'])/2
    seasonal = pd.DataFrame(c.loc[df.index.strftime('%m-%d')].to_numpy(), index=df.index, columns=df.columns)
    return df-seasonal, c
