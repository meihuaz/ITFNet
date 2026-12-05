"""Fixed Makassar diagnostics, all original data read-only."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

ROOT = Path(__file__).resolve().parent
PROJECT=next(p for p in Path(__file__).resolve().parents if (p/'dataset').is_dir())
SSH = Path('E:/Data/ITF/SSH/SSH_glory_cropped_100E-140E_15S-10N')
AVISO = Path('D:/Data/SSH_AVISO/itf_aviso_0125deg/cropped')
WIND = Path('E:/Data/ITF/SSW/cropped_100E-140E_15S-10N')
BATHY = Path('E:/project/ITF_data_process/itf_region_pipeline/data/etopo1_itf_domain.nc')
DATES = pd.date_range('1993-01-01', '2024-12-15')
PERIODS = {'train':('1993-01-01','2019-12-31'), 'validation':('2020-01-01','2021-12-31'), 'test':('2022-01-01','2024-12-15')}
# Geographic choices made before evaluating any transport correlations.
BOXES = {'north':[119,121,1.5,3], 'south':[117.5,119.5,-3,-1],
         'west':[119,119.5,.25,1.25], 'east':[119.8,120.3,.25,1.25]}
WIND_BOXES = {'local':[117.5,120.5,-3,2], 'W1':[100,113,-2,10],
              'W2':[113,127,-2,10], 'W3':[127,140,-2,10],
              'W4':[100,113,-15,-2], 'W5':[113,127,-15,-2], 'W6':[127,140,-15,-2]}
REGIONS = [2,4,8]  # first three SSH regions in existing Makassar Fig4 ranking
PCS = ['tauy_W1_pc1','taux_W5_pc1','taux_W6_pc1','taux_W1_pc1','taux_W4_pc1']

def setup():
    for p in ['data','tables','figures','qa','output/pdf','tmp/pdfs']:
        (ROOT/p).mkdir(parents=True,exist_ok=True)

def write_json(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def anomalies(raw):
    cal=pd.date_range('2001-01-01','2001-12-31').strftime('%m-%d')
    c=raw.loc[:'2019-12-31'].groupby(raw.loc[:'2019-12-31'].index.strftime('%m-%d')).mean().reindex(cal)
    assert c.notna().all().all()
    c[:]=uniform_filter1d(c.to_numpy(),31,axis=0,mode='wrap')
    c.loc['02-29']=(c.loc['02-28']+c.loc['03-01'])/2
    season=pd.DataFrame(c.loc[raw.index.strftime('%m-%d')].to_numpy(),index=raw.index,columns=raw.columns)
    return raw-season,c
