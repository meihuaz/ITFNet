"""Fixed Ombai diagnostics; standalone outputs, original sources read-only."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

ROOT=Path(__file__).resolve().parent
PROJECT=next(p for p in Path(__file__).resolve().parents if (p/'dataset').is_dir())
SSH=Path('E:/Data/ITF/SSH/SSH_glory_cropped_100E-140E_15S-10N')
AVISO=Path('D:/Data/SSH_AVISO/itf_aviso_0125deg/cropped')
WIND=Path('E:/Data/ITF/SSW/cropped_100E-140E_15S-10N')
BATHY=Path('E:/project/ITF_data_process/itf_region_pipeline/data/etopo1_itf_domain.nc')
CACHE=PROJECT/'java_ombai_process_study_20260908/data/physical_indices_raw.csv'
BOXES={'west':[123.75,124.50,-9.00,-8.50], 'east':[125.25,126.00,-8.50,-8.05],
       'north':[124.65,125.15,-8.60,-8.40], 'south':[124.65,125.15,-8.95,-8.75]}
WIND_BOX=[122,127,-11,-7]
DATES=pd.date_range('1993-01-01','2024-12-15')
PERIODS={'train':('1993-01-01','2019-12-31'),'validation':('2020-01-01','2021-12-31'),'test':('2022-01-01','2024-12-15')}
PCS=['ssh_cluster_2_pc2','ssh_cluster_7_pc2','ssh_cluster_1_pc1']
SEED=20261014

def setup():
    for name in ['data','tables','figures','qa','output/pdf','tmp/pdfs']:
        (ROOT/name).mkdir(parents=True,exist_ok=True)

def write_json(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def anomalies(raw):
    cal=pd.date_range('2001-01-01','2001-12-31').strftime('%m-%d')
    train=raw.loc[:'2019-12-31']
    c=train.groupby(train.index.strftime('%m-%d')).mean().reindex(cal)
    assert c.notna().all().all()
    c[:]=uniform_filter1d(c.to_numpy(),31,axis=0,mode='wrap')
    c.loc['02-29']=(c.loc['02-28']+c.loc['03-01'])/2
    season=pd.DataFrame(c.loc[raw.index.strftime('%m-%d')].to_numpy(),index=raw.index,columns=raw.columns)
    return raw-season,c
