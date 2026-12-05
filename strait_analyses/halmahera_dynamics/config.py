"""Fixed Halmahera report design; source fields are read-only."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent.parent
SSH=Path('E:/Data/ITF/SSH_glory/SSH_glory_cropped_100E-140E_15S-10N')
WIND=Path('E:/Data/ITF/SSW_ERA5/cropped_100E-140E_15S-10N')
AVISO=Path('D:/Data/SSH_AVISO/itf_aviso_0125deg/cropped')
BATHY=Path('E:/project/ITF_data_process/itf_region_pipeline/data/etopo1_itf_domain.nc')
DATES=pd.date_range('1993-01-01','2024-12-15')
TEST=pd.date_range('2022-01-01','2024-12-15')
# Chosen from section geometry BEFORE looking at correlation results.
BOXES={'south':[128.3,130.4,-2.15,-1.4], 'north':[128.3,130.4,-.4,.35],
       'west':[128.3,129,-1.4,-.4], 'east':[129.7,130.4,-1.4,-.4]}
LOCAL=[128.3,130.4,-2.15,.35]
SSH_PCS=['ssh_cluster_1_pc2','ssh_cluster_1_pc3','ssh_cluster_1_pc5','ssh_cluster_1_pc4','ssh_cluster_8_pc2','ssh_cluster_1_pc1']
WIND_PCS=['taux_W3_pc1','taux_W6_pc1','tauy_W3_pc2']
EDGE=PROJECT/'outputs/topk_sweep/halmahera/top40/stable_gradient_causal_edges_val_halmahera.csv'
LABEL=PROJECT/'dataset/EOF/ssh_glorys/features/region_label_map.npy'

def setup():
    for sub in ['data','tables','figures','qa','output/pdf','tmp/pdfs']:
        (ROOT/sub).mkdir(parents=True,exist_ok=True)

def save_json(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    x=pd.read_csv(p,index_col=0,parse_dates=True)
    assert x.index.is_unique and x.index.is_monotonic_increasing
    return x

def anomaly(x):
    # Match original Java report: 365 calendar dates; Feb29 interpolated.
    keys=pd.date_range('2001-01-01','2001-12-31').strftime('%m-%d')
    train=x.loc['1993-01-01':'2019-12-31']
    c=train.groupby(train.index.strftime('%m-%d')).mean().reindex(keys)
    assert c.notna().all().all()
    c[:]=uniform_filter1d(c.to_numpy(),31,axis=0,mode='wrap')
    c.loc['02-29']=(c.loc['02-28']+c.loc['03-01'])/2
    return x-c.loc[x.index.strftime('%m-%d')].to_numpy()

def operator(lat,lon,wet,box):
    a,b,c,d=box
    y,x=np.where(wet & (lat[:,None]>=c)&(lat[:,None]<=d)&(lon[None,:]>=a)&(lon[None,:]<=b))
    assert len(y)>5
    return y,x,np.cos(np.deg2rad(lat[y])).astype(float)

def mean(field,op):
    y,x,w=op;v=field[y,x];ok=np.isfinite(v)
    assert w[ok].sum()/w.sum()>=.95
    return np.average(v[ok],weights=w[ok])
