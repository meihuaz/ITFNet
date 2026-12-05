from pathlib import Path
import numpy as np,pandas as pd,json,hashlib
from scipy.ndimage import uniform_filter1d
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent.parent
SSH=Path('E:/Data/ITF/SSH_glory/SSH_glory')
AVISO=Path('D:/Data/SSH_AVISO/global_sla')
WIND=Path('E:/Data/ITF/SSW_ERA5/raw/taux')
BATHY=Path('E:/project/ITF_data_process/itf_region_pipeline/data/etopo1_itf_domain.nc')
DATES=pd.date_range('1993-01-01','2024-12-15');TEST=pd.date_range('2022-01-01','2024-12-15')
BOXES={'west':[139.5,141.5,-12,-10.5],'east':[143.5,145,-12,-10],'local':[142,143,-10.9,-9.2]}
SSH_PCS=['ssh_cluster_8_pc2','ssh_cluster_8_pc1']
WIND_PCS=['taux_W6_pc1','tauy_W6_pc2','tauy_W6_pc1','taux_W5_pc1']
EDGE=PROJECT/'outputs/topk_sweep/torres/top50/stable_gradient_causal_edges_val_torres.csv'
LABEL=PROJECT/'dataset/EOF/ssh_glorys/features/region_label_map.npy'
def setup():
    for n in ['data','tables','figures','qa','output/pdf','tmp/pdfs']:(ROOT/n).mkdir(parents=True,exist_ok=True)
def read(p):
    f=pd.read_csv(p,index_col=0,parse_dates=True);assert f.index.is_unique and f.index.is_monotonic_increasing;return f
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save_json(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def anomaly(x):
    keys=pd.date_range('2001-01-01','2001-12-31').strftime('%m-%d');train=x.loc['1993':'2019']
    c=train.groupby(train.index.strftime('%m-%d')).mean().reindex(keys);assert c.notna().all().all()
    c[:]=uniform_filter1d(c.to_numpy(),31,axis=0,mode='wrap');c.loc['02-29']=(c.loc['02-28']+c.loc['03-01'])/2
    return x-c.loc[x.index.strftime('%m-%d')].to_numpy()
def operator(lat,lon,wet,box):
    a,b,c,d=box;y,x=np.where(wet&(lat[:,None]>=c)&(lat[:,None]<=d)&(lon[None,:]>=a)&(lon[None,:]<=b));assert len(y)>3
    return y,x,np.cos(np.deg2rad(lat[y]))
def mean(field,op):
    y,x,w=op;v=field[y,x];ok=np.isfinite(v);assert w[ok].sum()/w.sum()>.95;return np.average(v[ok],weights=w[ok])
