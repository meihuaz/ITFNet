"""Extract the actual manuscript Fig.4 R1/R2/R7/R8 masks."""
from pathlib import Path
import sys,json,re,time,importlib.util,hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent;PROJECT=next(p for p in Path(__file__).resolve().parents if (p/'dataset').is_dir());OLD=PROJECT/'ombai_dynamics'
for sub in ['data','tables','figures','qa']:(ROOT/sub).mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('baseconfig',OLD/'config.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
def dump(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
    g=np.load(OLD/'data/grid_masks.npz');labelpath=PROJECT/'dataset/EOF/ssh_glorys/features/region_label_map.npy';labels=np.load(labelpath)
    lat,lon=g['lat'],g['lon'];al,ax=g['aviso_lat'],g['aviso_lon']
    yi=np.abs(lat[:,None]-al[None,:]).argmin(axis=0);xi=np.abs(lon[:,None]-ax[None,:]).argmin(axis=0)
    # Keep original GLORYS region membership; regrid membership, not SSH values, to AVISO.
    alm=labels[np.ix_(yi,xi)];ops={};geo={}
    for p,la,lo,lm,wet in [('glorys',lat,lon,labels,g['wet']),('aviso',al,ax,alm,g['aviso_wet'])]:
        ops[p]={};geo[p]={}
        for region in [1,2,7,8]:
            yy,xx=np.where((lm==region)&wet);w=np.cos(np.deg2rad(la[yy])).astype(float);ops[p][region]=(yy,xx,w)
            geo[p][str(region)]={'cells':len(yy),'label_cells_before_ocean_mask':int((lm==region).sum()),'lon_range':[float(lo[xx].min()),float(lo[xx].max())],'lat_range':[float(la[yy].min()),float(la[yy].max())]}
    files={re.search(r'mean_(\d{8})',p.name)[1]:p for p in base.SSH.glob('mercator*.npy')}
    av=np.load(base.AVISO/'sla.npy',mmap_mode='r');ad=pd.DatetimeIndex(np.load(base.AVISO/'dates.npy'));dates=base.DATES
    assert ad.is_unique and dates.isin(ad).all()
    def extract(d):
        field=np.load(files[f'{d:%Y%m%d}'],mmap_mode='r').squeeze();af=av[ad.get_loc(d)].squeeze();r={'date':d};cov=[]
        for p,oo in ops.items():
            for n,(y,x,w) in oo.items():
                v=(field if p=='glorys' else af)[y,x];ok=np.isfinite(v);c=w[ok].sum()/w.sum();assert c>=.95
                r[f'{p}_R{n}']=float(np.average(v[ok],weights=w[ok]));cov.append(c)
        r['min_coverage']=min(cov);return r
    rows=[];start=time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,r in enumerate(pool.map(extract,dates),1):
            rows.append(r)
            if i%2000==0:print(f'{i}/{len(dates)} dates, {time.monotonic()-start:.1f}s',flush=True)
    raw=pd.DataFrame(rows).set_index('date');coverage=raw.pop('min_coverage');raw['Q_Sv']=pd.read_csv(OLD/'data/daily_raw.csv',index_col=0,parse_dates=True).Q_Sv
    for p in ['glorys','aviso']:raw[p+'_R7_minus_R8']=raw[p+'_R7']-raw[p+'_R8']
    edgepath=PROJECT/'outputs/topk_sweep/ombai/top50/stable_gradient_causal_edges_val_ombai.csv'
    edges=pd.read_csv(edgepath);edges=edges[edges.stable_selected.astype(str).str.lower().eq('true')&edges.source.str.match(r'ssh_cluster_[1278]_')]
    edges.to_csv(ROOT/'tables/retained_R1_R2_R7_R8_edges.csv',index=False)
    edges[edges.source.str.match(r'ssh_cluster_[78]_')].to_csv(ROOT/'tables/retained_R7_R8_edges.csv',index=False)
    pcs=pd.read_csv(PROJECT/'dataset/EOF/ssh_glorys/features/SSH_GLORYS_EOF_features_100E-140E_15S-10N.csv',index_col=0,parse_dates=True)
    assert len(edges)>0
    for pc in edges.source.unique():raw[pc]=pcs.loc[dates,pc.removeprefix('ssh_')]
    assert raw.index.equals(dates) and np.isfinite(raw.to_numpy()).all()
    a,c=base.anomalies(raw);raw.to_csv(ROOT/'data/daily_raw.csv',index_label='date');a.to_csv(ROOT/'data/daily_anomalies.csv',index_label='date');c.to_csv(ROOT/'data/train_climatology.csv')
    # How the recent hand-picked basin boxes relate to Fig.4 regions (area weights).
    sys.path.insert(0,str(PROJECT/'ombai_banda_indian_ssh'))
    bspec=importlib.util.spec_from_file_location('basinconfig',PROJECT/'ombai_banda_indian_ssh/config.py');bc=importlib.util.module_from_spec(bspec);bspec.loader.exec_module(bc)
    membership=[]
    for name,box in bc.BOXES.items():
        x0,x1,y0,y1=box;m=g['wet']&(lat[:,None]>=y0)&(lat[:,None]<=y1)&(lon[None,:]>=x0)&(lon[None,:]<=x1)
        w=np.broadcast_to(np.cos(np.deg2rad(lat[:,None])),labels.shape)
        for reg in np.unique(labels[m]):membership.append({'box':name,'region':int(reg),'area_percent':100*w[m&(labels==reg)].sum()/w[m].sum()})
    pd.DataFrame(membership).to_csv(ROOT/'tables/basin_box_membership.csv',index=False)
    source=PROJECT/'makassar_k90_20260918/results/region_ablation_summary.csv';attr=pd.read_csv(source).query("target=='ombai'");attr.to_csv(ROOT/'tables/fig4_region_shares.csv',index=False)
    dump(ROOT/'qa/extraction.json',{'status':'passed','days':len(raw),'min_coverage':float(coverage.min()),'geometry':geo,'PCs':edges.source.unique().tolist(),'fig4_source':str(source),'region_mask_source':str(labelpath),'mask_sha256':hashlib.sha256(labelpath.read_bytes()).hexdigest(),'time_seconds':time.monotonic()-start})
    print('Extracted',raw.shape,'PCs',edges.source.unique().tolist())
    print(pd.DataFrame(membership).to_string(index=False))
if __name__=='__main__':main()
