"""Matched regional SSH-mode controls; all retained modes and all fixed pressure/Q targets."""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import sys,json,time,hashlib,importlib.util
import numpy as np,pandas as pd
from scipy.stats import pearsonr,false_discovery_control
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent;PROJECT=BASE.parents[1]
def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
m=module('layer_stats',BASE/'layer_ssh_analysis_20261103/01_compute.py');m.YEARS[:]=[2022,2023,2024]
follow=module('follow_stats',BASE/'R1_R2_followup_20261104/01_compute.py')
follow.m.YEARS[:]=[2022,2023,2024]
LAYERS=['0_100','100_300','300_500','500_1000','1000_1500','1500_2000','2000_bottom','0_500','full']
REGIONS=[1,2,7,9];FIXED=[0,1,2,3,7,14,21,30]
for name in ['data','tables','qa','figures']:(ROOT/name).mkdir(parents=True,exist_ok=True)

def main():
    start=time.time();features=pd.read_csv(BASE/'tables/model_features.csv');chosen=features[(features.family=='SSH')&features.source.str.match(r'ssh_cluster_(1|2|7|9)_pc')].copy();assert len(chosen)==10
    chosen['region']=chosen.source.str.extract(r'cluster_(\d+)')[0].astype(int)
    chosen.to_csv(ROOT/'tables/modes_used.csv',index=False)
    ep=PROJECT/'outputs/topk_sweep/maluku/top60/stable_gradient_causal_edges_val_maluku.csv';edges=pd.read_csv(ep);edges=edges[edges.stable_selected.astype(str).str.lower().eq('true')]
    importance=[]
    for region in REGIONS:
        part=chosen[chosen.region==region].sort_values('share_percent',ascending=False);p=edges[edges.source.isin(part.source)]
        importance.append({'region':region,'share_percent':part.share_percent.sum(),'n_modes':len(part),'n_connections':len(p),'top_mode':part.iloc[0].source,'top_mode_share':part.iloc[0].share_percent})
    pd.DataFrame(importance).to_csv(ROOT/'tables/importance_comparison.csv',index=False)
    fp=PROJECT/'dataset/EOF/ssh_glorys/features/SSH_GLORYS_EOF_features_100E-140E_15S-10N.csv';raw=m.read(fp);raw.columns=['ssh_'+c for c in raw.columns];raw=raw.loc['1993-01-01':'2024-12-15',chosen.source.tolist()];pc=m.anomaly(raw)
    old=m.read(BASE/'data/daily_raw.csv')
    for key in ['ssh_cluster_1_pc1','ssh_cluster_2_pc1','ssh_cluster_7_pc1','ssh_cluster_7_pc2']:assert np.allclose(raw[key],old[key],atol=1e-9)
    ew=m.read(BASE/'pressure_gradient_20261104/data/anomalies.csv');ns=m.read(BASE/'along_channel_pressure_20261105/data/anomalies.csv');responses={}
    for layer in LAYERS:
        responses['EW_'+layer]=ew['G_total_'+layer];responses['NS_'+layer]=ns[f'F_s1_{layer}_total'];responses['Q_'+layer]=ew['Q_original_'+layer];responses['dQ_'+layer]=ew['Q_original_'+layer].diff()
    y=pd.DataFrame(responses);assert len(pc)==11672 and pc.index.equals(y.index)
    # dQ is undefined only on the first baseline day; no analyzed year is affected.
    assert y.loc['2020':].notna().all().all()
    pc.join(y).to_csv(ROOT/'data/anomalies.csv',index_label='date')
    primary=[f'ssh_cluster_{r}_pc1' for r in REGIONS];pc.loc['2022':,primary].corr().to_csv(ROOT/'tables/pc1_pairwise_correlations.csv')
    centered=pd.concat([pc.loc[str(yr),primary]-pc.loc[str(yr),primary].mean() for yr in [2022,2023,2024]])
    centered.corr().to_csv(ROOT/'tables/pc1_pairwise_year_centered.csv')
    # Actual transect membership in the stored map, not inferred from label positions on a figure.
    grid=np.load(BASE/'data/grid.npz');cg=np.load(BASE/'full_depth_20261103/data/server/coordinates.npz');lat=grid['lat'];lon=grid['lon'];labels=grid['labels'];iy=int(abs(lat-cg['lat'][0]).argmin());ix=np.abs(lon[:,None]-cg['lon'][None,:]).argmin(axis=0)
    maps=pd.DataFrame({'section_lon':cg['lon'],'map_lon':lon[ix],'map_lat':lat[iy],'region_label':labels[iy,ix]});maps.to_csv(ROOT/'tables/section_region_membership.csv',index=False)
    rows=[];curves=[];fixed=[]
    for di,driver in enumerate(chosen.source):
        x=pc[driver];null=follow.multi_null(x,y)
        check=m.shift_null(x,y['EW_full']);ti=list(y).index('EW_full');assert np.allclose(check,null[:,:,ti],atol=1e-11)
        for j,target in enumerate(y):
            yy=y[target];rr=m.curve(x,yy);pn=null[:,:,j];ip=int(np.argmax(abs(rr)));lag=int(m.LAGS[ip]);family,layer=target.split('_',1)
            row={'driver':driver,'region':int(driver.split('_')[2]),'primary_pc1':driver in primary,'target':target,'family':family,'layer':layer,'r0':rr[30],'p0':(1+np.sum(abs(pn[:,30])>=abs(rr[30])))/(m.REPS+1),'peak_lag':lag,'peak_r':rr[ip],'p_peak':(1+np.sum(abs(pn).max(axis=1)>=abs(rr[ip])))/(m.REPS+1),'peak_at_boundary':abs(lag)==30,'r0_year_centered':m.r(*m.joined(x,yy,0,center=True)),'rpeak_year_centered':m.r(*m.joined(x,yy,lag,center=True))}
            for yr in range(2020,2025):
                row[f'r0_{yr}']=m.r(*m.joined(x,yy,0,[yr]));row[f'rpeak_{yr}']=m.r(*m.joined(x,yy,lag,[yr]))
            row['same_sign_5y_0']=all(np.sign(row[f'r0_{yr}'])==np.sign(row['r0']) for yr in range(2020,2025))
            row['same_sign_5y_peak']=all(np.sign(row[f'rpeak_{yr}'])==np.sign(row['peak_r']) for yr in range(2020,2025))
            for k in FIXED:fixed.append({'driver':driver,'target':target,'lag':k,'r':rr[k+30],'p':(1+np.sum(abs(pn[:,k+30])>=abs(rr[k+30])))/(m.REPS+1)})
            for k,r in zip(m.LAGS,rr):curves.append({'driver':driver,'target':target,'lag':int(k),'r':r})
            pairs=pd.concat([pd.concat([x.loc[str(yr)].rename('x'),yy.loc[str(yr)].shift(-lag).rename('y')],axis=1).dropna() for yr in m.YEARS]);assert abs(pearsonr(pairs.x,pairs.y).statistic-row['peak_r'])<1e-12
            rows.append(row)
        pd.DataFrame(rows).to_csv(ROOT/'tables/partial_uncorrected.csv',index=False)
        print(di+1,len(chosen),driver,'seconds',round(time.time()-start,1),flush=True)
    result=pd.DataFrame(rows);assert len(result)==360
    result['q0']=m.bh(result.p0);result['q_peak']=m.bh(result.p_peak)
    assert np.allclose(result.q0,false_discovery_control(result.p0.to_numpy()))
    for i,row in result[(result.q_peak<.05)&result.same_sign_5y_peak].iterrows():
        lo,hi=m.boot(pc[row.driver],y[row.target],int(row.peak_lag),90);result.loc[i,'peak_ci95_block90_low']=lo;result.loc[i,'peak_ci95_block90_high']=hi
    result.to_csv(ROOT/'tables/links.csv',index=False);f=pd.DataFrame(fixed);f['q_all_fixed']=m.bh(f.p);f.to_csv(ROOT/'tables/fixed_lags.csv',index=False);pd.DataFrame(curves).to_csv(ROOT/'tables/lag_curves.csv',index=False)
    result[result.primary_pc1].to_csv(ROOT/'tables/primary_pc1_links.csv',index=False)
    result[(result.q_peak<.05)&result.same_sign_5y_peak].sort_values('peak_r',key=abs,ascending=False).to_csv(ROOT/'tables/significant_consistent_links.csv',index=False)
    sources=[fp,ep,BASE/'pressure_gradient_20261104/data/anomalies.csv',BASE/'along_channel_pressure_20261105/data/anomalies.csv']
    qa={'status':'complete','drivers':len(chosen),'responses':len(y.columns),'pairs':len(result),'lags':61,'main_days':len(pc.loc['2022':]),'all_peak_alignment_checks':'passed','batched_null_scalar_crosschecks':len(chosen),'BH_independent_check':'passed','seconds':time.time()-start,'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    (ROOT/'qa/completed.json').write_text(json.dumps(qa,indent=2));print(json.dumps(qa),flush=True)
    print(result[(result.target=='Q_full')][['driver','r0','q0','peak_lag','peak_r','q_peak','same_sign_5y_peak']].round(4).to_string(index=False))

if __name__=='__main__':main()
