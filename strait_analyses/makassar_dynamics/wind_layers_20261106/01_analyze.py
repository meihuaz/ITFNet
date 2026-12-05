"""Fixed-box wind vs Makassar layer transport and pressure. Sources read-only.

Positive Q southward. Positive lag wind leads. No current-vector projection.
All six mean winds and four PC1s specified before correlations are computed.
"""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import importlib.util,json,time,hashlib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr,false_discovery_control
from scipy.signal import detrend

P=Path(__file__).resolve().parent
BASE=P.parent; ANALYSES=BASE.parent; PROJECT=ANALYSES.parent
spec=importlib.util.spec_from_file_location('existing_stats',ANALYSES/'maluku_dynamics/layer_ssh_analysis_20261103/01_compute.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.YEARS[:]=[2022,2023,2024];m.REPS=1999
LAYERS=['0_100','100_300','300_500','500_1000','1000_1500','1500_2000','2000_bottom','full']
PCS=[f'{c}_{w}_pc1' for w in ['W1','W4'] for c in ['taux','tauy']]

def main():
 start=time.time()
 for sub in ['data','tables','qa']:(P/sub).mkdir(parents=True,exist_ok=True)
 src=BASE/'data/daily_raw.csv'
 pcsrc=PROJECT/'dataset/EOF/windstress_era5/features/SSW_ERA5_EOF_features_100E-140E_15S-10N.csv'
 pressuresrc=ANALYSES/'multi_strait_pressure_20261105/data/anomalies/makassar.csv'
 raw=m.read(src);pc=m.read(pcsrc);press=m.read(pressuresrc)
 assert raw.index.equals(press.index)
 w=pd.DataFrame(index=raw.index)
 for reg in ['local','W1','W4']:
  w[reg+'_south']=-raw['tauy_'+reg]
  w[reg+'_east']=raw['taux_'+reg]
 for col in PCS:w[col]=pc[col].reindex(w.index)
 assert np.isfinite(w.values).all() and (np.diff(w.index.values)==np.timedelta64(1,'D')).all()
 a=m.anomaly(w);a.to_csv(P/'data/wind_anomalies.csv',index_label='date')
 press.to_csv(P/'data/transport_pressure_anomalies.csv',index_label='date')
 sources={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [src,pcsrc,pressuresrc,Path(__file__)]}
 protocol={'main_period':['2022-01-01','2024-12-15'],'annual_checks':list(range(2020,2025)),
 'climatology':'1993-2019 calendar-day climatology; 31-day smoothing of climatology only',
 'wind_boxes':{'local':[117.5,120.5,-3,2],'W1':[100,113,-2,10],'W4':[100,113,-15,-2]},
 'wind_average':'Existing ocean masks and cosine-latitude weights; upper region boundaries exclusive at 113E and 2S',
 'wind_directions':'south=-tauy; east=taux. These are geographic components, NOT velocity-vector projections.',
 'Q':'southward original whole section transport at each layer; Q_full is sum of seven disjoint layers',
 'dQ':'Q(t)-Q(t-1); paired wind is [wind(t)+wind(t-1)]/2; lagged averages shift together',
 'pressure':'Gcross_total east-minus-west Pa/m; F1_total southward equivalent Sv/day; existing matched-mask pressure',
 'lag':'positive k = wind(t) vs response(t+k); pairs within same calendar year; search -30..30 days',
 'inference':'1999 independent within-year circular shifts, offsets at least 60 days; max61 correction for searched peak; separate BH across all320 pairs for r0 and peak; fixed0..3 correction across1280 comparisons',
 'PC_scope':'Four first PCs, not all retained modes; PC signs are arbitrary and retained as in input',
 'sources':sources}
 (P/'qa/protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
 rows=[];lags=[];fixed=[];mapping=[]
 for driver in a:
  for layer in LAYERS:
   for response in ['Q','dQ','cross_pressure','along_pressure']:
    x=a[driver]
    if response=='Q':y=press['Q_'+layer]
    elif response=='dQ':y=press['Q_'+layer].diff();x=(x+x.shift(1))/2
    elif response=='cross_pressure':y=press['Gcross_total_'+layer]
    else:y=press['F1_total_'+layer]
    obs=m.curve(x,y);null=m.shift_null(x,y);i=int(np.argmax(abs(obs)));k=int(m.LAGS[i])
    pvals=(1+(abs(null)>=abs(obs)).sum(axis=0))/(m.REPS+1)
    row={'driver':driver,'layer':layer,'response':response,'r0':obs[30], 'p0':pvals[30],
     'peak_lag':k,'peak_r':obs[i],'peak_p':(1+(abs(null).max(axis=1)>=abs(obs[i])).sum())/(m.REPS+1),
     'boundary':abs(k)==30,'year_centered_r0':m.r(*m.joined(x,y,0,center=True)),
     'year_centered_peak':m.r(*m.joined(x,y,k,center=True))}
    dx=[];dy=[]
    for yr in range(2020,2025):
     u,v=m.joined(x,y,0,[yr]);row[f'r0_{yr}']=m.r(u,v);row[f'rpeak_{yr}']=m.r(*m.joined(x,y,k,[yr]))
     if yr>=2022:dx.append(detrend(u));dy.append(detrend(v))
    row['detrended_r0']=m.r(np.concatenate(dx),np.concatenate(dy))
    row['same_sign_5y_r0']=all(np.sign(row[f'r0_{yr}'])==np.sign(row['r0']) for yr in range(2020,2025))
    row['same_sign_5y_peak']=all(np.sign(row[f'rpeak_{yr}'])==np.sign(row['peak_r']) for yr in range(2020,2025))
    row['n0']=len(m.joined(x,y,0)[0])
    # Independent SciPy verification of each zero-lag correlation.
    assert abs(pearsonr(*m.joined(x,y,0)).statistic-row['r0'])<1e-12
    for lag,r,p in zip(m.LAGS,obs,pvals):
     item={'driver':driver,'layer':layer,'response':response,'lag':int(lag),'r':r,'p':p}
     lags.append(item)
     if lag in [0,1,2,3]:fixed.append(item.copy())
    rows.append(row)
  print('completed',driver,len(rows),'seconds',round(time.time()-start,1),flush=True)
  pd.DataFrame(rows).to_csv(P/'tables/in_progress.csv',index=False)
 d=pd.DataFrame(rows);d['q0']=false_discovery_control(d.p0);d['q_peak']=false_discovery_control(d.peak_p)
 d.to_csv(P/'tables/all_results.csv',index=False)
 pd.DataFrame(lags).to_csv(P/'tables/lag_curves.csv',index=False)
 f=pd.DataFrame(fixed);f['q_fixed']=false_discovery_control(f.p);f.to_csv(P/'tables/fixed_0_3_days.csv',index=False)
 for pcname in PCS:
  comp,reg,_=pcname.split('_');mean=reg+('_east' if comp=='taux' else '_south')
  mapping.append({'pc':pcname,'regional_mean':mean,'r_anomaly':m.r(*m.joined(a[pcname],a[mean],0))})
 pd.DataFrame(mapping).to_csv(P/'tables/pc_mean_mapping.csv',index=False)
 d[d.response.isin(['Q','dQ'])].to_csv(P/'tables/wind_transport.csv',index=False)
 (P/'qa/completed.json').write_text(json.dumps({'status':'complete','pairs':len(d),'elapsed_seconds':time.time()-start,'independent_scipy_all_r0':'passed'},indent=2))
 print(d[(d.response=='Q')&(~d.driver.str.contains('pc'))][['driver','layer','r0','q0','peak_lag','peak_r','q_peak','same_sign_5y_r0']].round(4).to_string(index=False),flush=True)
if __name__=='__main__':main()
