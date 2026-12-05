"""Timor wind, layered transport and pressure links; fixed domains and lag search.
Uses original 50-depth transport cache, not legacy upper-500m velocities.
Positive lag means wind leads the response. Does not edit the manuscript.
"""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import importlib.util,json,hashlib,time
import numpy as np
import pandas as pd
from scipy.stats import pearsonr,false_discovery_control
from scipy.signal import detrend

P=Path(__file__).resolve().parent
S=P.parent; PROJECT=S.parent; B=S/'lombok_timor_dynamics'
spec=importlib.util.spec_from_file_location('stats_timor',S/'maluku_dynamics/layer_ssh_analysis_20261103/01_compute.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.YEARS[:]=[2022,2023,2024];m.REPS=1999
LAYERS=['0_100','100_300','300_500','500_1000','1000_1500','1500_2000','2000_bottom','full']
for sub in ['data','tables','qa','figures']:(P/sub).mkdir(parents=True,exist_ok=True)

def read(p):
    d=pd.read_csv(p,index_col=0,parse_dates=True)
    assert d.index.is_unique and d.index.is_monotonic_increasing
    return d

def main():
    start=time.time()
    source=B/'data/physical_indices_derived.csv'
    pcsource=PROJECT/'dataset/EOF/windstress_era5/features/SSW_ERA5_EOF_features_100E-140E_15S-10N.csv'
    projection=B/'timor_current_projection_20261022/projected_stress_raw.csv'
    raw=read(source);pc=read(pcsource);pr=read(projection)
    C=S/'multi_strait_pressure_20261105/data/server/timor'
    geo=np.load(C/'coordinates.npz');dates=pd.DatetimeIndex(geo['dates'])
    met=pd.DataFrame(np.load(C/'raw_metrics.npy'),index=dates,columns=json.loads((C/'columns.json').read_text()))
    x=pd.DataFrame(index=dates)
    for region in ['timor_local','W5','W6']:
        label='local' if region=='timor_local' else region
        x[label+'_west_stress']=-raw['taux_'+region].reindex(dates)
        x[label+'_north_stress']=raw['tauy_'+region].reindex(dates)
    for region in ['W5','W6']:x['taux_'+region+'_pc1']=pc['taux_'+region+'_pc1'].reindex(dates)
    for region in ['local','W6']:x[region+'_along_mean_current']=pr[region+'_along_current'].reindex(dates)
    assert len(dates)==11672 and dates.equals(pd.date_range('1993-01-01','2024-12-15'))
    assert np.isfinite(x.to_numpy()).all()
    y=met[['Q_'+z for z in LAYERS]+['Gcross_total_'+z for z in LAYERS]]
    assert np.isfinite(y.to_numpy()).all()
    assert np.max(abs(met[[f'Q_{z}' for z in LAYERS[:-1]]].sum(axis=1)-met.Q_full))<1e-9
    ax=m.anomaly(x);ay=m.anomaly(y)
    x.join(y).to_csv(P/'data/raw.csv',index_label='date')
    ax.join(ay).to_csv(P/'data/anomalies.csv',index_label='date')
    reference=read(B/'data/physical_anomalies.csv')
    qa={'n_days':len(dates),'n_test':len(ax.loc['2022':]),'test_period':['2022-01-01','2024-12-15'],
        'direction':'westward transport positive; west wind=-taux; north wind=+tauy; PC original sign retained',
        'regions':{'local':[124,128,-13,-10],'W5':[113,127,-15,-2],'W6':[127,140,-15,-2]},
        'section':'126 E, 14.4 S to 9 S; original 50-level GLORYS NC-derived layers',
        'pressure':'cross-section north-minus-south TOTAL pressure gradient; same valid pressure domain as previous diagnostics',
        'current_projection':'spatially varying fixed 1993-2019 mean SURFACE current direction; no daily current/transport used to choose projection',
        'climatology':'1993-2019 calendar-day mean, 31-day circular smoothing of climatology only; leap day interpolation; all PCs also deseasonalized',
        'primary_statistic':'Pearson correlation of DAILY ANOMALIES; no temporal bandpass',
        'lag':'-30..30 days; positive wind leads; pairs never cross year boundaries',
        'null':'1999 independently shifted years, offsets 60..N-60; preserves annual means and serial structure; max-absolute correlation across 61 lags for peak test',
        'multiplicity':'BH over all 10 drivers x 8 layers x 3 responses = 240 tests separately for r0 and searched peaks',
        'dQ':'Q(t)-Q(t-1), paired with [wind(t-1)+wind(t)]/2; lag relative to interval endpoint',
        'sensitivity':'annual mean removal, within-year detrending, 2020-2024 annual r, 2022-selected lag checked on 2023-2024',
        'raw_correlation_note':'season-including daily r and 365-day climatology r are descriptive only, not significance evidence',
        'sources':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,pcsource,projection,C/'raw_metrics.npy',C/'coordinates.npz']}}
    qa['cached_wind_anomaly_max_error']=float(np.max(abs(ax.local_west_stress+reference.taux_timor_local.reindex(dates))))
    qa['old_full_Q_anomaly_r']=float(ay.Q_full.corr(reference.timor.reindex(dates)))
    (P/'qa/protocol.json').write_text(json.dumps(qa,indent=2))
    rows=[];curves=[]
    for driver in x:
        for layer in LAYERS:
            for response in ['Q','dQ','pressure']:
                xx=ax[driver];yy=ay[('Gcross_total_' if response=='pressure' else 'Q_')+layer]
                if response=='dQ':xx=(xx+xx.shift(1))/2;yy=yy.diff()
                obs=m.curve(xx,yy);null=m.shift_null(xx,yy);ix=int(abs(obs).argmax());lag=int(m.LAGS[ix])
                row=dict(driver=driver,layer=layer,response=response,r0=obs[30],p0=(1+(abs(null[:,30])>=abs(obs[30])).sum())/(m.REPS+1),peak_lag=lag,peak_r=obs[ix],peak_p=(1+(abs(null).max(axis=1)>=abs(obs[ix])).sum())/(m.REPS+1),peak_boundary=abs(lag)==30,n0=len(m.joined(xx,yy,0)[0]),r1=obs[31],r2=obs[32],r3=obs[33])
                u,v=m.joined(xx,yy,0);assert abs(pearsonr(u,v).statistic-row['r0'])<1e-12
                row['r0_year_centered']=m.r(*m.joined(xx,yy,0,center=True))
                row['peak_year_centered']=m.r(*m.joined(xx,yy,lag,center=True))
                du=[];dv=[]
                for yr in range(2020,2025):
                    u,v=m.joined(xx,yy,0,[yr]);row[f'r0_{yr}']=m.r(u,v)
                    row[f'rpeak_{yr}']=m.r(*m.joined(xx,yy,lag,[yr]))
                    if yr>=2022:du.append(detrend(u));dv.append(detrend(v))
                row['r0_detrended']=m.r(np.concatenate(du),np.concatenate(dv))
                row['same_sign_5y']=all(np.sign(row[f'r0_{yr}'])==np.sign(row['r0']) for yr in range(2020,2025))
                row['peak_same_sign_5y']=all(np.sign(row[f'rpeak_{yr}'])==np.sign(row['peak_r']) for yr in range(2020,2025))
                train=m.curve(xx,yy,[2022]);kl=int(m.LAGS[abs(train).argmax()])
                row['lag_selected_2022']=kl
                row['r_2022_selected']=train[kl+30]
                row['r_2023_at_selected']=m.r(*m.joined(xx,yy,kl,[2023]))
                row['r_2024_at_selected']=m.r(*m.joined(xx,yy,kl,[2024]))
                if response=='Q':
                    row['raw_daily_r']=m.r(*m.joined(x[driver],y['Q_'+layer],0))
                    climatology=(x[driver]-ax[driver]).loc['2001'];cq=(y['Q_'+layer]-ay['Q_'+layer]).loc['2001']
                    row['climatology_r']=climatology.corr(cq)
                    if driver.endswith('west_stress'):row['r0_ci95_block90_low'],row['r0_ci95_block90_high']=m.boot(xx,yy,0,90)
                rows.append(row)
                for k,r in zip(m.LAGS,obs):curves.append(dict(driver=driver,layer=layer,response=response,lag=int(k),r=r))
        print(driver,'done',len(rows),'pairs',round(time.time()-start,1),'seconds',flush=True)
        pd.DataFrame(rows).to_csv(P/'tables/partial.csv',index=False)
    d=pd.DataFrame(rows);d['q0']=false_discovery_control(d.p0.to_numpy());d['q_peak']=false_discovery_control(d.peak_p.to_numpy())
    d.to_csv(P/'tables/all_results.csv',index=False)
    pd.DataFrame(curves).to_csv(P/'tables/lag_curves.csv',index=False)
    d[d.response=='Q'].to_csv(P/'tables/wind_vs_transport.csv',index=False)
    d[d.response=='dQ'].to_csv(P/'tables/wind_vs_increment.csv',index=False)
    d[d.response=='pressure'].to_csv(P/'tables/wind_vs_pressure.csv',index=False)
    ax.loc['2022':].corr().to_csv(P/'tables/wind_indicator_correlations.csv')
    # Annual standard deviations quantify the variance carried by each layer.
    ay.filter(regex='^Q_').loc['2022':].std().to_csv(P/'tables/layer_std.csv')
    qa['status']='complete';qa['pairs']=len(d);qa['elapsed_seconds']=time.time()-start
    (P/'qa/complete.json').write_text(json.dumps(qa,indent=2))
    print(d[(d.response=='Q')&d.driver.str.endswith('west_stress')][['driver','layer','r0','q0','peak_lag','peak_r','q_peak','same_sign_5y']].round(4).to_string(index=False))

if __name__=='__main__':main()
