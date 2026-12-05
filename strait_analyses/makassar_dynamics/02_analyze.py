"""Step 2: fixed correlations, uncertainty, years, and existing Fig4 attribution."""
from config import *
from functools import lru_cache

def corr(x,y):return float(np.corrcoef(x,y)[0,1])

@lru_cache(maxsize=6)
def boot_indices(n,block):
    rng=np.random.default_rng(20261015+n+block)
    starts=rng.integers(0,n,size=(2000,int(np.ceil(n/block))))
    return ((starts[:,:,None]+np.arange(block))%n).reshape(2000,-1)[:,:n]

def ci(x,y,block):
    idx=boot_indices(len(x),block);xx=np.asarray(x)[idx];yy=np.asarray(y)[idx]
    xx-=xx.mean(axis=1,keepdims=True);yy-=yy.mean(axis=1,keepdims=True)
    r=np.sum(xx*yy,axis=1)/np.sqrt(np.sum(xx*xx,axis=1)*np.sum(yy*yy,axis=1))
    return np.quantile(r,[.025,.975])

def shift_p(x,y):
    x=np.asarray(x)-np.mean(x);y=np.asarray(y)-np.mean(y)
    rs=np.fft.ifft(np.fft.fft(y)*np.conj(np.fft.fft(x))).real/np.sqrt(x@x*(y@y))
    null=np.abs(rs[30:len(x)-29]);return float((1+(null>=abs(corr(x,y))).sum())/(len(null)+1))

def bh(p):
    p=np.asarray(p);ix=np.argsort(p);out=np.empty(len(p))
    out[ix]=np.minimum(1,np.minimum.accumulate((p[ix]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]);return out

def summarize(x,y,meta,uncertainty=False,primary=False):
    row=dict(**meta,n=len(x),r=corr(x,y))
    if uncertainty:
        for block in [30,90]:row[f'ci{block}_low'],row[f'ci{block}_high']=ci(x,y,block)
    if primary:row['shift_p']=shift_p(x,y)
    return row

def main():
    setup();raw=pd.read_csv(ROOT/'data/daily_raw.csv',index_col=0,parse_dates=True);a=pd.read_csv(ROOT/'data/daily_anomalies.csv',index_col=0,parse_dates=True)
    for pc in PCS:a['input_'+pc]=raw[pc]
    a.to_csv(ROOT/'data/analysis_series.csv',index_label='date')
    physical=[f'{p}_{v}' for p in ['glorys','aviso'] for v in ['along','cross','R2','R4','R8']]+['southward_wind_local','taux_local']+[f'{comp}_W{i}' for comp in ['taux','tauy'] for i in range(1,7)]
    sensitivity=['aviso_native_along','aviso_native_cross']+PCS
    rows=[];annual=[]
    for driver in physical+['input_'+p for p in PCS]+sensitivity:
        design='physical' if driver in physical else 'pc' if driver.startswith('input_') else 'sensitivity'
        for lead in range(4):
            xy=pd.DataFrame({'x':a[driver].shift(lead),'y':a.Q_Sv})
            for period,(lo,hi) in PERIODS.items():
                z=xy.loc[lo:hi].dropna()
                if period=='test':assert len(z)==1080
                rows.append(summarize(z.x,z.y,dict(driver=driver,response='Q_Sv',design=design,lead_days=lead,period=period),period=='test',period=='test' and design=='physical'))
            for year in [2022,2023,2024]:
                z=xy.loc[str(year)].dropna();annual.append(dict(driver=driver,lead_days=lead,year=year,n=len(z),r=corr(z.x,z.y)))
    df=pd.DataFrame(rows);m=df.shift_p.notna();df.loc[m,'shift_BH_q']=bh(df.loc[m,'shift_p'])
    df.to_csv(ROOT/'tables/lag_correlations.csv',index=False);df.query("period=='test'").to_csv(ROOT/'tables/test_lag_correlations.csv',index=False)
    pd.DataFrame(annual).to_csv(ROOT/'tables/yearly_correlations.csv',index=False)
    maps=[]
    for pc in PCS:
        comp,region,_=pc.split('_');driver='input_'+pc;response=f'{comp}_{region}'
        for period,(lo,hi) in PERIODS.items():
            z=a.loc[lo:hi];maps.append(summarize(z[driver],z[response],dict(pc=pc,region_wind=response,period=period,pc_version='original_input'),period=='test'))
            maps.append(summarize(z[pc],z[response],dict(pc=pc,region_wind=response,period=period,pc_version='deseasonalized'),False))
    pd.DataFrame(maps).to_csv(ROOT/'tables/pc_physical_mapping.csv',index=False)
    attr=pd.read_csv(PROJECT/'makassar_k90_20260918/results/region_ablation_summary.csv').query("target=='makassar'").copy()
    expected=attr.delta_mae_mean.clip(lower=0)/attr.delta_mae_mean.clip(lower=0).sum()*100
    assert np.allclose(attr.normalized_contribution_percent,expected)
    attr.sort_values('normalized_contribution_percent',ascending=False).to_csv(ROOT/'tables/existing_model_regions.csv',index=False)
    attr.groupby('source_group').normalized_contribution_percent.sum().sort_values(ascending=False).to_csv(ROOT/'tables/existing_model_families.csv')
    raw.loc['2022-01-01':].describe().to_csv(ROOT/'tables/test_raw_summary.csv')
    a.loc['2022-01-01':].describe().to_csv(ROOT/'tables/test_anomaly_summary.csv')
    write_json(ROOT/'qa/analysis.json',dict(status='passed',test_days=1080,main_tests=int(m.sum()),bootstrap_draws=2000,bootstrap_blocks=[30,90],lag='corr(X(t-k),Q(t))',daily_series_filter='none',anomaly_baseline='1993-2019',inference='Circular-shift/BH assumes approximate stationarity; pointwise paired block intervals are descriptive uncertainty, not causality.',model_source='makassar_k90_20260918/results/region_ablation_summary.csv'))
    print(df.query("period=='test' and design=='physical'").pivot(index='driver',columns='lead_days',values='r').round(4).to_string())
    print(pd.DataFrame(maps).query("period=='test'").to_string(index=False))
    print(attr.groupby('source_group').normalized_contribution_percent.sum().to_string())

if __name__=='__main__':main()
