"""Fixed 0--3 day links and direct wind momentum diagnostic, no ML ablation."""
from config import *
from functools import lru_cache

SEED, NBOOT = 20261010, 2000
SSH_PC = 'ssh_cluster_3_pc1'

def corr(x,y):
    return float(np.corrcoef(x,y)[0,1])

@lru_cache(maxsize=8)
def bootstrap_indices(n,block):
    rng=np.random.default_rng(SEED+block+n)
    starts=rng.integers(0,n,size=(NBOOT,int(np.ceil(n/block))))
    return ((starts[:,:,None]+np.arange(block))%n).reshape(NBOOT,-1)[:,:n]

def block_ci(x,y,block):
    idx=bootstrap_indices(len(x),block)
    xx=np.asarray(x)[idx]; yy=np.asarray(y)[idx]
    xx-=xx.mean(axis=1,keepdims=True); yy-=yy.mean(axis=1,keepdims=True)
    rs=np.sum(xx*yy,axis=1)/np.sqrt(np.sum(xx*xx,axis=1)*np.sum(yy*yy,axis=1))
    return np.quantile(rs,[.025,.975])

def shift_p(x,y):
    x=np.asarray(x)-np.mean(x);y=np.asarray(y)-np.mean(y)
    rs=np.fft.ifft(np.fft.fft(y)*np.conj(np.fft.fft(x))).real/np.sqrt(x@x*(y@y))
    assert np.isclose(rs[31],corr(np.roll(x,31),y))
    null=np.abs(rs[30:len(x)-29]);r=abs(corr(x,y))
    return float((1+(null>=r).sum())/(1+len(null)))

def bh(p):
    p=np.asarray(p);ix=np.argsort(p);out=np.empty(len(p))
    out[ix]=np.minimum(1,np.minimum.accumulate((p[ix]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1])
    return out

def summarize(x,y,metadata,uncertainty=False,primary=False):
    row=dict(**metadata,n=len(x),r=corr(x,y))
    if uncertainty:
        for b in [30,90]:
            row[f'ci{b}_low'],row[f'ci{b}_high']=block_ci(x,y,b)
    if primary:
        row['circular_shift_p']=shift_p(x,y)
    return row

def main():
    setup()
    raw=pd.read_csv(ROOT/'data/daily_raw.csv',index_col=0,parse_dates=True)
    a=pd.read_csv(ROOT/'data/daily_anomalies.csv',index_col=0,parse_dates=True)
    for pc in PCS+[SSH_PC]:
        a['input_'+pc]=raw[pc]
    a.to_csv(ROOT/'data/analysis_series.csv',index_label='date')
    links=[]
    for pc in PCS+[SSH_PC]:
        links += [('input_'+pc,'Q_Sv','model_pc_to_Q','main'),(pc,'Q_Sv','pc_deseason_to_Q','sensitivity')]
    for wind in ['taux_java_local','tauy_java_upstream']:
        links.append((wind,'Q_Sv','physical_wind_to_Q','main'))
        for head in ['head_glorys','head_aviso']:
            links.append((wind,head,'wind_to_head','main'))
    for head in ['head_glorys','head_aviso']:
        links.append((head,'Q_Sv','head_to_Q','main'))
    rows=[];annual=[]
    for driver,response,link,design in links:
        for lead in range(4):
            xy=pd.DataFrame({'x':a[driver].shift(lead),'y':a[response]})
            for period,(lo,hi) in PERIODS.items():
                z=xy.loc[lo:hi].dropna()
                if period=='test':
                    assert len(z)==1080
                    assert np.allclose(z.x,a.loc[z.index-pd.Timedelta(days=lead),driver])
                meta=dict(driver=driver,response=response,link=link,design=design,lead_days=lead,period=period,series='analysis_series',start=str(z.index.min().date()),end=str(z.index.max().date()))
                rows.append(summarize(z.x,z.y,meta,period=='test',period=='test' and design=='main'))
            for year in [2022,2023,2024]:
                z=xy.loc[str(year)].dropna()
                annual.append(dict(driver=driver,response=response,link=link,design=design,lead_days=lead,year=year,n=len(z),r=corr(z.x,z.y)))
        print('association',driver,'->',response,design,flush=True)
    out=pd.DataFrame(rows)
    # Physical interpretation of model modes. PC input is preserved, regional
    # quantities are day anomalies. All mappings are stated before analysis.
    mappings=[('input_tauy_W1_pc1','tauy_java_upstream'),('input_taux_W4_pc1','taux_java_local'),('input_taux_W1_pc1','taux_java_upstream'),('input_ssh_cluster_3_pc1','ssh_glorys_west'),('input_ssh_cluster_3_pc1','head_glorys'),('head_glorys','head_aviso')]
    maps=[]
    for driver,response in mappings:
        for period,(lo,hi) in PERIODS.items():
            z=a.loc[lo:hi]
            maps.append(summarize(z[driver],z[response],dict(driver=driver,response=response,period=period),period=='test'))
    pd.DataFrame(maps).to_csv(ROOT/'tables/pc_physical_mapping.csv',index=False)
    # Diagnose the rate of transport change, separately from its level.
    mom=a[['Q_Sv','Fwind_Sv_day']].copy()
    mom['Fwind_interval_Sv_day']=(mom.Fwind_Sv_day+mom.Fwind_Sv_day.shift(1))/2
    mom['dQ_backward_Sv_day']=mom.Q_Sv-mom.Q_Sv.shift(1)
    mom['dQ_central_Sv_day']=(mom.Q_Sv.shift(-1)-mom.Q_Sv.shift(1))/2
    mom['dQ_forward_Sv_day']=mom.Q_Sv.shift(-1)-mom.Q_Sv
    mom.to_csv(ROOT/'data/momentum_anomalies.csv',index_label='date')
    mom_pairs=[('Fwind_interval_Sv_day','dQ_backward_Sv_day','main'),('Fwind_Sv_day','dQ_central_Sv_day','sensitivity'),('Fwind_Sv_day','dQ_forward_Sv_day','sensitivity'),('Fwind_Sv_day','Q_Sv','sensitivity')]
    mr=[];my=[]
    for driver,response,design in mom_pairs:
        for period,(lo,hi) in PERIODS.items():
            # Trim one day at each end so all three differencing schemes use
            # the same interior dates without reaching into the next period.
            z=mom.loc[pd.Timestamp(lo)+pd.Timedelta(days=1):pd.Timestamp(hi)-pd.Timedelta(days=1)]
            assert z[[driver,response]].notna().all().all()
            meta=dict(driver=driver,response=response,design=design,period=period,start=str(z.index.min().date()),end=str(z.index.max().date()))
            row=summarize(z[driver],z[response],meta,period=='test',period=='test' and design=='main')
            row.update(driver_std=z[driver].std(),response_std=z[response].std())
            if response!='Q_Sv':row['unresolved_std']=(z[response]-z[driver]).std()
            mr.append(row)
        for year in [2022,2023,2024]:
            z=mom.loc[str(year)].iloc[1:-1]
            my.append(dict(driver=driver,response=response,design=design,year=year,n=len(z),r=corr(z[driver],z[response])))
    mr=pd.DataFrame(mr)
    # Control the explicitly declared family of 48 lag tests + 1 momentum test.
    mask=out.circular_shift_p.notna(); mm=mr.circular_shift_p.notna()
    ps=np.r_[out.loc[mask,'circular_shift_p'],mr.loc[mm,'circular_shift_p']]
    qs=bh(ps);out.loc[mask,'shift_BH_q']=qs[:mask.sum()];mr.loc[mm,'shift_BH_q']=qs[mask.sum():]
    out.to_csv(ROOT/'tables/lag_correlations.csv',index=False)
    out.query("period=='test'").to_csv(ROOT/'tables/test_lag_correlations.csv',index=False)
    pd.DataFrame(annual).to_csv(ROOT/'tables/yearly_correlations.csv',index=False)
    mr.to_csv(ROOT/'tables/momentum_correlations.csv',index=False)
    pd.DataFrame(my).to_csv(ROOT/'tables/momentum_yearly.csv',index=False)
    seasonal=raw.loc[:'2019-12-31'].groupby(raw.loc[:'2019-12-31'].index.month).mean()
    seasonal.to_csv(ROOT/'tables/train_monthly_cycle.csv',index_label='month')
    rr=[]
    for period,(lo,hi) in PERIODS.items():
        for col in ['taux_java_local','tauy_java_upstream','head_glorys','head_aviso']:
            for mode,d in [('raw_daily',raw),('daily_anomaly',a)]:
                z=d.loc[lo:hi]
                rr.append(dict(driver=col,response='Q_Sv',period=period,mode=mode,n=len(z),r=corr(z[col],z.Q_Sv)))
    pd.DataFrame(rr).to_csv(ROOT/'tables/raw_vs_anomaly_correlations.csv',index=False)
    attr=pd.read_csv(PROJECT/'analysis-output/all_straits_dependency_patterns/dependency_pattern_summary.csv')
    attr.query("target=='java' and dimension=='source_family'").to_csv(ROOT/'tables/existing_model_attribution.csv',index=False)
    write_json(ROOT/'qa/analysis.json',dict(status='pass',test_dates=1080,momentum_test_dates=1078,bootstrap_replicates=NBOOT,bootstrap_blocks=[30,90],seed=SEED,main_test_count=len(ps),correlation_unit='Pearson r; not a dynamical contribution fraction',positive_lead='corr(X(t-k),Y(t)); driver leads response',physical_anomaly_baseline='1993-2019 month-day climate; 365-day circular 31-day smoothing; Feb29 interpolated',pc_main='Original existing model PC; deseasonalized sensitivity stored separately',filter='None on the daily observations',inference='Retrospective associations; block intervals pointwise; circular shift/BH is a stationarity-dependent diagnostic; not causal tests',no_new_forecast_model=True))
    print(out.query("period=='test' and design=='main' and response=='Q_Sv'").pivot(index='driver',columns='lead_days',values='r').round(4).to_string())
    print(mr.query("period=='test'").to_string(index=False))

if __name__=='__main__':main()
