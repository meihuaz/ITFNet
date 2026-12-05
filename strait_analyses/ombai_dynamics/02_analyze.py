"""Fixed 0-3 day associations, annual checks, PC mappings and product sensitivity."""
from config import *
from functools import lru_cache

NBOOT=2000
PHYSICAL=['glorys_along','aviso_along','glorys_cross','aviso_cross','westward_wind','northward_wind']

def corr(x,y):return float(np.corrcoef(x,y)[0,1])

@lru_cache(maxsize=8)
def indices(n,block):
    rng=np.random.default_rng(SEED+n+block)
    starts=rng.integers(0,n,(NBOOT,int(np.ceil(n/block))))
    return ((starts[:,:,None]+np.arange(block))%n).reshape(NBOOT,-1)[:,:n]

def ci(x,y,block):
    ix=indices(len(x),block);xx=np.asarray(x)[ix];yy=np.asarray(y)[ix]
    xx-=xx.mean(1,keepdims=True);yy-=yy.mean(1,keepdims=True)
    rs=np.sum(xx*yy,axis=1)/np.sqrt(np.sum(xx*xx,axis=1)*np.sum(yy*yy,axis=1))
    return np.quantile(rs,[.025,.975])

def shift_p(x,y):
    x=np.asarray(x)-np.mean(x);y=np.asarray(y)-np.mean(y)
    rs=np.fft.ifft(np.fft.fft(y)*np.conj(np.fft.fft(x))).real/np.sqrt(x@x*(y@y))
    assert np.isclose(rs[31],corr(np.roll(x,31),y))
    null=abs(rs[30:len(x)-29]);return float((1+(null>=abs(corr(x,y))).sum())/(len(null)+1))

def bh(p):
    p=np.asarray(p);ix=np.argsort(p);out=np.empty(len(p))
    out[ix]=np.minimum(1,np.minimum.accumulate((p[ix]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]);return out

def summarize(x,y,meta,uncertainty=False):
    out=dict(**meta,n=len(x),r=corr(x,y),x_std=float(np.std(x,ddof=1)),y_std=float(np.std(y,ddof=1)))
    if uncertainty:
        for b in [30,90]:out[f'ci{b}_low'],out[f'ci{b}_high']=ci(x,y,b)
        out['circular_shift_p']=shift_p(x,y)
    return out

def main():
    setup()
    raw=pd.read_csv(ROOT/'data/daily_raw.csv',index_col=0,parse_dates=True)
    a=pd.read_csv(ROOT/'data/daily_anomalies.csv',index_col=0,parse_dates=True)
    for p in PCS:a['input_'+p]=raw[p]
    a.to_csv(ROOT/'data/analysis_series.csv',index_label='date')
    drivers=PHYSICAL+['input_'+p for p in PCS]
    rows=[];annual=[]
    for driver in drivers+['aviso_native_along','aviso_native_cross']+PCS:
        design='main' if driver in drivers else 'sensitivity'
        xy=pd.DataFrame({'x':a[driver],'y':a.Q_Sv})
        for lead in range(4):
            z=xy.assign(x=xy.x.shift(lead))
            for period,(lo,hi) in PERIODS.items():
                zz=z.loc[lo:hi].dropna()
                if period=='test':
                    assert len(zz)==1080 and np.allclose(zz.x,a.loc[zz.index-pd.Timedelta(days=lead),driver])
                rows.append(summarize(zz.x,zz.y,dict(driver=driver,response='Q_Sv',lead_days=lead,period=period,design=design),period=='test'))
            for year in [2022,2023,2024]:
                zz=z.loc[str(year)].dropna()
                annual.append(summarize(zz.x,zz.y,dict(driver=driver,lead_days=lead,year=year,design=design)))
    out=pd.DataFrame(rows);mask=(out.period=='test')&(out.design=='main');assert mask.sum()==36
    out.loc[mask,'BH_q']=bh(out.loc[mask,'circular_shift_p'])
    out.to_csv(ROOT/'tables/lag_correlations.csv',index=False)
    out.query("period=='test'").to_csv(ROOT/'tables/test_lag_correlations.csv',index=False)
    pd.DataFrame(annual).to_csv(ROOT/'tables/yearly_correlations.csv',index=False)
    # Follow-up decomposition of fixed boxes, recorded after primary results.
    extra=[];extra_year=[];differences=[]
    for product in ['glorys','aviso']:
        a[product+'_common']=(a[product+'_east']+a[product+'_west'])/2
        for component in ['east','west','common']:
            driver=product+'_'+component
            for lead in range(4):
                xy=pd.DataFrame({'x':a[driver].shift(lead),'y':a.Q_Sv}).loc['2022':]
                extra.append(summarize(xy.x,xy.y,dict(driver=driver,lead_days=lead,design='exploratory_components'),True))
                for year in [2022,2023,2024]:
                    z=xy.loc[str(year)];extra_year.append(summarize(z.x,z.y,dict(driver=driver,lead_days=lead,year=year)))
        # Paired difference CIs: overlapping confidence intervals alone do not
        # test the difference of dependent correlations.
        z=a.loc['2022':]
        for lhs,rhs in [(product+'_west',product+'_along'),(product+'_west','westward_wind'),(product+'_common',product+'_along')]:
            row={'lhs':lhs,'rhs':rhs,'difference_abs_r':abs(corr(z[lhs],z.Q_Sv))-abs(corr(z[rhs],z.Q_Sv))}
            for block in [30,90]:
                idx=indices(len(z),block)
                def boot_r(col):
                    xx=z[col].to_numpy()[idx];yy=z.Q_Sv.to_numpy()[idx]
                    xx-=xx.mean(1,keepdims=True);yy-=yy.mean(1,keepdims=True)
                    return np.sum(xx*yy,axis=1)/np.sqrt(np.sum(xx*xx,axis=1)*np.sum(yy*yy,axis=1))
                delta=abs(boot_r(lhs))-abs(boot_r(rhs))
                row[f'ci{block}_low'],row[f'ci{block}_high']=np.quantile(delta,[.025,.975])
            differences.append(row)
    extra=pd.DataFrame(extra);extra['BH_q']=bh(extra.circular_shift_p)
    extra.to_csv(ROOT/'tables/supplementary_components.csv',index=False)
    pd.DataFrame(extra_year).to_csv(ROOT/'tables/supplementary_yearly.csv',index=False)
    pd.DataFrame(differences).to_csv(ROOT/'tables/paired_correlation_differences.csv',index=False)
    a.to_csv(ROOT/'data/analysis_series.csv',index_label='date')
    mappings=[]
    for period,(lo,hi) in PERIODS.items():
        z=a.loc[lo:hi]
        for driver,response in [(f'input_{p}',f'glorys_{x}') for p in PCS for x in ['east','west','along','cross']]+[('glorys_along','aviso_along'),('glorys_cross','aviso_cross')]:
            mappings.append(summarize(z[driver],z[response],dict(driver=driver,response=response,period=period),period=='test'))
    pd.DataFrame(mappings).to_csv(ROOT/'tables/pc_and_product_mapping.csv',index=False)
    comparisons=[]
    for period,(lo,hi) in PERIODS.items():
        for driver in PHYSICAL:
            for mode,d in [('raw',raw),('anomaly',a)]:
                z=d.loc[lo:hi];comparisons.append(summarize(z[driver],z.Q_Sv,dict(period=period,driver=driver,mode=mode)))
    pd.DataFrame(comparisons).to_csv(ROOT/'tables/raw_vs_anomaly.csv',index=False)
    a.loc['2022':].agg(['mean','std','min','max']).T.to_csv(ROOT/'tables/test_amplitudes.csv',index_label='variable')
    attrpath=PROJECT/'analysis-output/all_straits_dependency_patterns/dependency_pattern_summary.csv'
    attr=pd.read_csv(attrpath).query("target=='ombai' and dimension=='source_family'")
    assert len(attr)==4 and (attr.top_k==50).all() and (attr.retained_edges==35).all()
    attr.to_csv(ROOT/'tables/existing_model_attribution.csv',index=False)
    edgepath=PROJECT/'outputs/topk_sweep/ombai/top50/stable_gradient_causal_edges_val_ombai.csv'
    edges=pd.read_csv(edgepath);stable=edges[edges.stable_selected].sort_values('rank_mean')
    top=stable[stable.source.str.startswith('ssh_')].drop_duplicates('source').head(3)
    assert top.source.tolist()==PCS
    top.to_csv(ROOT/'tables/selected_model_modes.csv',index=False)
    write_json(ROOT/'qa/analysis.json',{'status':'passed','test_n':1080,'main_test_count':36,'bootstrap_replicates':NBOOT,'bootstrap_blocks':[30,90],'seed':SEED,'lag_definition':'corr[X(t-k),Q(t)]','positive_transport':'west','ci':'paired circular moving-block bootstrap; pointwise intervals','p_value':'circular shift surrogate, offsets 30 through n-30; assumes approximate stationarity','multiplicity':'BH over 36 primary driver-lag tests; mapping and sensitivity secondary','model_attribution_source':str(attrpath),'mode_selection_source':str(edgepath),'no_new_forecast_fit':True,'daily_filter':'none','anomaly_baseline':'1993-2019 365-day month-day climate, circular 31-day smoothing, Feb29 interpolated'})
    print(out.query("period=='test' and design=='main'").pivot(index='driver',columns='lead_days',values='r').round(4).to_string())
    print('\nNative AVISO sensitivity:')
    print(out.query("period=='test' and driver.str.startswith('aviso_native')").pivot(index='driver',columns='lead_days',values='r').round(4).to_string())

if __name__=='__main__':main()
