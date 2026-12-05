"""Read-only Maluku SSH/layer diagnostics. Positive lag: SSH leads northward Q.

Year-bounded pairs, fixed -30..30 d search; 1993-2019 calendar climatology.
Do not interpret the 0-500 m reconstruction as full-depth transport.
"""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import json,hashlib,sys
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.stats import pearsonr

ROOT=Path(__file__).resolve().parent; BASE=ROOT.parent
OLD=BASE/'ssh_mechanism_check_20261030/data/server'
LAGS=np.arange(-30,31); YEARS=[2022,2023]; REPS=1999
MEANS=[f'{p}_R{r}' for p in ['glorys','aviso'] for r in [1,2,7]]
PCS=['ssh_cluster_1_pc1','ssh_cluster_2_pc1','ssh_cluster_7_pc1','ssh_cluster_7_pc2']
LAYERS=['q0_100','q100_300','q300_500']; TARGETS=LAYERS+['q0_500','Q_full']
for s in ['data','tables','qa','figures']: (ROOT/s).mkdir(parents=True,exist_ok=True)

def read(p):
    d=pd.read_csv(p,index_col=0,parse_dates=True)
    assert d.index.is_unique and d.index.is_monotonic_increasing
    return d

def anomaly(d):
    ref=d.loc['1993':'2019']; keys=pd.date_range('2001-01-01','2001-12-31').strftime('%m-%d')
    c=ref.groupby(ref.index.strftime('%m-%d')).mean().reindex(keys)
    assert np.isfinite(c).all().all()
    c[:]=uniform_filter1d(c.values,31,axis=0,mode='wrap')
    c.loc['02-29']=(c.loc['02-28']+c.loc['03-01'])/2
    return d-c.loc[d.index.strftime('%m-%d')].values

def bh(p):
    p=np.asarray(p); order=np.argsort(p); q=np.empty(len(p)); q[order]=np.minimum(1,np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]);return q

def r(x,y):return float(np.corrcoef(x,y)[0,1])
def pair(x,y,k):
    if k>0:return x[:-k],y[k:]
    if k<0:return x[-k:],y[:k]
    return x,y

def joined(x,y,k,years=YEARS,center=False):
    xx=[];yy=[]
    for year in years:
        a,b=pair(x.loc[str(year)].values,y.loc[str(year)].values,k)
        if center:a=a-a.mean();b=b-b.mean()
        xx.append(a);yy.append(b)
    return np.concatenate(xx),np.concatenate(yy)

def curve(x,y,years=YEARS,center=False):
    return np.array([r(*joined(x,y,int(k),years,center)) for k in LAGS])

def shift_null(x,y):
    # Independent within-year circular shifts retain year-specific means and serial structure.
    # Exclude +/-60 d so null offsets do not overlap the +/-30 d search neighborhood.
    rng=np.random.default_rng(20261103); sums=[]
    for year in YEARS:
        a=x.loc[str(year)].values;b=y.loc[str(year)].values;n=len(a)
        offsets=np.arange(60,n-59); selected=rng.integers(0,len(offsets),REPS)
        rolled=a[(np.arange(n)[None,:]-offsets[:,None])%n]
        out=[]
        for k in LAGS:
            ai,bi=pair(np.arange(n),np.arange(n),int(k)); aa=rolled[:,ai];bb=b[bi]
            out.append((len(bi),aa.sum(1)[selected],(aa*aa).sum(1)[selected],bb.sum(),bb@bb,(aa@bb)[selected]))
        sums.append(out)
    null=[]
    for i in range(len(LAGS)):
        vals=[sum(sums[j][i][v] for j in range(len(YEARS))) for v in range(6)]
        n,sx,sxx,sy,syy,sxy=vals
        null.append((sxy-sx*sy/n)/np.sqrt((sxx-sx*sx/n)*(syy-sy*sy/n)))
    return np.asarray(null).T

def boot(x,y,k,block,other=None):
    rng=np.random.default_rng(20261103+block); aa=[];bb=[];cc=[]
    for year in YEARS:
        a,b=pair(x.loc[str(year)].values,y.loc[str(year)].values,k);n=len(a)
        starts=rng.integers(n,size=(2000,int(np.ceil(n/block))))
        ix=((starts[:,:,None]+np.arange(block))%n).reshape(2000,-1)[:,:n]
        aa.append(a[ix]);bb.append(b[ix])
        if other is not None:cc.append(pair(x.loc[str(year)].values,other.loc[str(year)].values,k)[1][ix])
    a=np.concatenate(aa,axis=1);b=np.concatenate(bb,axis=1)
    a-=a.mean(1)[:,None];b-=b.mean(1)[:,None]
    rr=(a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))
    if other is not None:
        c=np.concatenate(cc,axis=1);c-=c.mean(1)[:,None]
        rr-=(a*c).sum(1)/np.sqrt((a*a).sum(1)*(c*c).sum(1))
    return np.quantile(rr,[.025,.975])

def main():
    raw=read(BASE/'data/daily_raw.csv');g=np.load(OLD/'section_coordinates.npz')
    v=np.load(OLD/'section_v.npy',mmap_mode='r'); dates=pd.DatetimeIndex(g['dates'])
    assert v.shape==(len(dates),32,31) and np.isfinite(v[:,g['wet']]).all()
    q=pd.DataFrame(index=dates); bounds=g['interfaces'];width=g['width_m']
    for name,lo,hi in [('q0_100',0,100),('q100_300',100,300),('q300_500',300,500)]:
        dz=np.maximum(0,np.minimum(bounds[1:],hi)-np.maximum(bounds[:-1],lo))
        q[name]=np.nansum(v.astype(float)*dz[None,:,None]*width[None,None,:],axis=(1,2))/1e6
    q['q0_500']=q[LAYERS].sum(axis=1)
    old=read(OLD/'upper_transport.csv');err=float(np.max(abs(q-old).values));assert err<1e-10
    # All predictor series, including PCs, are deseasonalized for this task.
    data=anomaly(raw[MEANS+PCS+['Q_Sv','glorys_head_SN','aviso_head_SN','glorys_head_EW','aviso_head_EW']]).rename(columns={'Q_Sv':'Q_full'})
    data=data.join(anomaly(q));data=data.loc[:'2023-12-31']
    assert np.isfinite(data.values).all()
    extra=[]
    for p in ['glorys','aviso']:
        for a,b in [(1,2),(1,7),(2,7)]:
            key=f'{p}_R{a}_minus_R{b}';data[key]=data[f'{p}_R{a}']-data[f'{p}_R{b}'];extra.append(key)
        extra += [p+'_head_SN',p+'_head_EW']
    data.to_csv(ROOT/'data/deseasonalized_daily.csv',index_label='date');q.to_csv(ROOT/'data/recomputed_layer_transport.csv',index_label='date')
    qa={'period':['2022-01-01','2023-12-31'],'years_additional':[2020,2021], 'direction':'northward positive', 'lag_definition':'corr[SSH(t-k),Q(t)]; k>0 SSH leads, k<0 SSH lags; pairs restricted to same calendar year', 'depth_m':[0,100,300,500], 'no_deep_residual_used':True,'integration_max_error_Sv':err,'climatology':'1993-2019 calendar-day mean, 31-day circular smoothing of climatology only; Feb29 interpolated; all PCs also deseasonalized', 'null':'1999 independent within-year circular shifts, offsets60..N-60; year means retained; max absolute r across61 lags; BH across predictors x five targets within mean/PC/head families', 'ci':'2000 paired within-year circular block resamples at30/90d; pointwise, NOT selection-adjusted peak intervals','no_full_depth_2024_layer_data':True}
    qa['sources']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [BASE/'data/daily_raw.csv',OLD/'section_coordinates.npz',OLD/'section_v.npy',BASE/'tables/model_regions.csv',BASE/'data/grid.npz']}
    (ROOT/'qa/protocol.json').write_text(json.dumps(qa,indent=2),encoding='utf-8')
    rows=[];summary=[];annual=[]
    for family,drivers in [('regional_mean',MEANS),('PC',PCS),('SSH_difference',extra)]:
        for driver in drivers:
            x=data[driver]
            for target in TARGETS:
                y=data[target];obs=curve(x,y);wy=curve(x,y,center=True);null=shift_null(x,y)
                p_each=(1+(abs(null)>=abs(obs)).sum(0))/(REPS+1)
                peak_i=int(np.argmax(abs(obs)));k=int(LAGS[peak_i]);peak=obs[peak_i]
                pmax=(1+np.sum(np.max(abs(null),axis=1)>=abs(peak)))/(REPS+1)
                train=curve(x,y,[2022]);kl=int(LAGS[np.argmax(abs(train))])
                rr={'family':family,'driver':driver,'target':target,'r0':obs[30],'r1':obs[31],'r2':obs[32],'r3':obs[33], 'within_year_centered_r0':wy[30], 'peak_lag_days':k,'peak_r':peak,'peak_within_year_centered_r':wy[peak_i], 'peak_p_search':pmax,'p0':p_each[30], 'peak_at_search_boundary':abs(k)==30,'lag_selected_2022':kl,'r_2022_selected':train[kl+30],'r_2023_at_2022_lag':curve(x,y,[2023])[kl+30]}
                for block in [30,90]:
                    for lab,lag in [('r0',0),('peak',k)]:
                        lo,hi=boot(x,y,lag,block);rr[f'{lab}_ci{block}_lo']=lo;rr[f'{lab}_ci{block}_hi']=hi
                for i,lag in enumerate(LAGS):rows.append({'family':family,'driver':driver,'target':target,'lag_days':int(lag),'r':obs[i],'r_within_year_centered':wy[i],'n':len(joined(x,y,int(lag))[0]),'p_pointwise':p_each[i]})
                for year in [2020,2021,2022,2023]:
                    ac=curve(x,y,[year]);ai=np.argmax(abs(ac))
                    annual.append({'family':family,'driver':driver,'target':target,'year':year,'r0':ac[30],'r_at_pooled_peak':ac[k+30],'pooled_peak_lag':k,'year_peak_lag':int(LAGS[ai]),'year_peak_r':ac[ai]})
                    rr[f'r0_{year}']=ac[30];rr[f'r_peaklag_{year}']=ac[k+30]
                summary.append(rr)
            print('finished',family,driver,flush=True)
    ss=pd.DataFrame(summary)
    for family,idx in ss.groupby('family').groups.items():
        ss.loc[idx,'peak_q_search_family']=bh(ss.loc[idx,'peak_p_search']);ss.loc[idx,'q0_family']=bh(ss.loc[idx,'p0'])
    ss['peak_q_all100']=bh(ss.peak_p_search)
    ss.to_csv(ROOT/'tables/summary.csv',index=False);pd.DataFrame(rows).to_csv(ROOT/'tables/lag_curves.csv',index=False);pd.DataFrame(annual).to_csv(ROOT/'tables/annual.csv',index=False)
    diffs=[]
    for driver in MEANS+PCS:
        for shallow,deep in [('q0_100','q100_300'),('q0_100','q300_500')]:
            x=data[driver];y=data[shallow];z=data[deep]
            item={'driver':driver,'shallow':shallow,'deep':deep,'delta_r':r(*joined(x,y,0))-r(*joined(x,z,0))}
            for block in [30,90]:
                lo,hi=boot(x,y,0,block,other=z);item[f'ci{block}_lo']=lo;item[f'ci{block}_hi']=hi
            diffs.append(item)
    pd.DataFrame(diffs).to_csv(ROOT/'tables/layer_differences.csv',index=False)
    # Annual mean removal diagnoses pooled interannual offsets, rather than asserting daily mechanisms.
    data.loc['2020':'2023'].groupby(data.loc['2020':'2023'].index.year).mean().to_csv(ROOT/'tables/annual_anomaly_means.csv')
    data.loc['2022':'2023',MEANS+PCS].corr().to_csv(ROOT/'tables/predictor_correlations.csv')
    q.loc['2022':'2023'].agg(['mean','std']).to_csv(ROOT/'tables/layer_raw_summary.csv')
    print(ss[ss.family=='regional_mean'][['driver','target','r0','peak_lag_days','peak_r','peak_q_search_family','r0_2022','r0_2023']].round(4).to_string(index=False))

if __name__=='__main__':main()
