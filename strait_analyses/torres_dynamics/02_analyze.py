"""Calendar-preserving inference with missing raw wind dates kept as gaps."""
from config import *
from scipy.stats import pearsonr

def corr_rows(x,y):
    ok=np.isfinite(x)&np.isfinite(y);n=ok.sum(axis=1)
    xx=np.where(ok,x,0);yy=np.where(ok,y,0)
    xx=np.where(ok,xx-xx.sum(axis=1,keepdims=True)/n[:,None],0)
    yy=np.where(ok,yy-yy.sum(axis=1,keepdims=True)/n[:,None],0)
    return (xx*yy).sum(axis=1)/np.sqrt((xx*xx).sum(axis=1)*(yy*yy).sum(axis=1))
def bh(p):
    p=np.asarray(p);order=np.argsort(p);out=np.empty(len(p));out[order]=np.minimum(1,np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]);return out
def stats(x,y,indices):
    x=np.asarray(x);y=np.asarray(y);ok=np.isfinite(x)&np.isfinite(y);n=int(ok.sum());assert n>100
    r=float(pearsonr(x[ok],y[ok]).statistic);out={'n':n,'r':r}
    for block,ix in indices.items():
        rr=corr_rows(x[ix],y[ix]);assert np.isfinite(rr).all();out[f'ci{block}_low'],out[f'ci{block}_high']=np.quantile(rr,[.025,.975])
    shifts=np.arange(30,len(x)-29);ix=(np.arange(len(x))[None,:]-shifts[:,None])%len(x)
    null=corr_rows(x[ix],np.broadcast_to(y,x[ix].shape));out['circular_shift_p']=(1+np.count_nonzero(abs(null)>=abs(r)))/(1+len(null))
    return out
def indices(n,rng):
    return {b:((rng.integers(0,n,(2000,int(np.ceil(n/b))))[:,:,None]+np.arange(b))%n).reshape(2000,-1)[:,:n] for b in [30,90]}

def main():
    setup();raw=read(ROOT/'data/daily_raw.csv');a=read(ROOT/'data/daily_anomalies.csv');rng=np.random.default_rng(20261031);ix=indices(len(TEST),rng)
    designs=[('wind_pc',k,'Q_Sv') for k in WIND_PCS]+[('ssh_pc',k,'Q_Sv') for k in SSH_PCS]
    designs += [('physical_wind','westward_stress_'+k,'Q_Sv') for k in ['local','west','east','W6','W5']]
    designs += [('pressure_head',p+'_head_EW','Q_Sv') for p in ['glorys','aviso']]
    designs += [('regional_ssh',p+'_'+k,'Q_Sv') for p in ['glorys','aviso'] for k in ['R8','east','west']]
    designs += [('wind_pressure','westward_stress_'+k,p+'_head_EW') for k in ['local','west','east','W6'] for p in ['glorys','aviso']]
    rows=[];yearly=[]
    for family,xkey,ykey in designs:
        for lead in range(4):
            x=a.loc[TEST-pd.Timedelta(days=lead),xkey].to_numpy();y=a.loc[TEST,ykey].to_numpy()
            rows.append(dict(family=family,driver=xkey,response=ykey,lead_days=lead,**stats(x,y,ix)))
            for yr in [2022,2023,2024]:
                keep=(TEST.year==yr)&np.isfinite(x)&np.isfinite(y);yearly.append(dict(driver=xkey,response=ykey,lead_days=lead,year=yr,n=int(keep.sum()),r=pearsonr(x[keep],y[keep]).statistic))
    c=pd.DataFrame(rows)
    for family,ids in c.groupby('family').groups.items():c.loc[ids,'BH_q']=bh(c.loc[ids,'circular_shift_p'])
    c.to_csv(ROOT/'tables/correlations.csv',index=False);pd.DataFrame(yearly).to_csv(ROOT/'tables/yearly.csv',index=False)
    common=a.loc[TEST].dropna(subset=['westward_stress_local']);common_keys=['westward_stress_local','westward_stress_W6','glorys_head_EW','aviso_head_EW']
    pd.DataFrame([dict(driver=k,n=len(common),r=common[k].corr(common.Q_Sv)) for k in common_keys]).to_csv(ROOT/'tables/common_date_comparison.csv',index=False)
    maps=[]
    for pc,reg in [('taux_W6_pc1','westward_stress_W6'),('tauy_W6_pc2','northward_stress_W6'),('tauy_W6_pc1','northward_stress_W6'),('taux_W5_pc1','westward_stress_W5')]+[(pc,'glorys_R8') for pc in SSH_PCS]:
        maps.append(dict(pc=pc,physical=reg,r=pearsonr(a.loc[TEST,pc],a.loc[TEST,reg]).statistic))
    pd.DataFrame(maps).to_csv(ROOT/'tables/pc_mapping.csv',index=False)
    mom=pd.DataFrame(index=a.index);mom['Fmean']=(a.Fwind_west_Sv_day+a.Fwind_west_Sv_day.shift(1))/2;mom['dQ']=a.Q_Sv.diff();mom['Ftoday']=a.Fwind_west_Sv_day;mom['dQnext']=a.Q_Sv.shift(-1)-a.Q_Sv
    days=pd.date_range('2022-01-02','2024-12-14');mi=indices(len(days),rng);mr=[]
    for x,y in [('Fmean','dQ'),('Ftoday','dQnext')]:
        xx,yy=mom.loc[days,x].to_numpy(),mom.loc[days,y].to_numpy();keep=np.isfinite(xx)&np.isfinite(yy)
        mr.append(dict(driver=x,response=y,**stats(xx,yy,mi),wind_std=np.std(xx[keep],ddof=1),increment_std=np.std(yy[keep],ddof=1)))
    pd.DataFrame(mr).to_csv(ROOT/'tables/momentum.csv',index=False);mom.loc[days].to_csv(ROOT/'data/momentum.csv',index_label='date')
    e=pd.read_csv(EDGE);e=e[e.stable_selected.astype(str).str.lower().eq('true')].copy();assert len(e)==40
    e['family']=e.source_physical_group.map({'ssh_eof':'SSH','wind_stress':'Wind','sss_eof':'SSS','sst_eof':'SST'})
    e['region']=e.apply(lambda z:'W'+z.source.split('_W')[1].split('_')[0] if z.family=='Wind' else 'R'+z.source.split('cluster_')[1].split('_')[0],axis=1)
    reg=e.groupby(['family','region']).grad_norm_mean.sum().reset_index(name='gradient_sum');reg['share_percent']=reg.gradient_sum/e.grad_norm_mean.sum()*100;reg.to_csv(ROOT/'tables/model_regions.csv',index=False)
    feat=e.groupby(['family','source']).grad_norm_mean.sum().reset_index(name='gradient_sum');feat['share_percent']=feat.gradient_sum/e.grad_norm_mean.sum()*100;feat.sort_values('share_percent',ascending=False).to_csv(ROOT/'tables/model_features.csv',index=False)
    attr=pd.read_csv(PROJECT/'makassar_k90_20260918/results/figure3_data/dependency_pattern_summary.csv');attr=attr[attr.target.eq('torres')] if 'target' in attr else attr[attr.strait.eq('torres')];attr.to_csv(ROOT/'tables/model_attribution.csv',index=False)
    for fam,v in e.groupby('family').grad_norm_mean.sum().items():assert np.isclose(v/e.grad_norm_mean.sum(),attr[(attr.dimension=='source_family')&(attr.category==fam)].iloc[0].retained_gradient_mass_share)
    l=np.load(ROOT.parent/'lombok_timor_dynamics/timor_revised/data/eof_loadings_one_training_sd_cm.npz');np.savez_compressed(ROOT/'data/ssh_loadings.npz',**{k:l[k] for k in ['lat','lon','labels','cluster_8_pc1','cluster_8_pc2']})
    raw.loc[TEST,['Q_Sv']].agg(['mean','std','min','max']).to_csv(ROOT/'tables/transport_summary.csv')
    # Source SSH difference and target checks independent of table builder.
    for p in ['glorys','aviso']:assert np.allclose(raw[p+'_head_EW'],raw[p+'_east']-raw[p+'_west'])
    save_json(ROOT/'qa/analysis.json',dict(status='passed',rows=len(c),test_days=len(TEST),CI='2000 paired calendar blocks,30/90days; missing wind remains gaps',p='two-sided circular shift excluding +/-29days; pairwise finite dates',q='BH within predetermined diagnostic groups',model_top_k=50,retained_connections=len(e),source_sha256=sha(ROOT/'data/daily_raw.csv')))
    print(c[(c.lead_days==0)&(c.response=='Q_Sv')][['driver','n','r','ci30_low','ci30_high','BH_q']].to_string(index=False));print(pd.DataFrame(mr).to_string(index=False));print(reg.to_string(index=False));print(pd.DataFrame(maps).to_string(index=False))

if __name__=='__main__':main()
