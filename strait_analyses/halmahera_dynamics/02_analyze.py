"""Fixed lag design, paired block intervals, shift tests and model summaries."""
from config import *
from scipy.stats import pearsonr
import importlib.util

def main():
    setup();assert json.loads((ROOT/'qa/extraction.json').read_text())['status']=='passed'
    a=read(ROOT/'data/daily_anomalies.csv');raw=read(ROOT/'data/daily_raw.csv')
    # Reuse the independently checked statistics implementation from Timor.
    p=ROOT.parent/'lombok_timor_dynamics/timor_r1_r2/01_compute.py'
    spec=importlib.util.spec_from_file_location('checked_statistics',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    rng=np.random.default_rng(20261029);n=len(TEST);reps=2000;ix={}
    for block in [30,90]:
        starts=rng.integers(0,n,size=(reps,int(np.ceil(n/block))))
        ix[block]=((starts[:,:,None]+np.arange(block))%n).reshape(reps,-1)[:,:n]
    designs=[('ssh_pc',k,'Q_Sv') for k in SSH_PCS]+[('wind_pc',k,'Q_Sv') for k in WIND_PCS]
    designs += [('physical_ssh',f'{prod}_head_{direction}','Q_Sv') for prod in ['glorys','aviso'] for direction in ['SN','EW']]
    designs += [('region_ssh',f'{prod}_R{k}','Q_Sv') for prod in ['glorys','aviso'] for k in [1,8]]
    designs += [('physical_wind',k,'Q_Sv') for k in ['tauy_local','taux_local','taux_W3','tauy_W3','taux_W6']]
    rows=[];yr=[];aligned=pd.DataFrame({'date':TEST,'Q_anomaly_Sv':a.loc[TEST,'Q_Sv'].values})
    for family,key,response in designs:
        for lead in range(4):
            x=a.loc[TEST-pd.Timedelta(days=lead),key].values;y=a.loc[TEST,response].values
            row={'family':family,'driver':key,'response':response,'lead_days':lead,**m.stats(x,y,ix)};rows.append(row)
            aligned[f'{key}_lead{lead}']=x
            for year in [2022,2023,2024]:
                keep=TEST.year==year;yr.append(dict(driver=key,lead_days=lead,year=year,n=int(keep.sum()),r=pearsonr(x[keep],y[keep]).statistic))
    c=pd.DataFrame(rows)
    # Family here denotes an a priori analysis group, not a predictor family.
    for group,ids in c.groupby('family').groups.items():c.loc[ids,'shift_BH_q']=m.bh(c.loc[ids,'circular_shift_p'])
    c.to_csv(ROOT/'tables/correlations.csv',index=False)
    pd.DataFrame(yr).to_csv(ROOT/'tables/yearly_correlations.csv',index=False)
    aligned.to_csv(ROOT/'data/aligned_pairs.csv',index=False)
    mappings=[]
    for pc,physical in [(k,'glorys_R'+k.split('cluster_')[1].split('_')[0]) for k in SSH_PCS]+[('taux_W3_pc1','taux_W3'),('taux_W6_pc1','taux_W6'),('tauy_W3_pc2','tauy_W3')]:
        mappings.append(dict(pc=pc,physical=physical,n=n,r=pearsonr(a.loc[TEST,pc],a.loc[TEST,physical]).statistic))
    pd.DataFrame(mappings).to_csv(ROOT/'tables/pc_physical_mapping.csv',index=False)
    # Direct southward wind contribution to the depth-integrated transport tendency.
    mom=pd.DataFrame(index=a.index)
    mom['F_mean']=(a.Fwind_Sv_day+a.Fwind_Sv_day.shift(1))/2
    mom['dQ']=a.Q_Sv.diff();mom['F_today']=a.Fwind_Sv_day
    mom['dQ_next']=a.Q_Sv.shift(-1)-a.Q_Sv
    dates=pd.date_range('2022-01-02','2024-12-14');nm=len(dates)
    im={b:((rng.integers(0,nm,(reps,int(np.ceil(nm/b))))[:,:,None]+np.arange(b))%nm).reshape(reps,-1)[:,:nm] for b in [30,90]}
    mr=[]
    for x,y in [('F_mean','dQ'),('F_today','dQ_next')]:
        xx,yy=mom.loc[dates,x].values,mom.loc[dates,y].values
        mr.append(dict(driver=x,response=y,start=str(dates[0].date()),end=str(dates[-1].date()),**m.stats(xx,yy,im),driver_std=xx.std(ddof=1),response_std=yy.std(ddof=1),residual_std=(yy-xx).std(ddof=1)))
    mom.loc[dates].to_csv(ROOT/'data/momentum_pairs.csv',index_label='date')
    pd.DataFrame(mr).to_csv(ROOT/'tables/momentum.csv',index=False)
    e=pd.read_csv(EDGE);e=e[e.stable_selected.astype(str).str.lower().eq('true')].copy()
    assert len(e)==33 and e.target.eq('halmahera').all()
    e['family']=e.source_physical_group.map({'ssh_eof':'SSH','wind_stress':'Wind','sss_eof':'SSS','sst_eof':'SST'})
    assert e.family.notna().all() and e.grad_norm_mean.ge(0).all()
    e['region']=e.apply(lambda z:('W'+z.source.split('_W')[1].split('_')[0]) if z.family=='Wind' else ('R'+z.source.split('cluster_')[1].split('_')[0]),axis=1)
    total=e.grad_norm_mean.sum()
    reg=e.groupby(['family','region']).grad_norm_mean.sum().reset_index(name='gradient_sum');reg['share_percent']=reg.gradient_sum/total*100
    reg.to_csv(ROOT/'tables/model_regions.csv',index=False)
    features=e.groupby(['family','source']).grad_norm_mean.sum().reset_index(name='gradient_sum');features['share_percent']=features.gradient_sum/total*100
    features.sort_values('gradient_sum',ascending=False).to_csv(ROOT/'tables/model_features.csv',index=False)
    summarypath=PROJECT/'makassar_k90_20260918/results/figure3_data/dependency_pattern_summary.csv'
    summary=pd.read_csv(summarypath);summary=summary[summary.target.eq('halmahera')] if 'target' in summary else summary[summary.strait.eq('halmahera')]
    summary.to_csv(ROOT/'tables/model_attribution.csv',index=False)
    families=e.groupby('family').grad_norm_mean.sum()/total
    for f,v in families.items():
        z=summary[(summary.dimension=='source_family')&(summary.category==f)].iloc[0]
        assert np.isclose(v,z.retained_gradient_mass_share)
    # Reuse model-wide (not target-specific) EOF basis, originally fit on training years.
    loadpath=ROOT.parent/'lombok_timor_dynamics/timor_revised/data/eof_loadings_one_training_sd_cm.npz'
    l=np.load(loadpath);out={k:l[k] for k in ['lat','lon','labels']+[pc.removeprefix('ssh_') for pc in SSH_PCS]}
    assert np.array_equal(out['labels'],np.load(LABEL))
    np.savez_compressed(ROOT/'data/ssh_loadings_cm_per_training_sd.npz',**out)
    ls=[]
    for pc in [k.removeprefix('ssh_') for k in SSH_PCS]:
        field=l[pc];v=field[np.isfinite(field)];r=int(pc.split('_')[1]);mask=l['labels']==r
        assert field.shape==mask.shape and not np.isfinite(field[~mask]).any()
        ls.append(dict(pc=pc,min_cm=v.min(),max_cm=v.max(),positive_fraction=float((v>0).mean()),negative_fraction=float((v<0).mean())))
    pd.DataFrame(ls).to_csv(ROOT/'tables/loading_summary.csv',index=False)
    summary_stats=raw.loc[TEST,['Q_Sv']].agg(['mean','std','min','max']);summary_stats.to_csv(ROOT/'tables/raw_transport_summary.csv')
    checks=[]
    for row in c.itertuples():
        x=a.loc[TEST-pd.Timedelta(days=row.lead_days),row.driver].values;y=a.loc[TEST,row.response].values
        assert np.isclose(np.corrcoef(x,y)[0,1],row.r,atol=1e-12)
        checks.append(True)
    for prod in ['glorys','aviso']:
        assert np.isclose(np.corrcoef(a.loc[TEST,prod+'_head_SN'],a.loc[TEST,'Q_Sv'])[0,1],np.corrcoef(a.loc[TEST,prod+'_accel_north'],a.loc[TEST,'Q_Sv'])[0,1])
    save_json(ROOT/'qa/analysis.json',{'status':'passed','n':n,'start':str(TEST[0].date()),'end':str(TEST[-1].date()),'r_crosschecks':len(checks),'bootstrap_reps':reps,'bootstrap_blocks':[30,90],
        'hypothesis_tests':'two-sided circular shifts, exclusion of shifts within29days ofzero; BHwithin predeclared analysis groups',
        'p_interpretation':'Approximate serial-dependence-preserving test under stationarity; CI and shift test use different null constructions.',
        'basis_source':str(loadpath),'basis_sha256':sha(loadpath),'basis_QA':str(loadpath.parent.parent/'qa/loadings.json'),
        'model_summary_sha256':sha(summarypath),'model_retained_edges':len(e),'model_top_k':40,'retained_gradient_sum':float(total)})
    print(c[c.lead_days==0][['driver','r','ci30_low','ci30_high','shift_BH_q']].to_string(index=False))
    print(pd.DataFrame(mr).to_string(index=False));print(pd.DataFrame(mappings).to_string(index=False));print(pd.DataFrame(ls).to_string(index=False))

if __name__=='__main__':main()
