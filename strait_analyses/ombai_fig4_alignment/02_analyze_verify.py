"""Reconcile Fig.4 shares and compute the corresponding regional diagnostics."""
from pathlib import Path
import sys,importlib.util,json,re
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
ROOT=Path(__file__).resolve().parent;PROJECT=next(p for p in Path(__file__).resolve().parents if (p/'dataset').is_dir())
sys.path.insert(0,str(PROJECT/'ombai_banda_indian_ssh'))
spec=importlib.util.spec_from_file_location('stats_basin',PROJECT/'ombai_banda_indian_ssh/02_analyze.py');st=importlib.util.module_from_spec(spec);spec.loader.exec_module(st)

def main():
    raw=pd.read_csv(ROOT/'data/daily_raw.csv',index_col=0,parse_dates=True);a=pd.read_csv(ROOT/'data/daily_anomalies.csv',index_col=0,parse_dates=True)
    rows=[];annual=[];maps=[];checks=0
    for p in ['glorys','aviso']:
        for region in ['R1','R2','R7','R8','R7_minus_R8']:
            key=p+'_'+region
            for k in range(4):
                z=pd.DataFrame({'x':a[key].shift(k),'y':a.Q_Sv}).loc['2022':];assert len(z)==1080 and z.notna().all().all()
                row={'product':p,'indicator':region,'lead_days':k,'n':len(z),'r':st.corr(z.x,z.y)}
                for b in [30,90]:row[f'ci{b}_low'],row[f'ci{b}_high']=st.ci(z.x,z.y,b)
                row['circular_shift_p']=st.shift_p(z.x,z.y);rows.append(row)
                xx=a.loc[z.index-pd.Timedelta(days=k),key];assert abs(pearsonr(xx,z.y).statistic-row['r'])<1e-12;checks+=1
                for year in [2022,2023,2024]:
                    y=z.loc[str(year)];annual.append({'product':p,'indicator':region,'lead_days':k,'year':year,'n':len(y),'r':st.corr(y.x,y.y)})
    tab=pd.DataFrame(rows);tab['BH_q']=st.bh(tab.circular_shift_p);tab.to_csv(ROOT/'tables/region_transport_correlations.csv',index=False)
    pd.DataFrame(annual).to_csv(ROOT/'tables/yearly_correlations.csv',index=False)
    for pc in [c for c in raw if c.startswith('ssh_cluster')]:
        for kind,series in [('original_input',raw[pc]),('daily_anomaly',a[pc])]:
            for key in ['glorys_R1','glorys_R2','glorys_R7','glorys_R8','glorys_R7_minus_R8','Q_Sv']:
                z=pd.DataFrame({'x':series,'y':a[key]}).loc['2022':];r=st.corr(z.x,z.y)
                assert abs(pearsonr(z.x,z.y).statistic-r)<1e-12;checks+=1
                maps.append({'source':pc,'PC_definition':kind,'response':key,'n':len(z),'r':r})
    pd.DataFrame(maps).to_csv(ROOT/'tables/PC_region_mapping.csv',index=False)
    attr=pd.read_csv(ROOT/'tables/fig4_region_shares.csv');positive=attr.delta_mae_mean.clip(lower=0)
    assert np.allclose(attr.normalized_contribution_percent,100*positive/positive.sum(),atol=1e-10)
    original=pd.read_csv(PROJECT/'analysis-output/representative_straits_region_ablation/region_ablation_summary.csv').query("target=='ombai'")
    pd.testing.assert_frame_equal(attr.reset_index(drop=True),original.reset_index(drop=True),check_dtype=False,atol=1e-12,rtol=1e-12)
    seeds=pd.read_csv(PROJECT/'analysis-output/representative_straits_region_ablation/region_ablation_per_seed.csv').query("target=='ombai'")
    for _,row in attr.iterrows():
        z=seeds[(seeds.source_group==row.source_group)&(seeds.region==row.region)]
        assert z.seed.nunique()==5 and len(z)==5
        assert np.allclose(z.ablated_mae-z.full_mae,z.delta_mae,atol=1e-12)
        assert abs(z.delta_mae.mean()-row.delta_mae_mean)<1e-12
    family=attr.groupby('source_group').normalized_contribution_percent.sum();family.to_csv(ROOT/'tables/fig4_family_sums.csv')
    # Independent climatology formula and source transport sign.
    cal=pd.date_range('2001-01-01','2001-12-31').strftime('%m-%d');train=raw.loc[:'2019'];c=train.groupby(train.index.strftime('%m-%d')).mean().reindex(cal)
    c[:]=sum(np.roll(c.to_numpy(),k,axis=0) for k in range(-15,16))/31;c.loc['02-29']=(c.loc['02-28']+c.loc['03-01'])/2
    assert np.allclose(raw.to_numpy()-c.loc[raw.index.strftime('%m-%d')].to_numpy(),a.to_numpy(),atol=1e-12)
    q=pd.concat([pd.read_csv(PROJECT/'dataset/transport'/n,parse_dates=['time']).set_index('time').ombai for n in ['train_timeseries_all_depth.csv','validation_timeseries_all_depth.csv','test_timeseries_all_depth_common_dates_2022-2024-12-15.csv']])
    assert q.index.equals(raw.index) and np.allclose(raw.Q_Sv,-q)
    for p in ['glorys','aviso']:assert np.allclose(a[p+'_R7_minus_R8'],a[p+'_R7']-a[p+'_R8'],atol=1e-12)
    state=[]
    for p in ['glorys','aviso']:
        z=a.loc['2022':];state.append({'product':p,'R7_R8_r':st.corr(z[p+'_R7'],z[p+'_R8']),'R7_std_m':z[p+'_R7'].std(),'R8_std_m':z[p+'_R8'].std(),'difference_std_m':z[p+'_R7_minus_R8'].std()})
    pd.DataFrame(state).to_csv(ROOT/'tables/regional_covariation.csv',index=False)
    g=np.load(PROJECT/'ombai_dynamics/data/grid_masks.npz');labels=np.load(PROJECT/'dataset/EOF/ssh_glorys/features/region_label_map.npy')
    slat,slon=g['lat'],g['lon'];alat,alon=g['aviso_lat'],g['aviso_lon'];yi=abs(slat[:,None]-alat[None,:]).argmin(axis=0);xi=abs(slon[:,None]-alon[None,:]).argmin(axis=0)
    base=st.base if hasattr(st,'base') else None
    ssh=Path('E:/Data/ITF/SSH/SSH_glory_cropped_100E-140E_15S-10N');avdir=Path('D:/Data/SSH_AVISO/itf_aviso_0125deg/cropped')
    files={re.search(r'mean_(\d{8})',p.name)[1]:p for p in ssh.glob('mercator*.npy')};av=np.load(avdir/'sla.npy',mmap_mode='r');ad=pd.DatetimeIndex(np.load(avdir/'dates.npy'));sourcechecks=[]
    for date in pd.to_datetime(['1993-01-01','2000-02-29','2019-12-31','2022-01-01','2024-12-15']):
        for p in ['glorys','aviso']:
            la,lm,wet=(slat,labels,g['wet']) if p=='glorys' else (alat,labels[np.ix_(yi,xi)],g['aviso_wet'])
            f=np.load(files[f'{date:%Y%m%d}']).squeeze() if p=='glorys' else av[ad.get_loc(date)].squeeze()
            for reg in [1,2,7,8]:
                mask=(lm==reg)&wet&np.isfinite(f);w=np.broadcast_to(np.cos(np.deg2rad(la[:,None])),f.shape).astype(float)
                val=np.sum(np.where(mask,f,0)*w)/w[mask].sum();err=val-raw.loc[date,f'{p}_R{reg}'];assert abs(err)<1e-12
                sourcechecks.append({'date':str(date.date()),'product':p,'region':reg,'error':err})
    pd.DataFrame(sourcechecks).to_csv(ROOT/'qa/independent_source_checks.csv',index=False)
    (ROOT/'qa/verification.json').write_text(json.dumps({'status':'passed','independent_Pearson_checks':checks,'regional_share_reconciliation':'passed','five_seed_deltas':'passed','independent_source_field_checks':len(sourcechecks),'Fig4_current_and_original_source_match':'passed','independent_climatology':'passed','original_transport_sign':'passed','dates':len(raw),'main_tests':40,'test_dates':1080,'bootstrap_replicates':2000,'bootstrap_blocks':[30,90],'source_membership':str(ROOT/'tables/basin_box_membership.csv')},indent=2),encoding='utf-8')
    print(tab.to_string(index=False));print('\nFig4 family sums:',family.to_string());print('\nPCs:',pd.DataFrame(maps).query("PC_definition=='original_input'").to_string(index=False));print('\nAnnual',pd.DataFrame(annual).query('lead_days==0').to_string(index=False))
if __name__=='__main__':main()
