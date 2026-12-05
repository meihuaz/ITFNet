"""R1 minus R2 regional sea-level head versus native-depth Maluku transport."""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import importlib.util,json,hashlib
import numpy as np,pandas as pd
from scipy.stats import pearsonr,false_discovery_control
P=Path(__file__).resolve().parent;B=P.parent
def mod(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
m=mod('head12_stats',B/'layer_ssh_analysis_20261103/01_compute.py');m.YEARS[:]=[2022,2023,2024];m.REPS=9999
f=mod('head12_batch',B/'R1_R2_followup_20261104/01_compute.py');f.m.YEARS[:]=m.YEARS;f.m.REPS=m.REPS
for s in ['data','tables','qa']:(P/s).mkdir(parents=True,exist_ok=True)
L=['0_100','100_300','300_500','500_1000','1000_1500','1500_2000','2000_bottom','0_300','0_500','full']
def main():
 sp=B/'data/daily_raw.csv';qp=B/'pressure_gradient_20261104/data/raw_indices.csv';raw=m.read(sp);qr=m.read(qp)
 xr=pd.DataFrame({p+'_R1_minus_R2':raw[p+'_R1']-raw[p+'_R2'] for p in ['glorys','aviso']});x=m.anomaly(xr)
 q=pd.DataFrame({l:qr['Q_original_'+l] for l in L if l!='0_300'});q['0_300']=q['0_100']+q['100_300'];q=q[L];y=m.anomaly(q)
 assert x.index.equals(y.index) and len(x)==11672 and np.isfinite(x).all().all() and np.isfinite(y).all().all()
 assert np.allclose(q[L[:7]].sum(axis=1),q['full'],atol=1e-9)
 for p in ['glorys','aviso']:
  check=m.anomaly(raw[[p+'_R1',p+'_R2']]);assert np.allclose(check.iloc[:,0]-check.iloc[:,1],x[p+'_R1_minus_R2'],atol=1e-12)
 out=x.join(y.add_prefix('Q_'))
 for col in x:out[col+'_surface_pressure_head_Pa']=x[col]*1025*9.81
 out.to_csv(P/'data/anomalies.csv',index_label='date');rows=[];fixed=[];curves=[]
 for driver in x:
  null=f.multi_null(x[driver],y);assert np.allclose(null[:,:,-1],m.shift_null(x[driver],y['full']),atol=1e-11)
  for j,l in enumerate(L):
   rr=m.curve(x[driver],y[l]);i=int(abs(rr).argmax());k=int(m.LAGS[i]);nn=null[:,:,j]
   row={'driver':driver,'layer':l,'r0':rr[30],'p0':(1+(abs(nn[:,30])>=abs(rr[30])).sum())/10000,'peak_lag':k,'peak_r':rr[i],'p_peak':(1+(abs(nn).max(axis=1)>=abs(rr[i])).sum())/10000,'peak_at_boundary':abs(k)==30,'r0_year_centered':m.r(*m.joined(x[driver],y[l],0,center=True))}
   for yr in range(2020,2025):
    row[f'r0_{yr}']=m.r(*m.joined(x[driver],y[l],0,[yr]));row[f'rpeak_{yr}']=m.r(*m.joined(x[driver],y[l],k,[yr]))
   row['same_sign_5y_0']=all(np.sign(row[f'r0_{yr}'])==np.sign(row['r0']) for yr in range(2020,2025));row['same_sign_5y_peak']=all(np.sign(row[f'rpeak_{yr}'])==np.sign(row['peak_r']) for yr in range(2020,2025))
   assert abs(pearsonr(x.loc['2022':,driver],y.loc['2022':,l]).statistic-row['r0'])<1e-12
   pairs=pd.concat([pd.concat([x.loc[str(yr),driver].rename('x'),y.loc[str(yr),l].shift(-k).rename('y')],axis=1).dropna() for yr in m.YEARS]);assert abs(pearsonr(pairs.x,pairs.y).statistic-row['peak_r'])<1e-12
   lo,hi=m.boot(x[driver],y[l],0,90);row['r0_ci90block_low']=lo;row['r0_ci90block_high']=hi;rows.append(row)
   for lag,rv in zip(m.LAGS,rr):curves.append({'driver':driver,'layer':l,'lag':int(lag),'r':rv})
   for lag in [0,1,2,3,7,14,21,30]:
    fr={'driver':driver,'layer':l,'lag':lag,'r':rr[lag+30],'p':(1+(abs(nn[:,lag+30])>=abs(rr[lag+30])).sum())/10000}
    for yr in range(2020,2025):fr[f'r_{yr}']=m.r(*m.joined(x[driver],y[l],lag,[yr]))
    fixed.append(fr)
  print(driver,'complete',flush=True)
 d=pd.DataFrame(rows);d['q0_20']=false_discovery_control(d.p0.to_numpy());d['q_peak_20']=false_discovery_control(d.p_peak.to_numpy())
 prev=pd.read_csv(B/'regional_mean_layers_20261105/tables/all_results.csv');d['q0_combined80']=false_discovery_control(np.r_[prev.p0,d.p0])[-20:];d['q_peak_combined80']=false_discovery_control(np.r_[prev.peak_p_search,d.p_peak])[-20:]
 r7=pd.read_csv(B/'r1_minus_r7_layers_20261106/tables/results.csv')
 d['q0_combined100']=false_discovery_control(np.r_[prev.p0,r7.p0,d.p0])[-20:];d['q_peak_combined100']=false_discovery_control(np.r_[prev.peak_p_search,r7.p_peak,d.p_peak])[-20:]
 d.to_csv(P/'tables/results.csv',index=False);ff=pd.DataFrame(fixed);ff['q_fixed160']=false_discovery_control(ff.p.to_numpy());ff.to_csv(P/'tables/fixed_lags.csv',index=False);pd.DataFrame(curves).to_csv(P/'tables/lag_curves.csv',index=False)
 for metric in ['r0','q0_20','peak_lag','peak_r','q_peak_20']:d.pivot(index='layer',columns='driver',values=metric).reindex(L).to_csv(P/f'tables/{metric}.csv')
 (P/'qa/protocol.json').write_text(json.dumps({'period':['2022-01-01','2024-12-15'],'n_days':1080,'head':'coslatitude area mean SSH(R1)-SSH(R2), AVISO is SLA; no EOF PC','pressure_proxy':'rho0*g*head, Pa; same correlation as head; NOT local full-depth pressure gradient','Q':'GLORYS native-depth layer integration; northward positive; original full-section domain','climatology':'1993-2019 calendar days with31day smoothing of climatology only','null':'9999 independent within-year circular shifts preserving serial dependence;61lag max correction for peaks','BH':'20 requested tests plus80 pooled sensitivity including preceding60 regional-mean tests; fixed160 separately','lag':'positive SSH leads, negative SSH lags; pairs within year','CI':'2000 paired90day block bootstrap, pointwise and not adjusted for multiple comparison','annual':'2020-2024 fixed pooled peak lag','checks':'layer sum, anomaly linearity, scipy Pearson40checks, scalar null2checks','source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [sp,qp]}},indent=2),encoding='utf-8')
 print(d.round(4).to_string(index=False))
if __name__=='__main__':main()
