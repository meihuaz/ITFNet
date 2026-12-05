"""Matched-area pressure/Coriolis balance; no fitted rotation or time shift."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data';OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
AX=ROOT.parent/'axis_pressure_20261111'
L=['0_100','100_300','300_500','500_1000','1000_1500','1500_2000','2000_bottom','full']

def anomalies(raw):
 keys=pd.date_range('2001-01-01','2001-12-31').strftime('%m-%d')
 cl=raw.loc['1993':'2019'].groupby(raw.loc['1993':'2019'].index.strftime('%m-%d')).mean().reindex(keys)
 cl[:]=uniform_filter1d(cl.to_numpy(),31,axis=0,mode='wrap')
 cl.loc['02-29']=(cl.loc['02-28']+cl.loc['03-01'])/2
 return raw-cl.loc[raw.index.strftime('%m-%d')].to_numpy()

def r(x,y):return float(np.corrcoef(x,y)[0,1])

def main():
 c=pd.read_csv(DATA/'coriolis_raw.csv',index_col=0,parse_dates=True)
 p=pd.read_csv(AX/'data/timor_raw.csv',index_col=0,parse_dates=True)
 assert c.index.equals(p.index) and len(c)==11672
 assert np.isfinite(c.to_numpy()).all()
 error=max(float((c['Qnormal_'+l]-p['Qnormal_'+l]).abs().max()) for l in L)
 assert error<1e-9,error
 for prefix in ['C_along_','C_along_to_normal_','C_cross_to_normal_','C_normal_','Q_axis_','Q_left_','Qnormal_']:
  assert np.allclose(sum(c[prefix+l] for l in L[:-1]),c[prefix+'full'],atol=1e-8)
 ca=anomalies(c);pa=anomalies(p)
 original=pd.read_csv(AX/'data/timor_anomalies.csv',index_col=0,parse_dates=True)
 assert np.allclose(pa['F_along_total_full'],original['F_along_total_full'],atol=1e-8)
 ca.to_csv(OUT/'coriolis_anomalies.csv',index_label='date')
 cover=pd.read_csv(AX/'data/timor_coverage.csv').set_index('layer')
 rows=[];series={};annual=[]
 for l in L:
  configurations={
   'along_momentum':(pa['F_along_total_'+l],ca['C_along_'+l],ca['Q_axis_'+l]),
   'ppt_along_projected_vs_normal':(pa['F_along_to_normal_total_'+l],ca['C_along_to_normal_'+l],ca['Qnormal_'+l]),
   'full_normal_momentum':(pa['F_along_to_normal_total_'+l]+pa['F_cross_to_normal_total_'+l],ca['C_normal_'+l],ca['Qnormal_'+l])}
  for kind,(pp,cc,q) in configurations.items():
   d=pd.DataFrame({'P':(pp+pp.shift())/2,'C':(cc+cc.shift())/2,'dQ':q.diff()}).loc['2022-01-01':'2024-12-15']
   assert len(d)==1080 and np.isfinite(d.to_numpy()).all()
   def stat(z):
    p1,c1,dq=z.P.to_numpy(),z.C.to_numpy(),z.dQ.to_numpy();s=p1+c1
    return {'r_P_C':r(p1,c1),'std_P':float(p1.std(ddof=1)),'std_C':float(c1.std(ddof=1)),
     'std_PplusC':float(s.std(ddof=1)),'std_dQ':float(dq.std(ddof=1)),
     'std_C_over_P':float(c1.std()/p1.std()),'std_sum_over_P':float(s.std()/p1.std()),
     'variance_cancellation_index':float(1-s.var()/(p1.var()+c1.var())),
     'opposite_sign_fraction':float(np.mean(p1*c1<0)),
     'r_P_dQ':r(p1,dq),'r_PplusC_dQ':r(s,dq),'r_C_dQ':r(c1,dq),
     'rmse_P_vs_dQ':float(np.sqrt(np.mean((p1-dq)**2))),
     'rmse_PplusC_vs_dQ':float(np.sqrt(np.mean((s-dq)**2))),
     'std_remaining_budget':float((dq-s).std(ddof=1))}
   rows.append({'layer':l,'comparison':kind,'coverage':float(cover.loc[l,'coverage']),**stat(d)})
   for yr in [2022,2023,2024]:annual.append({'layer':l,'comparison':kind,'year':yr,**stat(d.loc[str(yr)])})
   for col in d:series[kind+'__'+l+'__'+col]=d[col]
 result=pd.DataFrame(rows);result.to_csv(OUT/'balance_metrics.csv',index=False)
 pd.DataFrame(annual).to_csv(OUT/'annual_balance_metrics.csv',index=False)
 pd.DataFrame(series).to_csv(OUT/'paired_daily_series.csv',index_label='date')
 # Six previously specified geometric axes; no correlation-selected direction.
 axis=json.loads((AX/'axes.json').read_text())['timor'];ex,ey=axis['axis_east_north']
 area=float(cover.loc['full','area_m2']);scale=-area/1025*86400/1e6
 pe=pa['G_east_total_full']*scale;pn=pa['G_north_total_full']*scale
 ce=-ca['C_normal_full'];cnorth=(ca['C_along_full']-ex*ce)/ey
 qe=-ca['Qnormal_full'];qn=(ca['Q_axis_full']-ex*qe)/ey
 sens=[]
 for ar in pd.read_csv(AX/'axis_sensitivity.csv').query("strait == 'timor'").itertuples():
  theta=np.deg2rad(ar.angle_ccw_from_east_deg);xx,yy=np.cos(theta),np.sin(theta)
  pp=(xx*pe+yy*pn)*(-xx);cc=(xx*ce+yy*cnorth)*(-xx)
  z=pd.DataFrame({'P':(pp+pp.shift())/2,'C':(cc+cc.shift())/2,'dQ':ca['Qnormal_full'].diff()}).loc['2022-01-01':'2024-12-15']
  sens.append({'extent_deg':ar.extent_deg,'depth_weight_power':ar.depth_weight_power,'angle_ccw_from_east':ar.angle_ccw_from_east_deg,**stat(z)})
 pd.DataFrame(sens).to_csv(OUT/'axis_sensitivity_full_depth.csv',index=False)
 # Joint within-year moving-block bootstrap for full-depth correlations and cancellation.
 selected=pd.DataFrame(series);rng=np.random.default_rng(20261115);boot=[]
 for b in range(1999):
  ix=[]
  for yr in [2022,2023,2024]:
   orig=np.flatnonzero(selected.index.year==yr);n=len(orig);starts=rng.integers(0,n,size=int(np.ceil(n/30)))
   ix.extend(orig[((starts[:,None]+np.arange(30))%n).ravel()[:n]])
  z=selected.iloc[ix]
  for kind in ['along_momentum','ppt_along_projected_vs_normal','full_normal_momentum']:
   pp=z[kind+'__full__P'].to_numpy();cc=z[kind+'__full__C'].to_numpy();dq=z[kind+'__full__dQ'].to_numpy()
   boot.append({'comparison':kind,'r_P_C':r(pp,cc),'std_C_over_P':cc.std()/pp.std(),'std_sum_over_P':(pp+cc).std()/pp.std(),'r_PplusC_dQ':r(pp+cc,dq),'delta_r_vs_P':r(pp+cc,dq)-r(pp,dq)})
 ci=pd.DataFrame(boot).groupby('comparison').quantile([.025,.975]);ci.to_csv(OUT/'full_depth_block_bootstrap_95ci.csv')
 qa={'status':'passed','source_Q_reproduction_max_error_Sv':error,'main_period':['2022-01-01','2024-12-15'],
  'climatology':'1993-2019 calendar-day, circular 31-day smoothing; daily anomalies unfiltered',
  'units':'P and C in Sv/day; dQ over one day in Sv, numerically equivalent to Sv/day tendency',
  'Coriolis_rhs':'(f*v,-f*u); f signed by latitude; C_along=f*u_left',
  'pairing':'two-day mean pressure and Coriolis, yesterday-to-today increment',
  'scope':'fixed original section, common valid pressure stencil; axis-component momentum versus original section-normal momentum reported separately',
  'bootstrap':'1999 joint within-year moving circular blocks of 30 days; confidence intervals, not null hypothesis tests',
  'not_closed_budget':'Advection, wind stress, friction, mixing and other terms remain in the residual.'}
 (OUT/'qa.json').write_text(json.dumps(qa,indent=2))
 print(result[['layer','comparison','r_P_C','std_C_over_P','std_sum_over_P','r_P_dQ','r_PplusC_dQ']].round(4).to_string(index=False))

if __name__=='__main__':main()
