"""Uniform anomalies, lags, serial-preserving tests and axis sensitivity for eight straits."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,pandas as pd,json,argparse
from scipy.stats import pearsonr,false_discovery_control
from scipy.signal import detrend
from scipy.ndimage import uniform_filter1d
P=Path(__file__).resolve().parent;D=P/'data';AXES=json.loads((P/'axes.json').read_text());ORDER=['java','makassar','maluku','halmahera','torres','timor','ombai','lombok']
YEARS=[2022,2023,2024];LAGS=np.arange(-30,31);REPS=1999
def pair(x,y,k):return (x[:-k],y[k:]) if k>0 else (x[-k:],y[:k]) if k<0 else (x,y)
def join(x,y,k,years=YEARS):
 pairs=[pair(x.loc[str(t)].values,y.loc[str(t)].values,k) for t in years];return tuple(np.concatenate([p[j] for p in pairs]) for j in [0,1])
def rr(x,y):return float(np.corrcoef(x,y)[0,1])
def curve(x,y):return np.array([rr(*join(x,y,int(k))) for k in LAGS])
def null(x,y):
 rng=np.random.default_rng(20261111);sums=[]
 for yr in YEARS:
  xx=x.loc[str(yr)].values;yy=y.loc[str(yr)].values;n=len(xx);off=np.arange(60,n-59);sel=rng.integers(len(off),size=REPS);rolled=xx[(np.arange(n)[None,:]-off[:,None])%n];out=[]
  for k in LAGS:
   ix,iy=pair(np.arange(n),np.arange(n),int(k));u=rolled[:,ix];v=yy[iy];out.append((len(iy),u.sum(1)[sel],(u*u).sum(1)[sel],v.sum(),v@v,(u@v)[sel]))
  sums.append(out)
 out=[]
 for i in range(len(LAGS)):
  n,sx,sxx,sy,syy,sxy=[sum(sums[j][i][v] for j in range(3)) for v in range(6)];out.append((sxy-sx*sy/n)/np.sqrt((sxx-sx*sx/n)*(syy-sy*sy/n)))
 return np.asarray(out).T
def anomaly(raw):
 valid=raw.columns[raw.notna().all()];d=raw[valid];ref=d.loc['1993':'2019'];keys=pd.date_range('2001-01-01','2001-12-31').strftime('%m-%d');cl=ref.groupby(ref.index.strftime('%m-%d')).mean().reindex(keys);assert np.isfinite(cl).all().all();cl[:]=uniform_filter1d(cl.values,31,axis=0,mode='wrap');cl.loc['02-29']=(cl.loc['02-28']+cl.loc['03-01'])/2;return d-cl.loc[d.index.strftime('%m-%d')].values
def compute(name):
 raw=pd.read_csv(D/f'{name}_raw.csv',index_col=0,parse_dates=True);assert raw.index.is_unique and raw.index.is_monotonic_increasing and len(raw)==11672
 assert (raw.notna().sum().isin([0,len(raw)])).all()
 a=anomaly(raw);a.to_csv(D/f'{name}_anomalies.csv',index_label='date');geo=pd.read_csv(D/f'{name}_coverage.csv');angles=pd.read_csv(P/'axis_sensitivity.csv');angles=angles[angles.strait==name]
 rows=[];curves=[];sensitivity=[];qa={};sign=AXES[name]['section'][4];h=AXES[name]['section'][0]=='h';cn=AXES[name]['axis_east_north'][1 if h else 0]*sign
 for gg in geo.itertuples():
  l=gg.layer
  if gg.area_m2<=0 or 'Qnormal_'+l not in a or a['Qnormal_'+l].std()<1e-12:continue
  for direction in ['along','cross_left']:
   x=a[f'G_{direction}_total_{l}'];configs=[('Qnormal',x,a['Qnormal_'+l]),('Qoriginal',x,a['Qoriginal_'+l])]
   if direction=='along':
    f=a['F_along_total_'+l]*cn;configs += [('dQnormal_pressure_force',.5*(f+f.shift(1)),a['Qnormal_'+l].diff())]
   for target,x,y in configs:
    rv=curve(x,y);nu=null(x,y);i=int(abs(rv).argmax());lag=int(LAGS[i]);u,v=join(x,y,0);assert len(u)==1080;assert np.isfinite(u).all() and np.isfinite(v).all();assert abs(pearsonr(u,v).statistic-rv[30])<1e-12
    row=dict(strait=name,layer=l,direction=direction,target=target,r0=rv[30],p0=(1+(abs(nu[:,30])>=abs(rv[30])).sum())/(REPS+1),peak_lag=lag,peak_r=rv[i],p_peak_search=(1+(abs(nu).max(axis=1)>=abs(rv[i])).sum())/(REPS+1),peak_at_boundary=abs(lag)==30,n0=len(u),coverage=gg.coverage)
    du=[];dv=[]
    for yr in YEARS:
     row['r0_'+str(yr)]=rr(*join(x,y,0,[yr]));row['rpeak_'+str(yr)]=rr(*join(x,y,lag,[yr]));uu,vv=join(x,y,0,[yr]);du.append(detrend(uu));dv.append(detrend(vv))
    row['same_sign_3years']=all(np.sign(row['r0_'+str(yr)])==np.sign(row['r0']) for yr in YEARS);row['r0_within_year_detrended']=rr(np.concatenate(du),np.concatenate(dv));rows.append(row)
    for k,rvv in zip(LAGS,rv):curves.append(dict(strait=name,layer=l,direction=direction,target=target,lag=int(k),r=float(rvv)))
   for ar in angles.itertuples():
    rad=np.radians(ar.angle_ccw_from_east_deg);e=np.array([np.cos(rad),np.sin(rad)]);nn=np.array([-e[1],e[0]]);vec=e if direction=='along' else nn;xx=vec[0]*a['G_east_total_'+l]+vec[1]*a['G_north_total_'+l]
    sensitivity.append(dict(strait=name,layer=l,direction=direction,extent_deg=ar.extent_deg,depth_weight_power=ar.depth_weight_power,angle=ar.angle_ccw_from_east_deg,r0=rr(*join(xx,a['Qnormal_'+l],0))))
  # Main vector aggregation reconstructed from independent stored Cartesian components.
  ex,ey=AXES[name]['axis_east_north'];qa[l]=max(float((raw[f'G_along_total_{l}']-ex*raw[f'G_east_total_{l}']-ey*raw[f'G_north_total_{l}']).abs().max()),float((raw[f'G_cross_left_total_{l}']+ey*raw[f'G_east_total_{l}']-ex*raw[f'G_north_total_{l}']).abs().max()))
 pd.DataFrame(rows).to_csv(D/f'{name}_stats_unadjusted.csv',index=False);pd.DataFrame(curves).to_csv(D/f'{name}_curves_all.csv',index=False);pd.DataFrame(sensitivity).to_csv(D/f'{name}_sensitivity_all.csv',index=False)
 (D/f'{name}_stats_qa.json').write_text(json.dumps({'rotation_reconstruction_max_error_Pa_m':qa,'n_days':1080,'passed':True},indent=2));print(name,len(rows),'pairs done',flush=True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--final',action='store_true');ap.add_argument('--force',action='store_true');args=ap.parse_args()
 for n in ORDER:
  if not (D/f'{n}_raw.csv').exists():continue
  if args.force or not (D/f'{n}_stats_unadjusted.csv').exists():compute(n)
 available=[n for n in ORDER if (D/f'{n}_stats_unadjusted.csv').exists()]
 if args.final:assert available==ORDER,available
 r=pd.concat([pd.read_csv(D/f'{n}_stats_unadjusted.csv') for n in available],ignore_index=True);r['q0_all']=false_discovery_control(r.p0.values);r['qpeak_all']=false_discovery_control(r.p_peak_search.values)
 r.to_csv(D/'all_correlations.csv',index=False);pd.concat([pd.read_csv(D/f'{n}_curves_all.csv') for n in available]).to_csv(D/'all_lag_curves.csv',index=False);pd.concat([pd.read_csv(D/f'{n}_sensitivity_all.csv') for n in available]).to_csv(D/'all_angle_sensitivity.csv',index=False)
 geos=[]
 for n in available:
  g=pd.read_csv(D/f'{n}_coverage.csv');g['strait']=n;geos.append(g)
 pd.concat(geos).to_csv(D/'all_coverage.csv',index=False)
 (D/'all_statistics_protocol.json').write_text(json.dumps({'status':'complete' if len(available)==8 else 'partial','straits':available,'pairs':len(r),'period':['2022-01-01','2024-12-15'],'n_days':1080,'climate':'1993-2019 smoothed31-day calendar climatology; no smoothing of daily anomalies','gradient_sign':'pressure increasing along positive axis or to its LEFT','positive_Q':{n:('north' if n=='maluku' else 'south') if AXES[n]['section'][0]=='h' else ('east' if n=='java' else 'west') for n in ORDER},'lag_positive':'gradient leads Q','lag_search':[-30,30],'null':'1999 independent within-year circular shifts; offsets60..n-60; annual means preserved','multiplicity':'61-lag max for peaks, then BH across all tested passage/layer/direction/target combinations; same-day BH separately','force_for_increment':'mean of F(t-1), F(t), with along-force projected onto original section normal; target Q(t)-Q(t-1)','Qnormal':'net flux on fixed paper section, common valid pressure stencil only','Qoriginal':'full original paper-section flux, no stencil restriction','primary_scope':'total hydrostatic pressure, both SSH and full-depth density','angle_method':'pre-specified ETOPO depth-weighted geometric axis, no correlation optimization'},indent=2))
 refs=pd.read_csv(P.parents[1]/'dataset/transport/test_timeseries_all_depth_common_dates_2022-2024-12-15.csv',index_col=0,parse_dates=True);comparison=[]
 for n in available:
  raw=pd.read_csv(D/f'{n}_raw.csv',index_col=0,parse_dates=True);x=raw['Qoriginal_full'].reindex(refs.index);y=refs[n]*AXES[n]['section'][4];diff=x-y;comparison.append(dict(strait=n,n=len(x),r=float(x.corr(y)),max_abs_error_Sv=float(diff.abs().max()),rmse_Sv=float(np.sqrt(np.mean(diff**2)))))
 pd.DataFrame(comparison).to_csv(D/'transport_reference_checks.csv',index=False)
 print(r[(r.target=='Qnormal')&(r.layer=='full')][['strait','direction','r0','q0_all','coverage']].round(4).to_string(index=False))
if __name__=='__main__':main()
