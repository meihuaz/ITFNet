"""Train-only climatology, held-out physical associations and nested forecasts."""
import json
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter,sosfiltfilt
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from threadpoolctl import threadpool_limits
from config import *

def anomaly(frame):
 md=frame.index.strftime('%m-%d');calendar=pd.date_range('2000-01-01','2000-12-31').strftime('%m-%d')
 train=frame.loc[:'2019-12-31'];clim=train.groupby(train.index.strftime('%m-%d')).mean().reindex(calendar)
 clim=clim.interpolate(limit_direction='both')
 clim=pd.DataFrame(uniform_filter1d(clim.values,size=31,axis=0,mode='wrap'),index=calendar,columns=frame.columns)
 return frame-pd.DataFrame(clim.loc[md].values,index=frame.index,columns=frame.columns),clim

def corr(x,y):
 z=pd.concat([x,y],axis=1).dropna()
 return float(np.corrcoef(z.iloc[:,0],z.iloc[:,1])[0,1]) if len(z)>20 and z.std().min()>0 else np.nan

def boot_indices(n,block,rng):
 starts=rng.integers(0,n,size=int(np.ceil(n/block)))
 return ((starts[:,None]+np.arange(block))%n).ravel()[:n]

def corr_ci(x,y,block=30,nboot=800):
 z=pd.concat([x,y],axis=1).dropna().values;n=len(z);rng=np.random.default_rng(4208)
 if n<60:return [np.nan,np.nan]
 vals=[]
 for _ in range(nboot):
  s=z[boot_indices(n,block,rng)];vals.append(np.corrcoef(s.T)[0,1])
 return np.quantile(vals,[.025,.975]).tolist()

def main():
 setup();raw=pd.read_csv(ROOT/'data/physical_indices_raw.csv',parse_dates=['date']).set_index('date').drop(columns='read_error',errors='ignore')
 parts=[]
 for name in ['train_timeseries_all_depth.csv','validation_timeseries_all_depth.csv','test_timeseries_all_depth_common_dates_2022-2024-12-15.csv']:
  p=PROJECT/'dataset/transport'/name;d=pd.read_csv(p);d.index=pd.to_datetime(d.pop('time'),format='mixed');parts.append(d[['lombok','timor']])
 q=-pd.concat(parts).sort_index();assert q.index.is_unique
 dates=pd.date_range(START,END);df=raw.reindex(dates).join(q)
 geometry=json.loads((ROOT/'qa/geometry.json').read_text())
 for prefix,source in [('ssh','glorys'),('aviso','aviso')]:
  for wide in ['', '_wide']:
   df[prefix+'_head_lombok'+wide]=df[prefix+'_lombok_north'+wide]-df[prefix+'_lombok_south'+wide]
   df[prefix+'_head_timor'+wide]=df[prefix+'_timor_upstream'+wide]-df[prefix+'_timor_downstream'+wide]
  df[prefix+'_cross_lombok']=df[prefix+'_lombok_east']-df[prefix+'_lombok_west']
  df[prefix+'_cross_timor']=df[prefix+'_timor_south']-df[prefix+'_timor_north']
  for name,ends in [('lombok',('lombok_north','lombok_south')),('timor',('timor_upstream','timor_downstream'))]:
   c1,c2=[geometry[source][s] for s in ends];phi=np.deg2rad((c1['centroid_lat']+c2['centroid_lat'])/2)
   dx=R*np.cos(phi)*np.deg2rad(c1['centroid_lon']-c2['centroid_lon']);dy=R*np.deg2rad(c1['centroid_lat']-c2['centroid_lat']);dist=np.hypot(dx,dy)
   df[prefix+'_pressure_'+name]=G*df[prefix+'_head_'+name]/dist
  c1,c2=[geometry[source][s] for s in ['lombok_east','lombok_west']]
  phi=np.deg2rad((c1['centroid_lat']+c2['centroid_lat'])/2);dx=R*np.cos(phi)*np.deg2rad(c1['centroid_lon']-c2['centroid_lon'])
  df[prefix+'_geo_lombok']=-G*df[prefix+'_cross_lombok']/(2*OMEGA*np.sin(phi)*dx)
  c1,c2=[geometry[source][s] for s in ['timor_south','timor_north']]
  phi=np.deg2rad((c1['centroid_lat']+c2['centroid_lat'])/2);dy=R*np.deg2rad(c2['centroid_lat']-c1['centroid_lat'])
  df[prefix+'_geo_timor']=-G*df[prefix+'_cross_timor']/(2*OMEGA*np.sin(phi)*dy)
 # Backward difference of area-mean SSH; a proxy, not a closed volume budget.
 for prefix in ['ssh','aviso']:df[prefix+'_banda_tendency']=df[prefix+'_banda'].diff(7)/7
 anom,clim=anomaly(df);df.index.name=anom.index.name='date'
 df.to_csv(ROOT/'data/physical_indices_derived.csv');anom.to_csv(ROOT/'data/physical_anomalies.csv');clim.to_csv(ROOT/'data/train_climatology.csv')
 # Descriptive variance and seasonal structure are separate from anomaly associations.
 stats=[]
 for name in ['lombok','timor']:
  for period,start,end in [('train',START,'2019-12-31'),('validation','2020-01-01','2021-12-31'),('test','2022-01-01',END)]:
   z=df.loc[start:end];a=anom.loc[start:end];qe=z['ekman_'+name]
   stats.append({'strait':name,'period':period,'n_transport':z[name].count(),'mean_Q_Sv':z[name].mean(),'std_Q_Sv':z[name].std(),'std_anomaly_Q_Sv':a[name].std(),'mean_Ekman_Sv':qe.mean(),'std_Ekman_Sv':qe.std(),'std_Ekman_anomaly_Sv':a['ekman_'+name].std(),'std_ratio_Ekman_Q':a['ekman_'+name].std()/a[name].std(),'ekman_Q_anomaly_corr':corr(a['ekman_'+name],a[name])})
 pd.DataFrame(stats).to_csv(OUT/'transport_ekman_summary.csv',index=False)
 monthly=df.loc[:'2019-12-31'].groupby(df.loc[:'2019-12-31'].index.month).mean();monthly.to_csv(OUT/'seasonal_cycle.csv')
 records=[];curves=[];bandrows=[]
 for name in ['lombok','timor']:
  reg='W5' if name=='lombok' else 'W6';other='lombok_south' if name=='lombok' else 'timor_downstream'
  keys=['ssh_head_'+name,'aviso_head_'+name,'ssh_cross_'+name,'aviso_cross_'+name,'ekman_'+name,'taux_'+name+'_local','tauy_'+name+'_local','taux_'+reg,'tauy_'+reg,'wek_banda','wek_arafura','ssh_banda','ssh_banda_tendency']
  for key in keys:
   tr=anom.loc[:'2019-12-31'];lags=np.arange(-60,91)
   values=[corr(tr[key].shift(int(l)),tr[name]) for l in lags]
   positive=np.where(lags>=0)[0];best=positive[np.nanargmax(np.abs(np.array(values)[positive]))];lag=int(lags[best])
   te=anom.loc['2022-01-01':];x=anom[key].shift(lag).loc[te.index];y=te[name]
   lo,hi=corr_ci(x,y)
   records.append({'strait':name,'index':key,'train_r0':corr(tr[key],tr[name]),'train_selected_lead_days':lag,'train_r_selected':values[best],'test_r0':corr(te[key],te[name]),'test_r_selected':corr(x,y),'test_ci_low':lo,'test_ci_high':hi,'test_n':pd.concat([x,y],axis=1).dropna().shape[0]})
   for l,v in zip(lags,values):curves.append({'strait':name,'index':key,'lead_days':l,'train_r':v,'test_r':corr(anom[key].shift(int(l)).loc[te.index],te[name])})
   # Retrospective filter only: bounded short gaps <=2 days; omit 180-day edges.
   vals=anom[[key,name]].interpolate(limit=2,limit_area='inside')
   if vals.notna().all().all():
    for band,periods in [('10-90d',(10,90)),('3-10d',(3,10))]:
     sos=butter(3,[1/periods[1],1/periods[0]],btype='bandpass',fs=1,output='sos')
     f=pd.DataFrame(sosfiltfilt(sos,vals.values,axis=0),index=vals.index,columns=vals.columns).iloc[180:-180]
     bandrows.append({'strait':name,'index':key,'band':band,'r0':corr(f[key],f[name]),'period':'1993-2024 minus 180-day edges; retrospective zero-phase filter'})
 pd.DataFrame(records).to_csv(OUT/'lag_associations.csv',index=False);pd.DataFrame(curves).to_csv(OUT/'lag_curves.csv',index=False);pd.DataFrame(bandrows).to_csv(OUT/'band_associations.csv',index=False)
 # Region sensitivity and independent SSH-product consistency.
 sensitivities=[]
 for name in ['lombok','timor']:
  for period,start,end in [('train',START,'2019-12-31'),('test','2022-01-01',END)]:
   z=anom.loc[start:end]
   sensitivities.append({'strait':name,'period':period,'glorys_aviso_head_r':corr(z['ssh_head_'+name],z['aviso_head_'+name]),'glorys_head_Q_r':corr(z['ssh_head_'+name],z[name]),'glorys_wide_head_Q_r':corr(z['ssh_head_'+name+'_wide'],z[name]),'aviso_head_Q_r':corr(z['aviso_head_'+name],z[name]),'aviso_wide_head_Q_r':corr(z['aviso_head_'+name+'_wide'],z[name])})
 pd.DataFrame(sensitivities).to_csv(OUT/'ssh_sensitivity.csv',index=False)
 # Fixed causal environmental windows; earliest target predictor is t-1.
 bins=[(1,3),(4,7),(8,14),(15,30),(31,60)];hlags=[1,2,3,4,5,6,7,14,30,60]
 metrics=[];preds=[];increments=[];featurelists={}
 with threadpool_limits(limits=1):
  for name in ['lombok','timor']:
   reg='W5' if name=='lombok' else 'W6';other='lombok_south' if name=='lombok' else 'timor_downstream'
   for product in ['ssh','aviso']:
    groups={'H':pd.DataFrame({f'Q_lag{l}':anom[name].shift(l) for l in hlags})}
    sshkeys=[product+'_head_'+name,product+'_cross_'+name,product+'_banda',product+'_'+other]
    windkeys=['taux_'+name+'_local','tauy_'+name+'_local','taux_'+reg,'tauy_'+reg,'wek_banda','wek_arafura','ekman_'+name]
    for g,keys in [('S',sshkeys),('W',windkeys)]:groups[g]=pd.DataFrame({f'{k}_lag{a}_{b}':anom[k].shift(a).rolling(b-a+1,min_periods=b-a+1).mean() for k in keys for a,b in bins})
    allx=pd.concat(list(groups.values()),axis=1);valid=allx.notna().all(axis=1)&anom[name].notna()
    masks={k:valid&(anom.index>=a)&(anom.index<=b) for k,a,b in [('train',START,'2019-12-31'),('validation','2020-01-01','2021-12-31'),('test','2022-01-01',END)]}
    permodel={};yy=anom[name];idx=anom.index[masks['test']]
    for label,gs in [('H','H'),('H+SSH','HS'),('H+Wind','HW'),('H+SSH+Wind','HSW')]:
     xx=pd.concat([groups[g] for g in gs],axis=1);best=None
     for alpha in [.01,.1,1,10,100,1000,10000]:
      model=make_pipeline(StandardScaler(),Ridge(alpha=alpha));model.fit(xx.loc[masks['train']],yy.loc[masks['train']]);vp=model.predict(xx.loc[masks['validation']]);score=mean_squared_error(yy.loc[masks['validation']],vp)
      if best is None or score<best[0]:best=(score,alpha,model)
     score,alpha,model=best;pr=model.predict(xx.loc[masks['test']]);target=yy.loc[masks['test']].values;permodel[label]=pr
     metrics.append({'strait':name,'product':product,'model':label,'alpha':alpha,'n_features':xx.shape[1],'n_train':int(masks['train'].sum()),'n_validation':int(masks['validation'].sum()),'n_test':len(target),'MAE_Sv':mean_absolute_error(target,pr),'RMSE_Sv':np.sqrt(mean_squared_error(target,pr)),'R2_anomaly':r2_score(target,pr),'validation_RMSE':np.sqrt(score)})
     featurelists[f'{name}/{product}/{label}']=list(xx.columns)
     preds.extend([{'date':str(d.date()),'strait':name,'product':product,'model':label,'truth_anomaly_Sv':y,'prediction_anomaly_Sv':p} for d,y,p in zip(idx,target,pr)])
    for base,new,label in [('H','H+SSH','SSH beyond history'),('H','H+Wind','Wind beyond history'),('H+SSH','H+SSH+Wind','Wind conditional SSH'),('H+Wind','H+SSH+Wind','SSH conditional Wind')]:
     delta=np.abs(target-permodel[base])-np.abs(target-permodel[new]);rng=np.random.default_rng(4208)
     row={'strait':name,'product':product,'comparison':label,'MAE_gain_Sv':float(delta.mean()),'relative_MAE_gain_pct':float(delta.mean()/np.abs(target-permodel[base]).mean()*100)}
     for block in [30,90]:
      vals=[delta[boot_indices(len(delta),block,rng)].mean() for _ in range(1000)]
      row[f'ci{block}_low'],row[f'ci{block}_high']=np.quantile(vals,[.025,.975])
     increments.append(row)
 pd.DataFrame(metrics).to_csv(OUT/'forecast_metrics.csv',index=False);pd.DataFrame(increments).to_csv(OUT/'conditional_gains.csv',index=False);pd.DataFrame(preds).to_csv(OUT/'test_predictions.csv',index=False)
 (ROOT/'qa/model_features.json').write_text(json.dumps(featurelists,indent=2))
 # Exploratory wind -> regional storage -> transport links. No mediation/causality claim.
 links=[('wek_banda','ssh_banda_tendency'),('taux_W6','ssh_banda_tendency'),('ssh_banda_tendency','timor'),('wek_banda','timor'),('taux_W6','timor'),('ssh_head_lombok','lombok')]
 chains=[]
 for x,y in links:
  tr=anom.loc[:'2019-12-31'];rs=[corr(tr[x].shift(l),tr[y]) for l in range(91)];lag=int(np.nanargmax(np.abs(rs)))
  xx=anom[x].shift(lag).loc['2022-01-01':];yy=anom[y].loc['2022-01-01':];lo,hi=corr_ci(xx,yy)
  chains.append({'driver':x,'response':y,'train_selected_lead_days':lag,'train_r':rs[lag],'test_r':corr(xx,yy),'test_ci_low':lo,'test_ci_high':hi})
 pd.DataFrame(chains).to_csv(OUT/'regional_chain.csv',index=False)
 # Interpret key wind PC using physical indices; PC sign is arbitrary.
 pcpath=PROJECT/'dataset/EOF/windstress_era5/features/SSW_ERA5_EOF_features_100E-140E_15S-10N.csv'
 pc=pd.read_csv(pcpath,index_col=0,parse_dates=True);pc=pc.reindex(anom.index)
 pcrows=[]
 for p in ['taux_W6_pc1','taux_W5_pc1']:
  for x in ['taux_W6','taux_W5','taux_timor_local','tauy_timor_local','wek_banda','wek_arafura','ekman_timor']:
   pcrows.append({'pc':p,'index':x,'train_r':corr(pc.loc[:'2019-12-31',p],anom.loc[:'2019-12-31',x]),'test_r':corr(pc.loc['2022-01-01':,p],anom.loc['2022-01-01':,x])})
 pd.DataFrame(pcrows).to_csv(OUT/'wind_pc_physical_correlations.csv',index=False)
 qa={'date_count':len(df),'date_start':START,'date_end':END,'transport_duplicates':int(q.index.duplicated().sum()),'missing_transport':df[['lombok','timor']].isna().sum().to_dict(),'missing_all_columns':df.isna().sum().to_dict(),'anomaly':'1993-2019 month-day climatology, 31-day circular smoothing, no detrending','forecast':'Ridge; t-1 or earlier only; alpha validation selected; no refit on test; same complete-case dates across nested models','uncertainty':'paired circular moving-block bootstrap, 1000 replicates, 30 and 90 day blocks for MAE gains; 800 for correlation CIs','lag_selection':'0-90 day absolute correlation maximum selected on training only; held-out validation uses fixed lag; exploratory multiple comparisons, no familywise significance claim','band_filter':'third-order Butterworth zero-phase; retrospective only; <=2 day gap interpolation, 180 day ends discarded; excludes series with remaining gaps','limitations':['Targets are GLORYS model transports, not independent mooring observations','SSH cross-channel two-box estimates are regional surface geostrophic proxies, not full-depth transports','No continuous 3D input available: layered transports, D20/D22, baroclinic pressure and closed momentum budget not computed','ERA5 is external forcing proxy, not an exact GLORYS momentum budget term','SSH/wind are correlated; conditional predictive increment is not physical causation or a transport fraction']}
 (ROOT/'qa/analysis.json').write_text(json.dumps(qa,indent=2))
 print(pd.DataFrame(stats).to_string(index=False));print(pd.DataFrame(increments).to_string(index=False));print('ANALYSIS COMPLETE')
if __name__=='__main__':main()
