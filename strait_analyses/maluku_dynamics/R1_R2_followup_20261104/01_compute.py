from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import sys,importlib,json,hashlib,time
import numpy as np,pandas as pd
from scipy.stats import pearsonr
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent;PROJECT=BASE.parents[1]
sys.path.insert(0,str(BASE/'layer_ssh_analysis_20261103'));m=importlib.import_module('01_compute');m.YEARS[:]=[2022,2023,2024]
sys.path.insert(0,str(BASE/'mechanism_followup_20261103/.packages'));import gsw
for sub in ['data','tables','qa','figures']:(ROOT/sub).mkdir(exist_ok=True)
BANDS=['q0_100','q100_300','q300_500','q500_1000','q1000_1500','q1500_2000','q2000_bottom']
PHYSICAL=['D20_mean','D20_EminusW','steric1000_mean','steric1000_EminusW','local_SSH_mean','pressure_500','pressure_1000','pressure_1500']
TARGETS=BANDS+['Q_full_recomputed']+[f'q_{side}_{band}' for side in ['west','east'] for band in ['upper','deep']]+PHYSICAL

def extract():
    src=BASE/'full_depth_20261103/data/server';g=np.load(src/'coordinates.npz');dates=pd.DatetimeIndex(g['dates']);z=g['depth'];ed=g['interfaces'];lon=g['lon'];lat=g['lat'];width=g['width_m'];mid=126.25
    uv=np.load(src/'section_uv.npy',mmap_mode='r');ts=np.load(src/'section_TS.npy',mmap_mode='r');eta=np.load(src/'section_SSH.npy',mmap_mode='r');wet=np.isfinite(ts[0,0])
    # Each grid cell is clipped to the original transect endpoints and the fixed midpoint.
    edges=np.r_[lon[0]-(lon[1]-lon[0])/2,(lon[:-1]+lon[1:])/2,lon[-1]+(lon[-1]-lon[-2])/2]
    left=np.maximum(edges[:-1],125.);right=np.minimum(edges[1:],127.5);fwest=np.clip((mid-left)/(right-left),0,1)
    masks={h:wet[:np.searchsorted(z,h)+1].all(0) for h in [500,1000]}
    weights={h:width*masks[h] for h in masks};rows=[];p=gsw.p_from_z(-z[:,None],lat[None,:])
    for st in range(0,len(dates),256):
        en=min(st+256,len(dates));v=np.asarray(uv[st:en,1],float);s=np.asarray(ts[st:en,0],float);t=np.asarray(ts[st:en,1],float);row={}
        for side,f in [('west',fwest),('east',1-fwest)]:
            for band,lo,hi in [('upper',0,500),('deep',500,ed[-1])]:
                dz=np.maximum(0,np.minimum(ed[1:],hi)-np.maximum(ed[:-1],lo))
                row[f'q_{side}_{band}']=np.nansum(v*dz[None,:,None]*(width*f)[None,None,:],axis=(1,2))/1e6
        cross=(t[:,:-1]>=20)&(t[:,1:]<20);j=cross.argmax(1)
        t0=np.take_along_axis(t,j[:,None,:],1)[:,0];t1=np.take_along_axis(t,(j+1)[:,None,:],1)[:,0]
        with np.errstate(divide='ignore',invalid='ignore'):D=z[j]+(20-t0)*(z[j+1]-z[j])/(t1-t0)
        assert cross.any(1)[:,masks[500]].all()
        def avg(a,h,side=None):
            w=weights[h].copy()
            if side=='west':w*=fwest
            if side=='east':w*=1-fwest
            keep=w>0;assert np.isfinite(a[:,keep]).all()
            return a[:,keep]@w[keep]/w.sum()
        row['D20_mean']=avg(D,500);row['D20_EminusW']=avg(D,500,'east')-avg(D,500,'west')
        sa=gsw.SA_from_SP(s,p[None],lon[None,None],lat[None,None]);rho=gsw.rho(sa,gsw.CT_from_pt(sa,t),p[None])
        dz=np.maximum(0,np.minimum(ed[1:],1000)-ed[:-1]);use=dz>0
        steric=-np.sum((rho[:,use]-1025)*dz[use][None,:,None],axis=1)/1025
        row['steric1000_mean']=avg(steric,1000);row['steric1000_EminusW']=avg(steric,1000,'east')-avg(steric,1000,'west')
        row['local_SSH_mean']=avg(np.asarray(eta[st:en],float),1000)
        rows.append(pd.DataFrame(row,index=dates[st:en]))
    d=pd.concat(rows);assert np.isfinite(d).all().all()
    q=m.read(BASE/'full_depth_20261103/data/full_depth_layer_transport.csv')
    upper=d.q_west_upper+d.q_east_upper;deep=d.q_west_deep+d.q_east_deep
    errors={'upper':float(abs(upper-q.q0_500).max()),'total':float(abs(upper+deep-q.Q_full_recomputed).max())}
    assert max(errors.values())<1e-9
    (ROOT/'qa/geometry.json').write_text(json.dumps({'midpoint_E':mid,'western_cell_fractions':fwest.tolist(),'lon':lon.tolist(),'native_depth':z.tolist(),'additive_error_Sv':errors,'weights':'original section widths, partial cells at126.25E','D20_definition':'first downward thetao20deg crossing; width-weighted common500m wet columns','steric_definition':'-integral(rho-1025)/1025dz to1000m; width-weighted common1000m wet columns; anomaly only'},indent=2))
    d.to_csv(ROOT/'data/section_indices_raw.csv',index_label='date');return d

def multi_null(x,ys):
    # Same random shifts and null as existing verified helper, batched across targets.
    rng=np.random.default_rng(20261103);parts=[]
    for year in m.YEARS:
        a=x.loc[str(year)].values;b=ys.loc[str(year)].values;n=len(a);offsets=np.arange(60,n-59);sel=rng.integers(0,len(offsets),m.REPS)
        rolled=a[(np.arange(n)[None,:]-offsets[:,None])%n];out=[]
        for k in m.LAGS:
            ai,bi=m.pair(np.arange(n),np.arange(n),int(k));aa=rolled[:,ai];bb=b[bi]
            out.append((len(bi),aa.sum(1)[sel,None],(aa*aa).sum(1)[sel,None],bb.sum(0)[None],(bb*bb).sum(0)[None],(aa@bb)[sel]))
        parts.append(out)
    result=[]
    for i in range(len(m.LAGS)):
        n,sx,sxx,sy,syy,sxy=[sum(part[i][v] for part in parts) for v in range(6)]
        result.append((sxy-sx*sy/n)/np.sqrt((sxx-sx*sx/n)*(syy-sy*sy/n)))
    return np.stack(result,axis=1)

def main():
    began=time.time();indices=extract();full=m.read(BASE/'full_depth_analysis_20261104/data/all_anomalies.csv')
    features=pd.read_csv(BASE/'tables/model_features.csv');chosen=features[(features.family=='SSH')&features.source.str.match(r'ssh_cluster_[12]_pc')].copy();chosen.to_csv(ROOT/'tables/model_features_used.csv',index=False)
    fp=PROJECT/'dataset/EOF/ssh_glorys/features/SSH_GLORYS_EOF_features_100E-140E_15S-10N.csv';pc=m.read(fp);pc.columns=['ssh_'+c for c in pc.columns];pc=pc[chosen.source.tolist()]
    assert len(pc.columns)==7
    old=m.read(BASE/'data/daily_raw.csv');means=[f'{prod}_R{r}' for prod in ['glorys','aviso'] for r in [1,2]]
    raw=pc.join(old[means],how='inner').loc[:'2024-12-15'];drivers=list(raw.columns)
    for prod in ['glorys','aviso']:
        name=prod+'_R1_minus_R2';raw[name]=raw[prod+'_R1']-raw[prod+'_R2'];drivers.append(name)
    d=m.anomaly(raw.join(indices,validate='one_to_one'));d=d.join(full[[k for k in TARGETS if k not in d]],validate='one_to_one');assert np.isfinite(d).all().all()
    assert len(TARGETS)==20 and len(drivers)==13
    d.to_csv(ROOT/'data/anomalies.csv',index_label='date');rows=[];curves=[]
    for ix,driver in enumerate(drivers):
        null=multi_null(d[driver],d[TARGETS])
        # Independent old scalar implementation agrees at every lag for one response per driver.
        check=m.shift_null(d[driver],d[TARGETS[0]]);assert np.allclose(check,null[:,:,0],atol=1e-11)
        for ti,target in enumerate(TARGETS):
            x,y=d[driver],d[target];rr=m.curve(x,y);ip=int(np.argmax(abs(rr)));k=int(m.LAGS[ip]);pn=null[:,:,ti]
            row={'driver':driver,'target':target,'r0':rr[30],'r7':rr[37],'peak_lag':k,'peak_r':rr[ip],'at_boundary':abs(k)==30,'p0':(1+(abs(pn[:,30])>=abs(rr[30])).sum())/(m.REPS+1),'p7':(1+(abs(pn[:,37])>=abs(rr[37])).sum())/(m.REPS+1),'p_peak':(1+(abs(pn).max(1)>=abs(rr[ip])).sum())/(m.REPS+1),'r0_year_centered':m.r(*m.joined(x,y,0,center=True)),'rpeak_year_centered':m.r(*m.joined(x,y,k,center=True))}
            for yr in [2020,2021,2022,2023,2024]:
                for lab,lag in [('0',0),('7',7),('peak',k)]:row[f'r{lab}_{yr}']=m.r(*m.joined(x,y,lag,[yr]))
            row['same_sign_5years_0']=len({np.sign(row[f'r0_{yr}']) for yr in range(2020,2025)})==1
            row['same_sign_5years_peak']=len({np.sign(row[f'rpeak_{yr}']) for yr in range(2020,2025)})==1
            rows.append(row)
            for lag,r in zip(m.LAGS,rr):curves.append({'driver':driver,'target':target,'lag':lag,'r':r})
            ch=pd.concat([pd.concat([x.loc[str(yr)].rename('x'),y.loc[str(yr)].shift(-k).rename('y')],axis=1).dropna() for yr in m.YEARS]);assert abs(pearsonr(ch.x,ch.y).statistic-rr[ip])<1e-12
        print(ix+1,len(drivers),driver,round(time.time()-began,1),'s',flush=True)
    result=pd.DataFrame(rows)
    for lab in ['0','7','_peak']:result['q'+lab]=m.bh(result['p'+lab])
    fixedq=m.bh(np.r_[result.p0,result.p7]);result['q0_fixed_combined']=fixedq[:len(result)];result['q7_fixed_combined']=fixedq[len(result):]
    result.to_csv(ROOT/'tables/all_tests.csv',index=False);pd.DataFrame(curves).to_csv(ROOT/'tables/lag_curves.csv',index=False)
    d.loc['2022':'2024',drivers].corr().to_csv(ROOT/'tables/predictor_correlations.csv')
    # Seasonal/annual-offset sensitivity, without claiming an independent validation sample.
    qraw=m.read(BASE/'full_depth_20261103/data/full_depth_layer_transport.csv');sr=[]
    for driver in drivers:
        x=raw[driver].loc['2022':'2024'];y=qraw.loc[x.index,'Q_full_recomputed']
        sr.append({'driver':driver,'raw_r_Q':x.corr(y),'anomaly_r_Q':d.loc[x.index,driver].corr(d.loc[x.index,'Q_full_recomputed']),'annual_centered_anomaly_r_Q':m.r(*m.joined(d[driver],d.Q_full_recomputed,0,center=True)),'seasonal_removed_sd_fraction':d.loc[x.index,driver].std()/x.std()})
    pd.DataFrame(sr).to_csv(ROOT/'tables/seasonality_sensitivity.csv',index=False)
    (ROOT/'qa/completed.json').write_text(json.dumps({'status':'complete','pairs':len(result),'days':len(d.loc['2022':'2024']),'features_sha256':hashlib.sha256(fp.read_bytes()).hexdigest(),'seconds':time.time()-began,'scalar_null_crosschecks':len(drivers),'independent_correlation_crosschecks':len(result)},indent=2))
    print('SIGNIFICANT AT ZERO OR SCAN',result[(result.q0<.05)|(result.q_peak<.05)][['driver','target','r0','q0','peak_lag','peak_r','q_peak','same_sign_5years_0','same_sign_5years_peak']].round(4).to_string(index=False),flush=True)
if __name__=='__main__':main()
