"""Monte Carlo uncertainty propagation across country-cluster resamples and posterior risk curves."""
from pathlib import Path
import numpy as np
import pandas as pd
from .metrics import evaluate, fit_trend, FOCAL, PW, require

LOW, HIGH = 'FactValueNumericLow', 'FactValueNumericHigh'
TARGETS = {'IT1':35., 'IT2':25., 'IT3':15., 'IT4':10., 'AQG5_cap':5.}
SCENARIOS = ('observed', 'cap_p85', 'restrict_p85', 'loglinear_p85', *TARGETS, 'uniform5')
NAMES = dict(zip(FOCAL, ('PWERS','D','R','SII','RII','CI','CI_disadvantage')))

def _array(x):
    return np.asarray(x, dtype=float)

def _panel(data):
    df=data.copy()
    if 'pm25' not in df and 'FactValueNumeric' in df:df=df.rename(columns={'FactValueNumeric':'pm25'})
    fields=['iso3','year','pm25','gdp_per_capita','population']
    require(set(fields)<=set(df), 'missing country, year, PM, GDP or population')
    require(not df[fields].isna().any().any() and not df.duplicated(['iso3','year']).any(), 'null or duplicate country-year')
    require(np.isfinite(_array(df[fields[1:]])).all() and (df.population>0).all() and (df.pm25>=0).all(), 'invalid panel')
    require((LOW in df)==(HIGH in df), 'both WHO endpoints required')
    if LOW in df:
        require(df[LOW].isna().equals(df[HIGH].isna()), 'incomplete interval')
        valid=df[LOW].notna()
        r=df.loc[valid]
        require(np.isfinite(_array(r[[LOW,HIGH]])).all() and ((r[LOW]>=0)&(r[LOW]<=r.pm25)&(r.pm25<=r[HIGH])).all(), 'WHO interval does not bracket value')
    else:
        df[LOW]=df[HIGH]=np.nan
    return df

def _interp(grid, curves, x, tail=None):
    """Each row shares one log-RR curve globally. Extrapolation must be explicit."""
    require(np.min(x)>=grid[0], 'grid below lower bound required')
    if tail is None:
        require(np.max(x)<=grid[-1], 'extend Stage 1 grid or choose explicit tail')
    else:
        require(grid[0]<tail<=grid[-1], 'p85 outside grid')
    vals=np.log(curves)
    row=np.arange(len(vals))[:,None]
    z=x if tail is None else np.minimum(x,tail)
    idx=np.clip(np.searchsorted(grid,z)-1,0,len(grid)-2)
    result=vals[row,idx]+(vals[row,idx+1]-vals[row,idx])*(z-grid[idx])/(grid[idx+1]-grid[idx])
    if tail is not None:
        i=np.searchsorted(grid,tail)-1
        result+=(np.maximum(x-tail,0)*((vals[:,i+1]-vals[:,i])/(grid[i+1]-grid[i]))[:,None])
    return np.expm1(result)

def _frame(y,pop,gdp,ranks,keep):
    """Group resamples by usable size; absent countries contribute no observations."""
    out={k:np.full(len(y),np.nan) for k in FOCAL}
    size=keep.sum(1)
    for n in np.unique(size):
        if n<2:continue
        take=size==n
        def select(a):return a[take][keep[take]].reshape(-1,n)
        v=evaluate(select(y), select(pop),select(gdp), fixed_rank=None if ranks is None else select(ranks))
        # For a constant signal the gradient is *exactly* zero. Keep
        # undefined relative indices undefined at non-positive ERS.
        same=np.ptp(select(y),axis=1)==0
        for k in ('SII','CI','CI_disadvantage'):
            v[k][same & np.isfinite(v[k])]=0.
        for k in ('R_weighted','RII'):
            v[k][same & np.isfinite(v[k])]=1.
        for k in out:out[k][take]=v[k]
    return out

def _bounds(v):
    a=v[np.isfinite(v)]
    return (*np.quantile(a,[.025,.975]),len(a)) if len(a) else (np.nan,np.nan,0)

def _summary(vec):
    c,t=np.split(vec[1:],2)
    cl,ch,nc=_bounds(c);ul,uh,nt=_bounds(t)
    # Replicates with a positive denominator cannot identify an undefined central ratio.
    if not np.isfinite(vec[0]): cl=ch=ul=uh=np.nan
    return dict(estimate=vec[0],conditional_low=cl,conditional_high=ch,total_low=ul,total_high=uh,
                n_conditional=nc,n_propagated=nt)

def _trends(years,v):
    # Complete time series for each replicate, no silent changing of trend duration.
    x=_array(years); z=x-x.mean()
    i,j=np.triu_indices(len(x),1)
    slope=(z@v)/(z@z)
    sen=np.median((v[j]-v[i])/(x[j]-x[i])[:,None],axis=0)
    point=fit_trend(x,v[:,0]) if np.isfinite(v[:,0]).all() else {}
    return dict(**point,**{"change_"+k:a for k,a in _summary(v[-1]-v[0]).items()},**{'ols_'+k:a for k,a in _summary(slope).items()},
                **{'sen_'+k:a for k,a in _summary(sen).items()})

def conservative_draws(post):
    """Local posterior shifts around the *marginal* P05, for the Stage 1 random-slope model.

    Conditional P05 log RR for a latent mean and variance draw is logRR_fixed
    -1.64485*sqrt(gamma)*abs(signal). Recenter deviations at the marginal log BPRF.
    Does not mistake a single predictive realization for a quantile. External nested
    predictions may be passed instead. A fixed signal is used for the random slope
    unless signal_draws are already incorporated in the fixed posterior.
    """
    from scipy.special import ndtri
    fixed=np.log(_array(post.draws_no_het))
    gamma=_array(post.gamma_draws).reshape(-1,1)
    beta=_array(post.beta_draws).reshape(len(fixed),-1)[:,0,None]
    require((np.abs(beta)>1e-12).all(),'need explicit BPRF draws at zero slope')
    signal=fixed/beta
    q=fixed+ndtri(.05)*np.sqrt(gamma)*np.abs(signal)
    return _array(post.bprf)*np.exp(q-np.median(q,axis=0))

def translate(panel,post,p85,*,n=1000,seed=2026,heterogeneity=False,bprf_draws=None,
              scenarios=SCENARIOS,rank_modes=('rerank','fixed'),exclude=(),exposure='triangular',
              exclude_imputed=False):
    """Produce annual and trend frames; rows=joint replicates, columns=grid for input RR.

    Point RR and conditional CI use supplied central curves. Across countries, years,
    policy scenarios and tracks retain paired country counts and exposure draws.
    The bounded exposure model is an assumption, not a published WHO sampling law.
    """
    df=_panel(panel);grid=_array(post.grid);rng=np.random.default_rng(seed)
    require(len(grid)>1 and grid.ndim==1 and np.isfinite(grid).all() and (np.diff(grid)>0).all(),'invalid exposure grid')
    require(grid[0]<p85<=grid[-1] and n>=2 and set(scenarios)<=set(SCENARIOS) and len(scenarios)>0,'bad p85, n or scenario')
    require(set(rank_modes)<={'fixed','rerank'} and len(rank_modes)>0 and exposure in ('triangular','uniform','point'),'unsupported option')
    ids=np.array([k for k in df.iso3.unique() if k not in set(exclude)])
    require(len(ids)>=2,'too few clusters')
    take=rng.integers(len(ids),size=(n,len(ids)))
    national=np.vstack([np.arange(len(ids)),take,take])
    means=_array(post.draws_with_het if heterogeneity else post.draws_no_het)
    require(means.ndim==2 and means.shape[0]>1, 'expected 2D RR draws')
    bdraws=conservative_draws(post) if bprf_draws is None else _array(bprf_draws)
    require(bdraws.shape==means.shape and means.shape[1]==len(grid),'unaligned posterior matrices')
    di=rng.choice(len(means),size=n,replace=n>len(means))
    rows=[];series={};diagnostics=[]
    tracks={}
    for key,point,sample in [('Mean RR',post.mean_rr,means),('BPRF',post.bprf,bdraws)]:
        require(_array(point).shape==grid.shape and np.isfinite(sample).all() and (sample>0).all(),'bad RR output')
        curves=np.vstack([np.tile(point,(n+1,1)),sample[di]])
        require(np.isfinite(curves).all() and (curves>0).all(),'non-positive RR')
        tracks[key]=curves
    years=[]
    for year,f in df.groupby('year',sort=True):
        years.append(year)
        f=f.sort_values('gdp_per_capita',kind='stable').copy()
        f['full_rank']=(f.population.cumsum()-.5*f.population)/f.population.sum()
        f=f.set_index('iso3').reindex(ids)
        present=f.pm25.notna().to_numpy()
        if exclude_imputed:
            require('gdp_imputed_flag' in f,'missing GDP source flag')
            present &= ~f.gdp_imputed_flag.eq(True).to_numpy()
        require(present.sum()>=2,'too few observed countries in a year')
        x=f.pm25.fillna(grid[0]).to_numpy(float)
        xx=np.tile(x,(2*n+1,1))
        active=(f[HIGH]>f[LOW]).to_numpy()
        if active.any() and exposure!='point':
            lo=_array(f[LOW][active]);hi=_array(f[HIGH][active]);shape=(n,active.sum())
            xx[n+1:,active]=(rng.triangular(lo,x[active],hi,shape) if exposure=='triangular' else rng.uniform(lo,hi,shape))
        # Assign the exposure draw before duplicating countries in the bootstrap.
        xx=np.take_along_axis(xx,national,axis=1)
        pop,gdp,fixed=[_array(f[k])[national] for k in ('population','gdp_per_capita','full_rank')]
        diagnostics.append(dict(year=year,n=int(present.sum()),n_above=int(((x>p85)&present).sum()),n_with_bounds=int(active.sum())))
        original={}
        for sc in sorted(scenarios,key=lambda v: v!='observed'):
            keep=present[national]
            z=xx
            if sc=='cap_p85':z=np.minimum(xx,p85)
            if sc=='restrict_p85':
                keep=keep&(xx<=p85);z=np.minimum(xx,p85)
            if sc in TARGETS:z=np.minimum(xx,TARGETS[sc])
            if sc=='uniform5':z=np.full_like(xx,5.)
            for track,curves in tracks.items():
                y=_interp(grid,curves,z,p85 if sc=='loglinear_p85' else None)
                for mode in rank_modes:
                    vals=_frame(y,pop,gdp,fixed if mode=='fixed' else None,keep)
                    for name,v in vals.items():
                        k=(sc,track,mode,NAMES[name])
                        if sc=='observed':original[(track,mode,name)]=v
                        paired={}
                        if (track,mode,name) in original:
                            base=original[(track,mode,name)]
                            delta=base-v
                            pct=np.divide(100*delta,base,out=np.full_like(base,np.nan),where=base>0)
                            for prefix,arr in [('diff_',delta),('reduction_pct_',pct)]:
                                paired.update({prefix+key:val for key,val in _summary(arr).items()})
                        rows.append(dict(scenario=sc,track=track,rank=mode,year=year,metric=k[-1],
                                         n_countries=int(keep[0].sum()),**_summary(v),**paired))
                        series.setdefault(k,[]).append(v)
    trends=[]
    if len(years)>1:
        for (sc,tr,mode,m),v in series.items():
            trends.append(dict(scenario=sc,track=tr,rank=mode,metric=m,**_trends(years,np.array(v))))
    meta=dict(seed=seed,n=n,p85=p85,mean_draws='predictive' if heterogeneity else 'fixed',
              bprf_draws='centered conditional P05' if bprf_draws is None else 'supplied',
              exposure=exposure if any(k['n_with_bounds'] for k in diagnostics) else 'point',
              annual=diagnostics,excluded=list(exclude))
    return pd.DataFrame(rows),pd.DataFrame(trends),meta

