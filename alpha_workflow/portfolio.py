"""Share/cash ledger; trade notional based on pre-cost NAV."""
import numpy as np
import pandas as pd


def weights(score):
    finite=score.dropna()
    w=score*0.0
    q=finite.rank(method='average')-(len(finite)+1)/2
    w.loc[finite.index]=q/q.abs().sum() if q.abs().sum()>0 else 0
    return w.fillna(0)


def ledger(panel, scores, bps=0, borrow=0):
    if not np.isfinite(bps) or not np.isfinite(borrow):
        raise ValueError('Scenario costs must be finite')
    if bps<0 or borrow<0:
        raise ValueError('Negative scenario costs unsupported')
    op=panel.raw['open']; shares=np.zeros(op.shape[1]);cash=1.0;previous=1.0
    opens=op.to_numpy();splits=panel.splits.to_numpy();divs=panel.dividends.to_numpy()
    # Rank whole rows once; cash for all-equal or missing scores. Same weight rule
    # as weights(), but avoids repeated per-session pandas allocation per scenario.
    ranks=scores.rank(axis=1,method='average')
    q=ranks.sub((scores.notna().sum(axis=1)+1)/2,axis=0)
    all_weights=q.div(q.abs().sum(axis=1).replace(0,np.nan),axis=0).fillna(0).to_numpy()
    rows=[]; trades=[]
    for k in range(1,len(op)):
        p = opens[k]
        held = shares != 0
        if held.any() and ((~np.isfinite(p[held])).any() or (~np.isfinite(splits[k][held])).any()):
            raise ValueError(f'Missing held-position exit at {op.index[k].date()}; terminal outcome required')
        if k>1:
            s=splits[k];d=divs[k]
            if held.any() and not np.isfinite(d[held]).all():
                raise ValueError('Missing held-position cash distribution')
            shares[held]*=s[held]
            distribution=float(np.sum(shares[held]*d[held]));cash+=distribution
        else:
            distribution=0.0
        pv=np.where(held,shares*np.nan_to_num(p),0.0)
        # Borrow uses calendar days since previous open and previous marked short notional.
        days=(op.index[k]-op.index[k-1]).days if k>1 else 0
        borrow_cost=short_notional*borrow*days/365 if k>1 else 0.0
        cash-=borrow_cost
        nav=float(cash+pv.sum())
        if not np.isfinite(nav) or nav <= 0:
            raise ValueError(f'Portfolio NAV must be finite and positive before trade on {op.index[k].date()}')
        w=all_weights[k-1] if k<len(op)-1 else np.zeros(op.shape[1])
        active=(w != 0)|held
        if (~np.isfinite(p[active])).any():
            raise ValueError(f'Blocked next-open fill at {op.index[k].date()}')
        target=np.divide(nav*w,p,out=np.zeros_like(w),where=np.isfinite(p)&(p>0))
        delta=target-shares;notional=np.nan_to_num(delta*p);fraction=float(np.abs(notional).sum()/nav)
        fee=float(np.abs(notional).sum()*bps/10000)
        cash-=float(notional.sum())+fee;shares=target
        after=float(cash+np.sum(shares*np.nan_to_num(p)))
        if not np.isfinite(after) or after <= 0:
            raise ValueError(f'Portfolio NAV must be finite and positive after trade on {op.index[k].date()}')
        short_notional=float(np.abs(np.minimum(shares*np.nan_to_num(p),0)).sum())
        for j in np.flatnonzero(delta != 0):
            trades.append({'date':op.index[k].date().isoformat(),'id':op.columns[j], 'delta_shares':delta[j], 'price':p[j], 'notional':notional[j], 'fee':abs(notional[j])*bps/10000})
        rows.append({'date':op.index[k], 'signal_date':op.index[k-1], 'pretrade_nav':nav,'cash':cash,
                     'nav':after,'return':after/previous-1,'traded_fraction':fraction,'fee':fee,
                     'distribution':distribution,'borrow_fee':borrow_cost,
                     'net_exposure':float(np.sum(shares*np.nan_to_num(p))/after),
                     'gross_exposure':float(np.sum(abs(shares*np.nan_to_num(p)))/after)})
        previous=after
    return pd.DataFrame(rows),pd.DataFrame(trades)
