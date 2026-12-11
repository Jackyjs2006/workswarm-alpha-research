"""Explicit session grid, raw data validation and causal split normalization."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


@dataclass
class Panel:
    raw: dict
    fields: dict
    eligible: pd.DataFrame
    splits: pd.DataFrame
    dividends: pd.DataFrame
    audit: dict


def load_panel(path, calendar_path, mode):
    df = pd.read_csv(path)
    required = ['date', 'id', 'open', 'high', 'low', 'close', 'volume', 'eligible', 'split', 'dividend']
    if set(required)-set(df):
        raise ValueError('Missing columns: '+str(set(required)-set(df)))
    if df[required[:2]].isna().any().any() or df.duplicated(['date','id']).any():
        raise ValueError('Missing/duplicate session-security key')
    df['date'] = pd.to_datetime(df.date, errors='raise')
    if mode not in {'synthetic', 'limited_market'}:
        raise ValueError('Full empirical adapter is not approved; supported modes: synthetic, limited_market')
    dates = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(calendar_path)['date']))
    if not dates.is_monotonic_increasing or dates.has_duplicates or len(dates)<3:
        raise ValueError('Calendar must be sorted, unique and contain >=3 sessions')
    if not df.date.isin(dates).all():
        raise ValueError('Observation outside explicit session calendar')
    ids = sorted(df.id.unique())
    for c in required[2:]:
        df[c] = pd.to_numeric(df[c], errors='raise')
        if np.isinf(df[c]).any():
            raise ValueError('Infinite input '+c)
    prices = df[['open','high','low','close']]
    if ((prices<=0)&prices.notna()).any().any() or (df.volume.dropna()<0).any():
        raise ValueError('Nonpositive price or negative share volume')
    complete = prices.notna().all(axis=1)
    bad = (df.high < prices.max(axis=1)) | (df.low > prices.min(axis=1))
    if (bad & complete).any():
        raise ValueError('Invalid OHLC range')
    if not df.eligible.isin([0,1]).all() or not (df.split>0).all() or not (df.dividend>=0).all():
        raise ValueError('Invalid eligibility, split or distribution; explicit event values required')
    def wide(c):
        return df.pivot(index='date',columns='id',values=c).reindex(index=dates,columns=ids)
    raw = {c:wide(c) for c in ['open','high','low','close','volume']}
    eligible = wide('eligible').eq(1)
    # Missing observations are unavailable, not extra sessions or backfilled zeros.
    eligible &= raw['close'].notna() & raw['volume'].gt(0)
    split, dividend = wide('split'), wide('dividend')
    observed = raw['close'].notna()
    # Absent event cells on absent observations are neutral for factor accumulation;
    # returns/trades touching those observations remain unavailable or blocked.
    cumulative = split.fillna(1).cumprod()
    fields = {c:(v/cumulative if c=='volume' else v*cumulative) for c,v in raw.items()}
    fields['returns'] = (raw['close']*split+dividend*split)/raw['close'].shift(1)-1
    audit = {'mode':mode,'rows':len(df),'sessions':len(dates),'securities':len(ids),
             'missing_grid_cells':int((~observed).sum().sum()),
             'missing_ohlcv_values':int(df[['open','high','low','close','volume']].isna().sum().sum()),
             'eligible_cells':int(eligible.sum().sum()),'zero_volume_rows':int(df.volume.eq(0).sum()),
             'split_events':int((df.split!=1).sum()),'cash_distributions':int((df.dividend>0).sum()),
             'feature_units':'inception-share units, causal cumulative splits; no future anchor',
             'terminal_policy':'missing held-position exit blocks portfolio; no silent zero return',
             'eligibility_policy':'input historical flag AND current finite close AND positive volume'}
    return Panel(raw,fields,eligible,split,dividend,audit)


def forward_returns(panel, horizon=1, delay=1):
    """Signal t enters open(t+delay), exits open(t+delay+horizon).

    Splits and cash distributions are applied over (entry,exit]. Cash is not
    reinvested intra-horizon. Ex-date cash is assumed accrued at that open.
    """
    if type(horizon) is not int or horizon<1 or type(delay) is not int or delay<1:
        raise ValueError('Positive integer horizons/delays required')
    op = panel.raw['open']; out = op*np.nan
    count=len(op)-delay-horizon
    if count<=0:return out
    prices=op.to_numpy();splits=panel.splits.to_numpy();divs=panel.dividends.to_numpy()
    shares=np.ones((count,op.shape[1]));cash=np.zeros_like(shares)
    entry=prices[delay:delay+count];valid=np.isfinite(entry)
    for offset in range(1,horizon+1):
        a=delay+offset;s=splits[a:a+count];div=divs[a:a+count]
        valid &= np.isfinite(s)&np.isfinite(div)&np.isfinite(prices[a:a+count])
        shares*=s;cash+=shares*div
    vals=(shares*prices[delay+horizon:delay+horizon+count]+cash)/entry-1
    out.iloc[:count]=np.where(valid,vals,np.nan)
    return out
