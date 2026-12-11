import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from .data import Panel,load_panel,forward_returns
from .expression import Expression,FormulaError
from .portfolio import ledger
from .statistics import ic_series,uncertainty,contrast,holm,equal_weight_reference
from .reference import evaluate,rank_ic


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hash():
    h=hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob('*.py')):
        h.update(p.name.encode());h.update(p.read_bytes())
    return h.hexdigest()


def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,(np.integer,)):return int(x)
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    return x


def write_json(path,x):Path(path).write_text(json.dumps(clean(x),indent=2,allow_nan=False)+'\n')


def verify_run(out):
    out=Path(out);meta=json.loads((out/'manifest.json').read_text())
    if meta['code_sha256']!=code_hash():raise ValueError('Code changed: refuse stale verification/cache')
    for name,digest in meta['file_hashes'].items():
        if sha(out/name)!=digest:raise ValueError('Output changed: '+name)
    # Relative artifact paths make a copied public example independently checkable.
    panel=load_panel(out/'inputs.csv',out/'sessions.csv',meta['config']['mode'])
    eligible=panel.eligible
    checks=[]
    for f in meta['formulas']:
        key=f['key']; actual=pd.read_csv(out/f'{key}_signal.csv',index_col=0,parse_dates=True,float_precision='round_trip')
        expected=evaluate(f['normalized_expression'],panel.fields,eligible)
        np.testing.assert_allclose(actual.to_numpy(),expected.to_numpy(),rtol=1e-8,atol=1e-10,equal_nan=True)
        n=int(np.isfinite(expected).sum().sum());diff=np.nanmax(abs(actual.to_numpy()-expected.to_numpy())) if n else 0
        # Independent rank IC using saved target, with direct per-date standard-library arithmetic.
        target=pd.read_csv(out/'target_h1.csv',index_col=0,parse_dates=True,float_precision='round_trip')
        saved=pd.read_csv(out/f'{key}_ic.csv',index_col=0,parse_dates=True)
        expected_ic=[rank_ic(actual.iloc[t].tolist(),target.iloc[t].tolist(),meta['config']['minimum_securities']) for t in range(len(actual))]
        np.testing.assert_allclose(saved.rank_ic,expected_ic,atol=1e-10,rtol=1e-8,equal_nan=True)
        j=np.argwhere(np.isfinite(expected.to_numpy()))
        example=None
        if len(j):
            t,c=j[-1];example={'date':str(expected.index[t].date()),'id':str(expected.columns[c]),
              'reference':float(expected.iloc[t,c]),'computed':float(actual.iloc[t,c])}
        checks.append({'formula':key,'finite_cells':n,'max_absolute_error':float(diff),'example':example,'formula_pass':True,'daily_rank_ic_pass':True})
    result={'status':'PASS','method':'independent scalar AST interpreter + standard-library ranks and Pearson; same normalized expression and validated adapter',
            'tolerances':{'atol':1e-10,'rtol':1e-8},'checks':checks,
            'limits':'Adapter and ledger separately tested on known-answer cases; scalar formula checker is not an independent data vendor.'}
    write_json(out/'independent_check.json',result)
    print(json.dumps(clean(result),indent=2))
    return result


def run(config_path,out_path,query=None,expression=None,source=None,start=None,end=None):
    cfg=json.loads(Path(config_path).read_text());out=Path(out_path);engine_hash=code_hash()
    if out.exists() and any(out.iterdir()):raise ValueError('Output folder must be new or empty')
    registry=json.loads(Path(cfg['registry']).read_text())
    formulas=[registry[k]|{'key':k} for k in cfg['formulas']]
    if expression:
        if not source:raise ValueError('Custom expression requires --source attribution/location')
        formulas=[f for f in formulas if f['key']!='custom']+[{'key':'custom','name':'User expression',
         'source_expression':expression,'normalized_expression':expression,'source_url':source,
         'source_location':'user-supplied, source interpretation not independently certified',
         'checked_formula_version_date':cfg.get('custom_publication_date','unknown')}]
        query='custom'
    if query and query not in [f['key'] for f in formulas]:
        if query not in registry:raise ValueError('Unknown query formula')
        formulas.append(registry[query]|{'key':query})
    expressions={f['key']:Expression(f['normalized_expression']) for f in formulas}
    panel=load_panel(cfg['data'],cfg['calendar'],cfg['mode'])
    if panel.audit['sessions']<max(e.history for e in expressions.values())+2:
        raise ValueError('Insufficient sessions for declared warm-up and target')
    if cfg['minimum_securities']<3:raise ValueError('IC needs at least 3 securities')
    index = panel.eligible.index
    start_date = pd.Timestamp(start or cfg.get('evaluation_start', index[0]))
    end_date = pd.Timestamp(end or cfg.get('evaluation_end', index[-1]))
    if (pd.isna(start_date) or pd.isna(end_date) or start_date.tz is not None
            or end_date.tz is not None or not index[0]<=start_date<=end_date<=index[-1]):
        raise ValueError('Evaluation dates must be ordered and within supplied calendar coverage')
    price_window = (index >= start_date) & (index <= end_date)
    if price_window.sum() < 3:
        raise ValueError('Evaluation window needs at least three sessions for the next-open target')
    cfg.update(evaluation_start=str(start_date.date()),evaluation_end=str(end_date.date()))
    exit_dates = pd.Series(index,index=index)
    def evaluated_target(horizon=1, delay=1):
        mask = (index>=start_date) & (exit_dates.shift(-(horizon+delay))<=end_date)
        return forward_returns(panel,horizon,delay).where(mask,axis=0)
    ledger_panel = Panel(
        raw={'open':panel.raw['open'].loc[:end_date]}, fields={},
        eligible=panel.eligible.loc[:end_date], splits=panel.splits.loc[:end_date],
        dividends=panel.dividends.loc[:end_date], audit={},
    )
    out.mkdir(parents=True,exist_ok=True)
    (out/'inputs.csv').write_bytes(Path(cfg['data']).read_bytes())
    (out/'sessions.csv').write_bytes(Path(cfg['calendar']).read_bytes())
    write_json(out/'config.json',cfg);write_json(out/'data_audit.json',panel.audit)
    scores={k:e.calculate(panel.fields,panel.eligible) for k,e in expressions.items()}
    # The same complete stock-date cohort for all common-coverage formula comparisons.
    common=panel.eligible.copy()
    for x in scores.values():common &= x.notna()
    target=evaluated_target()
    profiles=[];summary=[];ic_all={};native_all={};contrasts={};uncertainty_rows=[];portfolio_summary=[]
    split=pd.Timestamp(cfg['era_split']);min_era=cfg.get('minimum_era_dates',252)
    eval_mask=(target.index>=start_date) & (target.index<=end_date)
    # Re-save the actual evaluated targets, including the predeclared start mask.
    target.to_csv(out/'target_h1.csv',index_label='date')
    for f in formulas:
        k=f['key'];score=scores[k];score.to_csv(out/f'{k}_signal.csv',index_label='date')
        native=ic_series(score,target,cfg['minimum_securities']);native_all[k]=native
        common_ic=ic_series(score.where(common),target,cfg['minimum_securities']);ic_all[k]=common_ic
        native['common_rank_ic']=common_ic.rank_ic
        native['rolling_252_rank_ic']=native.rank_ic.rolling(252,min_periods=126).mean()
        native.to_csv(out/f'{k}_ic.csv',index_label='date')
        native.groupby(native.index.year)[['rank_ic','pearson_ic','n']].mean().to_csv(out/f'{k}_annual.csv',index_label='year')
        u=uncertainty(native.rank_ic,**cfg['bootstrap']);cu=uncertainty(common_ic.rank_ic,**cfg['bootstrap'])
        # Purge outcomes crossing the era boundary. Source cutoff applies only to market data.
        exits=pd.Series(target.index,index=target.index).shift(-2)
        publication=pd.Timestamp(f['checked_formula_version_date']) if f.get('checked_formula_version_date') not in [None,'unknown'] else None
        available=pd.Series(True,index=score.index)
        if cfg['mode']=='limited_market':
            available=available & (score.index>=publication) if publication else available & False
        early=native.rank_ic.where((score.index<split)&(exits<split)&available).dropna()
        late=native.rank_ic.where((score.index>=split)&available).dropna()
        c=contrast(early,late,**cfg['bootstrap']) if min(len(early),len(late))>=min_era else {
         'difference':None,'p':None,'n_early':len(early),'n_late':len(late),'status':'INSUFFICIENT_HISTORY'}
        contrasts[k]=c
        summary.append({'formula':k,'mean_rank_ic':u['mean'],'ic_low':u['low'],'ic_high':u['high'],'raw_p':u['p'],
         'valid_ic_dates':u['n'],'common_mean_rank_ic':cu['mean'],'common_dates':cu['n'],
         'early_mean':early.mean(),'late_mean':late.mean(),'late_minus_early':c['difference'],
         'era_status':c.get('status','SYNTHETIC_CONTROL' if cfg['mode']=='synthetic' else 'DESCRIPTIVE_POST_PUBLICATION'),
         'first_valid_signal':str(score.dropna(how='all').index.min().date()),'minimum_history':expressions[k].history,
         'signal_coverage':float(score.notna().sum().sum()/max(1,panel.eligible.sum().sum()))})
        for block in [5,20,60]:
            uu=uncertainty(native.rank_ic,**(cfg['bootstrap']|{'block':block}))
            uncertainty_rows.append({'formula':k,'block':block,**uu})
        for h,d in [(h,1) for h in cfg['horizons']]+[(1,d) for d in cfg['delays'] if d!=1]:
            ret=evaluated_target(h,d)
            ic=ic_series(score,ret,cfg['minimum_securities'])
            profiles.append({'formula':k,'horizon':h,'entry_delay':d,'mean_rank_ic':ic.rank_ic.mean(),'valid_dates':int(ic.rank_ic.notna().sum())})
        # Portfolios start only at the approved evaluation start. Warm-up remains historical.
        trading_score=score.where(eval_mask[:,None].repeat(score.shape[1],axis=1)).loc[:end_date]
        for bps in cfg['cost_bps']:
            for borrow in cfg.get('borrow_rates',[0]):
                name=f'{k}_cost{bps}_borrow{borrow:g}'
                try:
                    daily,trades=ledger(ledger_panel,trading_score,bps,borrow)
                    # All scenarios are measured, detailed ledgers retained for
                    # gross and the base 10-bps case; others can be reproduced.
                    if bps in [0,10] and borrow==0:
                        daily.to_csv(out/f'{name}_ledger.csv',index=False)
                        trades.to_csv(out/f'{name}_trades.csv',index=False)
                    wealth=daily.nav;ret=daily['return'];dd=(wealth/wealth.cummax().clip(lower=1)-1).min()
                    portfolio_summary.append({'formula':k,'bps':bps,'annual_borrow':borrow,'status':'OK',
                       'terminal_wealth':wealth.iloc[-1],'mean_daily_return':ret.mean(),'annualized_volatility':ret.std()*np.sqrt(252),
                       'scaled_sharpe':ret.mean()/ret.std()*np.sqrt(252) if ret.std()>0 else None,
                       'max_drawdown':dd,'total_traded_fraction':daily.traded_fraction.sum(),'total_fees':daily.fee.sum(),
                       'final_cash':daily.cash.iloc[-1],'final_gross_exposure':daily.gross_exposure.iloc[-1]})
                except ValueError as e:
                    portfolio_summary.append({'formula':k,'bps':bps,'annual_borrow':borrow,'status':'BLOCKED','reason':str(e)})
    s=pd.DataFrame(summary);adj=holm(dict(zip(s.formula,s.raw_p)))
    c_adj=holm({k:v.get('p') for k,v in contrasts.items()})
    s['holm_mean_p']=s.formula.map(adj);s['holm_contrast_p']=s.formula.map(c_adj)
    s.to_csv(out/'summary.csv',index=False)
    pd.DataFrame(profiles).to_csv(out/'horizon_and_lag.csv',index=False)
    pd.DataFrame(uncertainty_rows).to_csv(out/'block_sensitivity.csv',index=False)
    pd.DataFrame(portfolio_summary).to_csv(out/'portfolio_summary.csv',index=False)
    write_json(out/'era_contrasts.json',contrasts)
    # Same-universe equal-weight buy-and-hold-free daily target return reference.
    equal_weight=equal_weight_reference(target,common,cfg['minimum_securities'])
    equal_weight.to_csv(out/'equal_weight_reference.csv',index_label='date',header=['one_day_return'])
    comparisons=[]
    if query:
        for k in scores:
            if k==query:continue
            diff=ic_all[query].rank_ic-ic_all[k].rank_ic
            comparisons.append({'query':query,'benchmark':k,**uncertainty(diff,**cfg['bootstrap'])})
    pd.DataFrame(comparisons,columns=['query','benchmark','mean','low','high','p','n']).to_csv(out/'comparisons.csv',index=False)
    input_hashes={'data':sha(cfg['data']),'calendar':sha(cfg['calendar']),'config':sha(config_path),'registry':sha(cfg['registry'])}
    if code_hash()!=engine_hash:raise ValueError('Code changed during run; preserve this attempt and use a new folder')
    meta={'status':'VERIFIED_SYNTHETIC_WORKFLOW' if cfg['mode']=='synthetic' else 'LIMITED_MARKET_DEMONSTRATION',
      'created_utc':datetime.now(timezone.utc).isoformat(),'python':platform.python_version(),'argv':sys.argv,
      'code_sha256':code_hash(),'input_hashes':input_hashes,'config':cfg,'formulas':formulas,'query':query,
      'protocol':'close-t signal; next-open entry; open(t+2) exit for h1; cash distributions on (entry,exit]; no horizon compounding',
      'portfolio_convention':'pre-cost NAV targets; cost reduces cash; gross may exceed 1 after fees; final liquidation charged',
      'comparison':'all formulas, same complete stock-date cohort; native coverage separately reported; self excluded; no external caches',
      'uncertainty':'equal-date weighting; moving blocks of consecutive available IC observations (calendar gaps compressed); centered null p-values; Holm separate mean/era families; profiles exploratory',
      'file_hashes':{p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()}}
    write_json(out/'manifest.json',meta)
    verify_run(out)
    report=['# Published formula investigation', '',meta['status'],'',
     'Synthetic results test the engine, not market profitability.' if cfg['mode']=='synthetic' else 'Fixed survivor-sample demonstration; broad historical persistence remains unresolved.',
     '', '## Protocol',meta['protocol'],meta['portfolio_convention'],meta['comparison'],'',
     '## Measured results (summary.csv)','```',s.to_string(index=False),'```','',
     '## Source intake']
    for f in formulas:
        report.extend([f"- {f['key']}: `{f['normalized_expression']}`; {f['source_url']}; {f.get('source_location','')}"])
    report.extend(['','## Independent checks','PASS: independent_check.json; scalar formula and daily rank-IC checks. Known-answer timing, events and ledger checks live in tests/.',
     '','## Limits','No universal half-life, causal effect, live investability or longevity ranking is inferred. Bootstrap assumes locally representative time blocks and may miss regime uncertainty. Costs are scenarios; financing rate is zero and borrow availability, impact and capacity are unmodeled. No data-provider entitlement is certified. AlphaForge #36 is a fixed +1 standalone transfer of a dynamic-combination component.',
     '','## Files','See manifest.json for frozen code/input/config hashes; portfolio_summary.csv for all cost scenarios; horizon_and_lag.csv for exploratory horizons/delays; comparisons.csv for matched paired differences; era_contrasts.json for purged eras.'])
    (out/'REPORT.md').write_text('\n'.join(report)+'\n')
    write_json(out/'RUN_COMPLETE.json',{'status':'PASS','manifest_sha256':sha(out/'manifest.json'),
        'verification_sha256':sha(out/'independent_check.json'),'report_sha256':sha(out/'REPORT.md')})
    print(s.to_string(index=False));print('REPORT:',out/'REPORT.md')
    return meta


def main():
    p=argparse.ArgumentParser(description='Published alpha investigation, with independent checks')
    sub=p.add_subparsers(dest='command',required=True)
    r=sub.add_parser('run');r.add_argument('--config',required=True);r.add_argument('--out',required=True)
    r.add_argument('--query');r.add_argument('--expression');r.add_argument('--source')
    r.add_argument('--start',help='First eligible signal date (YYYY-MM-DD)')
    r.add_argument('--end',help='Last permitted return exit and liquidation date (YYYY-MM-DD)')
    v=sub.add_parser('verify');v.add_argument('out')
    a=p.parse_args()
    try:
        if a.command=='verify':verify_run(a.out)
        else:run(a.config,a.out,a.query,a.expression,a.source,a.start,a.end)
    except (ValueError,FormulaError,AssertionError,KeyError,OSError) as e:
        print(json.dumps({'status':'REFUSED_OR_FAILED','reason':str(e)}),file=sys.stderr);return 2
    return 0


if __name__=='__main__':raise SystemExit(main())
