import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from alpha_workflow.expression import Expression,FormulaError
from alpha_workflow.data import load_panel,forward_returns
from alpha_workflow.portfolio import ledger,weights
from alpha_workflow.reference import evaluate,rank_ic
from alpha_workflow.statistics import holm,uncertainty,ic_series


def test_equal_weight_reference_requires_finite_outcome_count():
    from alpha_workflow.statistics import equal_weight_reference
    target = pd.DataFrame([[.1, .2, np.nan, np.inf], [.1, .2, .3, 9], [.1, .2, .3, .4]])
    common = pd.DataFrame([[True]*4, [True, True, True, False], [True, True, False, False]])
    actual = equal_weight_reference(target, common, minimum=3)
    assert np.isnan(actual.iloc[0])  # Four signals, only two finite outcomes.
    assert actual.iloc[1] == pytest.approx(.2)  # Exclude the non-common security.
    assert np.isnan(actual.iloc[2])  # Four outcomes, only two common securities.


@pytest.fixture
def panel(tmp_path):
    dates=pd.bdate_range('2020-01-02',periods=40)
    rng=np.random.default_rng(78);rows=[]
    for t,d in enumerate(dates):
        for j in range(4):
            o=20+3*rng.random()+.1*t;c=o+2*rng.random()-1
            rows.append({'date':str(d.date()),'id':str(j),'open':o,'close':c,
              'high':max(o,c)+1,'low':min(o,c)-1,'volume':int(rng.integers(100,200)),
              'split':1,'dividend':0,'eligible':1})
    df=pd.DataFrame(rows);p=tmp_path/'panel.csv';cal=tmp_path/'sessions.csv'
    df.to_csv(p,index=False);pd.DataFrame({'date':dates}).to_csv(cal,index=False)
    return load_panel(p,cal,'synthetic'),df,p,cal


@pytest.mark.parametrize('text',[
 '__import__("os")','open.__class__','open[0]','vwap','SignedPower(close,2)',
 'delay(close,-1)','delay(close,1.5)','mean(close,0)','correlation(close,volume,1)',
 'rank(close,volume)','rank(x=close)','close ^ 2','close ** .5','1e999','True',
 '[x for x in close]','(lambda:1)()','where(close,open)','IndNeutralize(close,industry)'])
def test_refusals(text):
    with pytest.raises(FormulaError):Expression(text)


def test_complexity():
    with pytest.raises(FormulaError):Expression('rank('*30+'close'+')'*30)


def test_rank_ties_and_axes(panel):
    p,*_=panel;p.fields['close'].iloc[0]=[2,2,5,np.nan]
    x=Expression('rank(close)').calculate(p.fields,p.eligible)
    np.testing.assert_allclose(x.iloc[0],[.5,.5,1,np.nan],equal_nan=True)


def test_constant_moments_and_domains(panel):
    p,*_=panel;p.fields['close'][:]=2;p.fields['volume'][:]=3
    assert Expression('covariance(close,volume,3)').calculate(p.fields,p.eligible).iloc[-1,0]==0
    assert np.isnan(Expression('correlation(close,volume,3)').calculate(p.fields,p.eligible).iloc[-1,0])
    assert Expression('close/(volume-volume)').calculate(p.fields,p.eligible).isna().all().all()
    assert Expression('log(close-close)').calculate(p.fields,p.eligible).isna().all().all()


def test_ts_rank_argmax_std_cov(panel):
    p,*_=panel;p.fields['close'].iloc[:3,0]=[2,2,1];p.fields['volume'].iloc[:3,0]=[2,4,6]
    assert Expression('ts_rank(close,3)').calculate(p.fields,p.eligible).iloc[2,0]==1
    assert Expression('ts_argmax(close,3)').calculate(p.fields,p.eligible).iloc[2,0]==1
    p.fields['close'].iloc[:3,0]=[1,2,3]
    assert Expression('stddev(close,3)').calculate(p.fields,p.eligible).iloc[2,0]==1
    assert Expression('covariance(close,volume,3)').calculate(p.fields,p.eligible).iloc[2,0]==2


@pytest.mark.parametrize('key',['a12','a33','a101','a6','a2','a3','a4','a9','a1','af36'])
def test_independent_formulas_and_no_mutation(panel,key):
    p,*_=panel;f=json.loads(Path('configs/registry.json').read_text())[key]
    before=copy.deepcopy(p.fields)
    exp=Expression(f['normalized_expression']);actual=exp.calculate(p.fields,p.eligible)
    ref=evaluate(f['normalized_expression'],p.fields,p.eligible)
    np.testing.assert_allclose(actual,ref,atol=1e-10,rtol=1e-8,equal_nan=True)
    assert actual.iloc[:exp.history-1].isna().all().all()
    assert actual.iloc[exp.history-1].notna().any()
    for k in before:pd.testing.assert_frame_equal(before[k],p.fields[k])


def test_nearly_constant_correlation(panel):
    p,*_=panel;p.fields['close'].iloc[:10,0]=1e8+np.arange(10)*1e-5
    p.fields['volume'].iloc[:10,0]=np.arange(10)
    x=Expression('correlation(close,volume,10)').calculate(p.fields,p.eligible).iloc[9,0]
    assert x==pytest.approx(1,abs=1e-6)


def test_constant_decimal_ranks_are_not_roundoff_variance(panel):
    p,*_=panel;p.fields['close'][:]=2/3;p.fields['volume'][:]=1/3
    assert Expression('correlation(close,volume,10)').calculate(p.fields,p.eligible).iloc[-1].isna().all()
    assert Expression('covariance(close,volume,10)').calculate(p.fields,p.eligible).iloc[-1].eq(0).all()


def test_constant_decimal_ic_is_missing():
    a=pd.DataFrame([[2/3]*12]);b=pd.DataFrame([list(range(12))])
    x=ic_series(a,b)
    assert x.rank_ic.isna().all() and x.pearson_ic.isna().all()


def test_missing_history_and_historical_eligibility(panel):
    p,*_=panel;p.eligible.iloc[4,0]=False
    result=Expression('rank(close)').calculate(p.fields,p.eligible)
    assert np.isnan(result.iloc[4,0]);assert result.iloc[4,1:].max()==1
    result=Expression('mean(rank(close),3)').calculate(p.fields,p.eligible)
    assert result.iloc[4:7,0].isna().all();assert np.isfinite(result.iloc[7,0])


@pytest.mark.parametrize('kind',['duplicate','range','negative','infinity','eligibility','split','off_calendar'])
def test_invalid_data(panel,kind):
    _,df,p,cal=panel
    if kind=='duplicate':df=pd.concat([df,df.iloc[:1]])
    if kind=='range':df.loc[0,'high']=1
    if kind=='negative':df.loc[0,'volume']=-1
    if kind=='infinity':df.loc[0,'open']=np.inf
    if kind=='eligibility':df.loc[0,'eligible']=2
    if kind=='split':df.loc[0,'split']=0
    if kind=='off_calendar':df.loc[0,'date']='2019-01-01'
    df.to_csv(p,index=False)
    with pytest.raises(ValueError):load_panel(p,cal,'synthetic')


def test_missing_session_does_not_compress(panel):
    _,df,p,cal=panel;df=df.drop(index=4);df.to_csv(p,index=False)
    q=load_panel(p,cal,'synthetic');r=Expression('mean(close,3)').calculate(q.fields,q.eligible)
    assert len(r)==40;assert r.iloc[1:4,0].isna().all()


def test_signal_and_return_timing(panel):
    p,*_=panel;x=forward_returns(p)
    expected=p.raw['open'].iloc[2]/p.raw['open'].iloc[1]-1
    np.testing.assert_allclose(x.iloc[0],expected,atol=1e-14)
    assert x.iloc[-2:].isna().all().all()
    s=Expression('rank(close)').calculate(p.fields,p.eligible)
    daily,trades=ledger(p,s)
    assert str(daily.iloc[0].signal_date.date())=='2020-01-02'
    assert str(daily.iloc[0].date.date())=='2020-01-03'
    assert trades.date.min()=='2020-01-03'


def test_future_data_and_corporate_action_invariance(panel):
    p,df,path,cal=panel;cut=p.eligible.index[20]
    before=Expression('correlation(rank(open),rank(volume),10)').calculate(p.fields,p.eligible)
    s=Expression('rank(close)').calculate(p.fields,p.eligible);base,_=ledger(p,s,10)
    dates=pd.to_datetime(df.date);future=dates>cut
    for c in ['open','high','low','close']:df.loc[future,c]*=2
    df.loc[future,'volume']*=3
    # Future split/distribution appended: prior normalization and completed trades unchanged.
    df.loc[future & (df.id=='0') & (dates==p.eligible.index[25]),'split']=2
    df.loc[future & (df.id=='1') & (dates==p.eligible.index[27]),'dividend']=1
    df.to_csv(path,index=False);q=load_panel(path,cal,'synthetic')
    after=Expression('correlation(rank(open),rank(volume),10)').calculate(q.fields,q.eligible)
    pd.testing.assert_frame_equal(before.loc[:cut],after.loc[:cut])
    for k in p.fields:pd.testing.assert_frame_equal(p.fields[k].loc[:cut],q.fields[k].loc[:cut])
    other,_=ledger(q,Expression('rank(close)').calculate(q.fields,q.eligible),10)
    pd.testing.assert_frame_equal(base[base.date<=cut],other[other.date<=cut])
    y1,y2=forward_returns(p),forward_returns(q)
    pd.testing.assert_frame_equal(y1.iloc[:19],y2.iloc[:19])


def test_cost_ledger_known_answer(panel):
    p,*_=panel
    for name in ['open','high','low','close']:p.raw[name][:]=100
    p.eligible.iloc[:]=True
    s=p.raw['open']*np.nan
    s.iloc[0]=[0,1,np.nan,np.nan] # -0.5/+0.5, initial notional 1
    # One held interval: long rises 10%, short drops 10%; then cash.
    p.raw['open'].iloc[2:,0]=90;p.raw['open'].iloc[2:,1]=110
    daily,trades=ledger(p,s,10)
    assert daily.iloc[0].nav==pytest.approx(.999)
    # At exit: -0.005*90 + .005*110 = .1, cash .999; liquidation costs .001.
    assert daily.iloc[1].pretrade_nav==pytest.approx(1.099)
    assert daily.iloc[1].fee==pytest.approx(.001)
    assert daily.iloc[1].nav==pytest.approx(1.098)
    assert daily.iloc[-1].cash==pytest.approx(1.098)
    assert trades.fee.sum()==pytest.approx(.002)
    assert daily.iloc[-1].gross_exposure==0


def test_drifted_rebalance_not_target_difference(panel):
    p,*_=panel;p.raw['open'][:]=100
    p.raw['open'].iloc[2:,0]=90;p.raw['open'].iloc[2:,1]=110
    s=p.raw['open']*np.nan;s.iloc[:2]=[0,1,np.nan,np.nan]
    d,_=ledger(p,s,0)
    # NAV 1.1: target notionals -.55,+.55 vs -.45,+.55 -> trade .10.
    assert d.iloc[1].traded_fraction==pytest.approx(.1/1.1)
    assert d.iloc[1].cash==pytest.approx(1.1)


def test_split_dividend_targets_and_cash(panel):
    p,*_=panel
    p.raw['open'][:]=100;p.splits[:]=1;p.dividends[:]=0
    p.raw['open'].iloc[2:,1]=50;p.splits.iloc[2,1]=2;p.dividends.iloc[2,1]=1
    assert forward_returns(p).iloc[0,1]==pytest.approx(.02)
    s=p.raw['open']*np.nan;s.iloc[0]=[0,1,np.nan,np.nan]
    d,_=ledger(p,s)
    assert d.iloc[1].distribution==pytest.approx(.01)
    assert d.iloc[-1].cash==pytest.approx(1.01)


def test_missing_delisting_exit_blocks(panel):
    p,*_=panel;s=p.raw['open']*np.nan;s.iloc[0]=[0,1,np.nan,np.nan]
    p.raw['open'].iloc[2,1]=np.nan
    with pytest.raises(ValueError,match='Missing held-position exit'):ledger(p,s)
    assert np.isnan(forward_returns(p).iloc[0,1])


def test_adjustment_algebra_and_101_constant(panel):
    p,*_=panel;q=copy.deepcopy(p)
    for c in ['open','high','low','close']:q.fields[c].iloc[:,0]*=.5
    q.fields['volume'].iloc[:,0]*=2
    r=json.loads(Path('configs/registry.json').read_text())
    for key in ['a2','a33','a6','af36']:
        e=Expression(r[key]['normalized_expression'])
        np.testing.assert_allclose(e.calculate(p.fields,p.eligible),e.calculate(q.fields,q.eligible),atol=1e-9,rtol=1e-8,equal_nan=True)
    e=Expression(r['a101']['normalized_expression'])
    assert not np.allclose(e.calculate(p.fields,p.eligible).iloc[:,0],e.calculate(q.fields,q.eligible).iloc[:,0],atol=1e-10,rtol=1e-8)
    e=Expression(r['a12']['normalized_expression'])
    assert not np.allclose(e.calculate(p.fields,p.eligible).iloc[1:,0],e.calculate(q.fields,q.eligible).iloc[1:,0])


def test_statistics_known_cases():
    assert rank_ic([1,2,3],[3,2,1])==pytest.approx(-1)
    assert np.isnan(rank_ic([1,1,1],[1,2,3]))
    assert holm({'a':.01,'b':.04,'c':.03})=={'a':.03,'c':.06,'b':.06}
    a=uncertainty([.5]*20,block=5,reps=99,seed=3)
    assert a['mean']==a['low']==a['high']==.5
    assert a['p']==.01
    assert weights(pd.Series([1,1,1])).eq(0).all()


def test_fractional_shares_preserve_notional_and_missing_exit_policy(panel):
    model, *_ = panel
    prices = model.raw['open']
    prices[:] = 1e16
    prices.iloc[2:, 1] = 1.2e16
    scores = prices * np.nan
    scores.iloc[0] = [0, 1, np.nan, np.nan]
    daily, trades = ledger(model, scores)
    # Half the capital is long a security gaining 20%, with an unchanged short.
    assert daily.iloc[-1].nav == pytest.approx(1.10)
    assert len(trades) == 4
    prices.iloc[2, 1] = np.nan
    with pytest.raises(ValueError, match='Missing held-position exit'):
        ledger(model, scores)


def test_liquidation_cannot_report_zero_nav_as_success(panel):
    model, *_ = panel
    prices = model.raw['open']
    prices[:] = 100
    scores = prices * np.nan
    scores.iloc[-3] = [0, 1, np.nan, np.nan]
    # At a flat price, entry and liquidation each cost half the initial NAV.
    with pytest.raises(ValueError, match='after trade'):
        ledger(model, scores, bps=5000)


@pytest.mark.parametrize('fee,borrow', [(np.nan, 0), (0, np.inf)])
def test_nonfinite_scenario_cost_is_refused(panel, fee, borrow):
    model, *_ = panel
    with pytest.raises(ValueError, match='finite'):
        ledger(model, model.raw['open'], fee, borrow)
