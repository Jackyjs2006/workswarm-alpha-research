import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from alpha_workflow.expression import Expression
from alpha_workflow.data import Panel,forward_returns
from alpha_workflow.portfolio import ledger
r=json.loads(Path('configs/registry.json').read_text());checks=[]
def check(name,expected,computed):
 a=np.asarray(expected,float);b=np.asarray(computed,float);passed=bool(np.allclose(a,b,atol=1e-10,rtol=1e-8,equal_nan=True));assert passed,(name,a,b)
 checks.append({'name':name,'expected':a.tolist(),'computed':b.tolist(),'pass':passed})
def make(fields):
 return {k:pd.DataFrame(v,dtype=float) for k,v in fields.items()}
f=make({'close':[[10.4,19,51.5],[10.9,19.5,52]],'volume':[[150,210,320],[130,240,330]]});e=pd.DataFrame(True,index=range(2),columns=range(3))
check('Alpha101 #12 hand arithmetic',[.5,-.5,-.5],Expression(r['a12']['normalized_expression']).calculate(f,e).iloc[-1])
f=make({'open':[[10,20,30]],'close':[[12,20,24]]});e=pd.DataFrame(True,index=[0],columns=range(3))
check('Alpha101 #33 hand ranks',[1/3,2/3,1],Expression(r['a33']['normalized_expression']).calculate(f,e).iloc[-1])
f=make({'open':[[10.4]],'close':[[10.9]],'high':[[11]],'low':[[10]]});e=pd.DataFrame([[True]])
check('Alpha101 #101 fixed epsilon',.5/1.001,Expression(r['a101']['normalized_expression']).calculate(f,e).iloc[0,0])
f=make({'open':[[i] for i in range(1,11)],'volume':[[i] for i in range(10,0,-1)]});e=pd.DataFrame(True,index=range(10),columns=[0])
check('Alpha101 #6 inverse correlation',1,Expression(r['a6']['normalized_expression']).calculate(f,e).iloc[-1,0])
# Complete two-security initial-entry, drift, cash, liquidation example.
dates=pd.bdate_range('2020-01-02',periods=4);op=pd.DataFrame([[100,100],[100,100],[90,110],[90,110]],index=dates,columns=['short','long'],dtype=float)
p=Panel({'open':op},{},op.notna(),op*0+1,op*0,{})
s=op*np.nan;s.iloc[0]=[0,1]
d,t=ledger(p,s,10)
check('initial NAV after 10bps fee',.999,d.nav.iloc[0]);check('exit pretrade NAV',1.099,d.pretrade_nav.iloc[1]);check('final cash after both fees',1.098,d.cash.iloc[-1]);check('entry fee',.001,d.fee.iloc[0]);check('liquidation fee',.001,d.fee.iloc[1])
check('signal t enters next open and exits t+2',[-.1,.1],forward_returns(p).iloc[0])
result={'status':'PASS','checks':checks,'scope':'hand-derived synthetic formula, execution timing and fee ledger checks'}
Path('evidence').mkdir(exist_ok=True)
Path('evidence/known_answers.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
