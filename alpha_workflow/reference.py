"""Independent scalar/standard-library formula evaluator, not vector production code.

Uses recursive cell evaluation with memoized past values, explicit loop ranks,
statistics sample moments, and an independently implemented rank IC.
"""
import ast
import math
import statistics as st
from functools import lru_cache
import numpy as np
import pandas as pd


def avg_ranks(xs):
    return [1+sum(y<x for y in xs)+(sum(y==x for y in xs)-1)/2 for x in xs]


def pearson(xs,ys):
    if len(xs)<2:return math.nan
    a,b=st.mean(xs),st.mean(ys)
    u=[x-a for x in xs];v=[y-b for y in ys]
    den=math.sqrt(sum(x*x for x in u)*sum(y*y for y in v))
    return sum(x*y for x,y in zip(u,v))/den if den else math.nan


def rank_ic(xs,ys,minimum=3):
    pairs=[(float(x),float(y)) for x,y in zip(xs,ys) if math.isfinite(x) and math.isfinite(y)]
    if len(pairs)<minimum:return math.nan
    a,b=zip(*pairs)
    return pearson(avg_ranks(a),avg_ranks(b))


def evaluate(text,fields,eligible):
    tree=ast.parse(text,mode='eval').body
    data={k:v.to_numpy().tolist() for k,v in fields.items()}
    ok=eligible.to_numpy().tolist();T,N=eligible.shape
    @lru_cache(maxsize=None)
    def cell(n,t,j):
        if t<0 or not ok[t][j]:return math.nan
        if isinstance(n,ast.Constant):return float(n.value)
        if isinstance(n,ast.Name):return data[n.id][t][j]
        if isinstance(n,ast.UnaryOp):
            x=cell(n.operand,t,j);return -x if isinstance(n.op,ast.USub) else x
        if isinstance(n,ast.BinOp):
            a,b=cell(n.left,t,j),cell(n.right,t,j)
            if not all(map(math.isfinite,[a,b])):return math.nan
            if isinstance(n.op,ast.Add):return a+b
            if isinstance(n.op,ast.Sub):return a-b
            if isinstance(n.op,ast.Mult):return a*b
            if isinstance(n.op,ast.Div):return a/b if b else math.nan
            if isinstance(n.op,ast.Pow):return a**b
        if isinstance(n,ast.Compare):
            a,b=cell(n.left,t,j),cell(n.comparators[0],t,j)
            if not all(map(math.isfinite,[a,b])):return math.nan
            op=n.ops[0]
            if isinstance(op,ast.Lt):return float(a<b)
            if isinstance(op,ast.Gt):return float(a>b)
            if isinstance(op,ast.LtE):return float(a<=b)
            if isinstance(op,ast.GtE):return float(a>=b)
            if isinstance(op,ast.Eq):return float(a==b)
            if isinstance(op,ast.NotEq):return float(a!=b)
        name=n.func.id;a=n.args[0]
        if name=='rank':
            values=[cell(a,t,k) for k in range(N)]
            value=values[j];finite=[v for v in values if math.isfinite(v)]
            if not math.isfinite(value):return math.nan
            return (sum(v<value for v in finite)+(sum(v==value for v in finite)+1)/2)/len(finite)
        x=cell(a,t,j)
        if name=='where':
            u,v=cell(n.args[1],t,j),cell(n.args[2],t,j)
            return (u if x else v) if all(map(math.isfinite,[x,u,v])) else math.nan
        if name in ['abs','sign','log']:
            if not math.isfinite(x):return math.nan
            if name=='abs':return abs(x)
            if name=='sign':return float((x>0)-(x<0))
            return math.log(x) if x>0 else math.nan
        d=int(n.args[-1].value)
        if name=='delay':return cell(a,t-d,j)
        if name=='delta':return x-cell(a,t-d,j)
        xs=[cell(a,k,j) for k in range(t-d+1,t+1)]
        if not all(map(math.isfinite,xs)):return math.nan
        if name in ['sum','ts_sum']:return sum(xs)
        if name=='mean':return st.mean(xs)
        if name=='stddev':return st.stdev(xs)
        if name=='ts_min':return min(xs)
        if name=='ts_max':return max(xs)
        if name=='ts_rank':return avg_ranks(xs)[-1]
        if name=='ts_argmax':return xs.index(max(xs))+1
        if name=='ts_argmin':return xs.index(min(xs))+1
        ys=[cell(n.args[1],k,j) for k in range(t-d+1,t+1)]
        if not all(map(math.isfinite,ys)):return math.nan
        if name in ['correlation','ts_corr']:return pearson(xs,ys)
        return st.covariance(xs,ys)
    vals=[[cell(tree,t,j) for j in range(N)] for t in range(T)]
    result=pd.DataFrame(vals,index=eligible.index,columns=eligible.columns)
    # Structural history is calculated independently from the production parser.
    def history(n):
        if isinstance(n,ast.Name):return 2 if n.id=='returns' else 1
        if isinstance(n,ast.Constant):return 1
        if isinstance(n,ast.Call):
            f=n.func.id
            if f in ['rank','where','abs','sign','log']:return max(history(a) for a in n.args)
            return max(history(a) for a in n.args[:-1])+int(n.args[-1].value)-(0 if f in ['delta','delay'] else 1)
        children=[c for c in ast.iter_child_nodes(n) if isinstance(c,(ast.expr,))]
        return max([history(c) for c in children],default=1)
    result.iloc[:history(tree)-1]=np.nan
    return result
