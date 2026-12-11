"""Small AST interpreter. User input is never passed to eval or exec."""
import ast
import operator
import numpy as np
import pandas as pd

FIELDS = {'open', 'high', 'low', 'close', 'volume', 'returns'}
ARITIES = {'rank': 1, 'log': 1, 'sign': 1, 'abs': 1, 'delay': 2,
           'delta': 2, 'sum': 2, 'ts_sum': 2, 'mean': 2, 'stddev': 2,
           'ts_min': 2, 'ts_max': 2, 'ts_rank': 2, 'ts_argmax': 2,
           'ts_argmin': 2, 'correlation': 3, 'covariance': 3,
           'ts_corr': 3, 'ts_cov': 3, 'where': 3}
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.Div: operator.truediv, ast.Pow: operator.pow}
COMPARE = {ast.Lt: operator.lt, ast.Gt: operator.gt, ast.LtE: operator.le,
           ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne}


class FormulaError(ValueError):
    pass


class Expression:
    def __init__(self, text):
        if not isinstance(text, str) or len(text) > 4096:
            raise FormulaError('Expression must be text, at most 4096 characters')
        try:
            self.tree = ast.parse(text, mode='eval').body
        except (SyntaxError, RecursionError) as e:
            raise FormulaError('Malformed expression; use documented Python-like DSL') from e
        if len(list(ast.walk(self.tree))) > 250:
            raise FormulaError('Expression exceeds 250 AST nodes')
        self.text = text
        self.history = self._validate(self.tree, 0)

    def _validate(self, n, depth):
        if depth > 24:
            raise FormulaError('Expression exceeds depth 24')
        sub = lambda x: self._validate(x, depth + 1)
        if isinstance(n, ast.Name) and n.id in FIELDS:
            return 2 if n.id == 'returns' else 1
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            if not np.isfinite(n.value) or abs(n.value) > 1e12:
                raise FormulaError('Invalid or oversized numeric literal')
            return 1
        if isinstance(n, ast.UnaryOp) and type(n.op) in (ast.USub, ast.UAdd):
            return sub(n.operand)
        if isinstance(n, ast.BinOp) and type(n.op) in BINARY:
            if isinstance(n.op, ast.Pow) and (not isinstance(n.right, ast.Constant)
                    or n.right.value not in (1, 2)):
                raise FormulaError('Only literal powers 1 and 2 are supported; SignedPower unresolved')
            return max(sub(n.left), sub(n.right))
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in COMPARE:
            return max(sub(n.left), sub(n.comparators[0]))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            f = n.func.id
            if f not in ARITIES or len(n.args) != ARITIES[f] or n.keywords:
                raise FormulaError('Unsupported operator, arity or keywords: ' + f)
            hist = max(sub(a) for a in n.args)
            if f in {'rank', 'log', 'sign', 'abs', 'where'}:
                return hist
            w = n.args[-1]
            if not isinstance(w, ast.Constant) or type(w.value) is not int or not 1 <= w.value <= 2520:
                raise FormulaError('Window/lag must be an integer in [1,2520]')
            if f in {'stddev', 'covariance', 'correlation', 'ts_cov', 'ts_corr'} and w.value < 2:
                raise FormulaError('Sample statistic requires window >= 2')
            return max(sub(a) for a in n.args[:-1]) + w.value - (0 if f in {'delay', 'delta'} else 1)
        raise FormulaError('Unsupported syntax or field: ' + ast.dump(n)[:100])

    def calculate(self, fields, eligible):
        shape = eligible.shape
        def frame(x):
            if np.isscalar(x):
                return pd.DataFrame(x, index=eligible.index, columns=eligible.columns, dtype=float)
            return x
        def calc(n):
            if isinstance(n, ast.Name):
                # Mask input at its own historical date, including inside rolling ranks.
                return fields[n.id].where(eligible).copy()
            if isinstance(n, ast.Constant):
                return float(n.value)
            if isinstance(n, ast.UnaryOp):
                x = calc(n.operand)
                return -x if isinstance(n.op, ast.USub) else x
            if isinstance(n, ast.BinOp):
                a, b = calc(n.left), calc(n.right)
                if isinstance(n.op, ast.Div):
                    b = b.where(b != 0) if isinstance(b, pd.DataFrame) else (np.nan if b == 0 else b)
                with np.errstate(all='ignore'):
                    return BINARY[type(n.op)](a, b)
            if isinstance(n, ast.Compare):
                a, b = frame(calc(n.left)), frame(calc(n.comparators[0]))
                return COMPARE[type(n.ops[0])](a, b).astype(float).where(a.notna() & b.notna())
            f = n.func.id
            args = [calc(a) for a in n.args]
            x = frame(args[0])
            if f == 'rank':
                return x.where(eligible).rank(axis=1, method='average', pct=True)
            if f == 'log':
                return np.log(x.where(x > 0))
            if f == 'sign':
                return np.sign(x)
            if f == 'abs':
                return x.abs()
            if f == 'where':
                a, b = frame(args[1]), frame(args[2])
                # Conservative full-history semantics: both branches must be available.
                return a.where(x != 0, b).where(x.notna() & a.notna() & b.notna())
            d = int(args[-1])
            if f == 'delay':
                return x.shift(d)
            if f == 'delta':
                return x - x.shift(d)
            rolling = x.rolling(d, min_periods=d)
            if f in {'sum', 'ts_sum', 'mean', 'stddev', 'ts_min', 'ts_max'}:
                method = {'sum': 'sum', 'ts_sum': 'sum', 'mean': 'mean', 'stddev': 'std', 'ts_min': 'min', 'ts_max': 'max'}[f]
                return getattr(rolling, method)()
            if f in {'ts_rank', 'ts_argmax', 'ts_argmin'}:
                def fn(v):
                    if f == 'ts_rank':
                        return float(np.sum(v < v[-1]) + (np.sum(v == v[-1]) + 1) / 2)
                    return float((np.argmax(v) if f == 'ts_argmax' else np.argmin(v)) + 1)
                return rolling.apply(fn, raw=True)
            y = frame(args[1])
            # Center each window directly. pandas' covariance subtraction is unstable
            # for large almost-constant inputs; this path has explicit zero-variance rules.
            out = pd.DataFrame(np.nan, index=x.index, columns=x.columns)
            a, b = x.to_numpy(), y.to_numpy()
            for t in range(d - 1, shape[0]):
                u, v = a[t-d+1:t+1], b[t-d+1:t+1]
                ok = np.isfinite(u).all(axis=0) & np.isfinite(v).all(axis=0)
                uc, vc = u-u.mean(axis=0), v-v.mean(axis=0)
                uv = (uc*vc).sum(axis=0)
                varying = (np.ptp(u,axis=0)>0)&(np.ptp(v,axis=0)>0)
                if f in {'covariance', 'ts_cov'}:
                    val = np.where(varying,uv/(d-1),0.0)
                else:
                    den = np.sqrt((uc*uc).sum(axis=0)*(vc*vc).sum(axis=0))
                    val = np.divide(uv, den, out=np.full_like(uv,np.nan), where=(den>0)&varying)
                    val = np.clip(val, -1, 1)
                out.iloc[t] = np.where(ok, val, np.nan)
            return out
        result = frame(calc(self.tree)).replace([np.inf, -np.inf], np.nan)
        result.iloc[:self.history-1] = np.nan
        return result.where(eligible)
