"""Paired bootstrap on test (1,000 resamples) of our gain model minus every main-table policy for Qwen2.5-7B, at the 30%
budget; the same procedure as part 1 of judge_checks2.py for Llama, with Qwen's labels and Qwen's tuned parameters.
Output: results/qwen_gaps.json"""
import json, sys
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.argv = ['x', '--qwen']
__file__ = str(R / 'src/experiment.py')
exec(open(__file__).read().split('# 1. hyperparameters')[0])
ENG.pop('retrieval match', None); C = A + [f for g in ENG.values() for f in g]
best = {k: {kk: (None if vv == 'None' else vv) for kk, vv in v.items()} for k, v in json.load(open(R / 'results/experiment_qwen.json'))['best_params'].items()}
m = lambda n: int(round(DECISION_BUDGET * n))


def chosen(score, te):
    sel = np.zeros(len(te), bool); sel[np.argsort(-score, kind='stable')[:m(len(te))]] = True
    return np.where(sel, te.c_bm25.to_numpy(), te.c_none.to_numpy()).astype(float)


s, _ = policies(train, test, best)
fixed = {'never retrieve': test.c_none.to_numpy().astype(float), 'always retrieve': test.c_bm25.to_numpy().astype(float)}
acc = {k: (fixed[k] if k in fixed else chosen(v, test)) for k, v in s.items()}
ours = acc['gain model, set C']
qw = json.load(open(R / 'results/experiment_qwen.json'))['test']['gain model, set C']['acc_at_decision_budget']
assert abs(ours.mean() - qw) < 1e-9, (ours.mean(), qw)
rng = np.random.default_rng(SEED + 11); boot = rng.integers(0, len(test), (1000, len(test)))
out = {}
for k, a in acc.items():
    if k == 'gain model, set C':
        continue
    d = ours - a; bs = d[boot].mean(axis=1)
    out[k] = {'diff': float(100 * d.mean()), 'ci95': [float(100 * x) for x in np.quantile(bs, [.025, .975])]}
(R / 'results/qwen_gaps.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
