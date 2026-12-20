"""Reviewer check: generalization beyond the question types seen in training, without new LLM runs.
For each of the 16 PopQA relations r, the models are trained on the training split of the other 15 relations and
score the test-split questions of r, so every test question is decided by a model that never saw its relation.
The relation code is dropped from the features (it would be an unseen category); hyperparameters are frozen to
those of experiment.json. Baseline policies are the same as in the main table. The in-distribution reference is the
same feature set trained on the whole training split. Budgets: 30% over the pooled test split (as in the main
table) and 30% inside each relation. Paired bootstrap over test questions, 1,000 resamples.
Output: results/leave_relation_out.json"""
import json
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]
__file__ = str(R / 'src/experiment.py')
exec(open(__file__).read().split('# 1. hyperparameters')[0])
ENG.pop('retrieval match', None)
C = [c for c in A + [f for g in ENG.values() for f in g] if c != 'prop_code']
best = {k: {kk: (None if vv == 'None' else vv) for kk, vv in v.items()} for k, v in json.load(open(R / 'results/experiment.json'))['best_params'].items()}
P = best['C']
te = test.copy()


def need_scores(tr, x):
    return gbm(C, P).fit(tr[C], 1 - tr.c_none).predict_proba(x[C])[:, 1]


te['s_gain_lro'] = np.nan; te['s_need_lro'] = np.nan
for r in sorted(te.prop.unique()):
    tr = train[train.prop != r]; idx = te.index[te.prop == r]
    te.loc[idx, 's_gain_lro'] = gain_scores(tr, te.loc[idx], C, P)
    te.loc[idx, 's_need_lro'] = need_scores(tr, te.loc[idx])
    print('done', r, len(idx), flush=True)
te['s_gain_in'] = gain_scores(train, te, C, P)
te['s_pop'] = -te.log_s_pop.to_numpy()
te['s_always'] = 1.0; te['s_never'] = -1.0


def outcome(score, groups=None):
    sel = np.zeros(len(te), bool)
    parts = [np.arange(len(te))] if groups is None else [np.flatnonzero(groups == g) for g in np.unique(groups)]
    for ix in parts:
        sel[ix[np.argsort(-score[ix], kind='stable')[:int(round(DECISION_BUDGET * len(ix)))]]] = True
    return np.where(sel, te.c_bm25, te.c_none).astype(float)


rng = np.random.default_rng(SEED + 40); boot = rng.integers(0, len(te), (1000, len(te)))
ci = lambda d: [float(100 * x) for x in np.quantile(d[boot].mean(1), [.025, .975])]
out = {'features': C, 'params': {k: str(v) for k, v in P.items()}}
for name, groups in (('pooled_budget', None), ('per_relation_budget', te.prop.to_numpy())):
    y = {'never': te.c_none.to_numpy().astype(float), 'always': te.c_bm25.to_numpy().astype(float)}
    for k in ('pop', 'need_lro', 'gain_lro', 'gain_in'):
        y[k] = outcome(te[f's_{k}'].to_numpy(), groups)
    res = {'accuracy_percent': {k: float(100 * v.mean()) for k, v in y.items()}, 'gaps': {}}
    for a, b in (('gain_lro', 'always'), ('gain_lro', 'pop'), ('gain_lro', 'need_lro'), ('gain_in', 'gain_lro')):
        dlt = y[a] - y[b]; res['gaps'][f'{a} minus {b}'] = {'diff': float(100 * dlt.mean()), 'ci95': ci(dlt)}
    if groups is not None:
        tab = {}
        for r in sorted(te.prop.unique()):
            mk = te.prop.to_numpy() == r
            tab[r] = {'n': int(mk.sum()), **{k: round(float(100 * v[mk].mean()), 1) for k, v in y.items()}}
        res['by_relation'] = tab
        res['relations_gain_lro_beats_always'] = int(sum(v['gain_lro'] > v['always'] for v in tab.values()))
        res['relations_gain_lro_ge_best_baseline'] = int(sum(v['gain_lro'] >= max(v['always'], v['pop'], v['need_lro'], v['never']) for v in tab.values()))
    out[name] = res
from sklearn.metrics import roc_auc_score
helps = (te.gain == 1).astype(int)
out['auc_helps'] = {k: float(roc_auc_score(helps, te[f's_{k}'])) for k in ('gain_lro', 'gain_in', 'need_lro', 'pop')}
(R / 'results/leave_relation_out.json').write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != 'features'}, indent=1))
