"""Reviewer check: the need classifier ("wrong without retrieval", set C) reused the gain model's hyperparameters.
Here it gets its own search over the same grid, by subject-grouped 5-fold CV on the training split only, with two
selection rules: (a) CV AUBC of the policy it induces, the rule used for the gain model, and (b) CV ROC-AUC on its own
label. The selected classifiers are compared with the frozen gain model (set C) in CV and, once, on test
(accuracy at the 30% budget, AUBC, AUC for "retrieval helps", paired bootstrap of the accuracy gap, 1,000 resamples).
Output: results/need_tuning.json"""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

R = Path(__file__).resolve().parents[1]
__file__ = str(R / 'src/experiment.py')
exec(open(__file__).read().split('# 1. hyperparameters')[0])
ENG.pop('retrieval match', None); C = A + [f for g in ENG.values() for f in g]
best = {k: {kk: (None if vv == 'None' else vv) for kk, vv in v.items()} for k, v in json.load(open(R / 'results/experiment.json'))['best_params'].items()}


def need_scores(tr, te, p):
    return gbm(C, p).fit(tr[C], 1 - tr.c_none).predict_proba(te[C])[:, 1]


search = []
for p in GRID:
    aubc, auc_own = [], []
    for a, b in folds:
        tr, va = train.iloc[a], train.iloc[b]
        sc = need_scores(tr, va, p)
        aubc.append(summary(sc, va)['aubc']); auc_own.append(roc_auc_score(1 - va.c_none, sc))
    search.append({'params': {k: str(v) for k, v in p.items()}, 'p': p, 'cv_aubc': [float(np.mean(aubc)), float(np.std(aubc, ddof=1))],
                   'cv_auc_own_label': [float(np.mean(auc_own)), float(np.std(auc_own, ddof=1))]})
by_aubc = max(search, key=lambda r: r['cv_aubc'][0])['p']
by_auc = max(search, key=lambda r: r['cv_auc_own_label'][0])['p']
variants = {'need, gain params (as reported)': best['C'], 'need, tuned by CV AUBC': by_aubc, 'need, tuned by own AUC': by_auc}

cv = {}
for a, b in folds:
    tr, va = train.iloc[a], train.iloc[b]
    cv.setdefault('gain model, set C', []).append(summary(gain_scores(tr, va, C, best['C']), va))
    for k, p in variants.items():
        cv.setdefault(k, []).append(summary(need_scores(tr, va, p), va))
cv_table = {k: {m: [float(np.mean([x[m] for x in v])), float(np.std([x[m] for x in v], ddof=1))] for m in ('acc_at_decision_budget', 'aubc', 'auc_helps')} for k, v in cv.items()}

m = int(round(DECISION_BUDGET * len(test)))
def chosen(score):
    sel = np.zeros(len(test), bool); sel[np.argsort(-score, kind='stable')[:m]] = True
    return np.where(sel, test.c_bm25, test.c_none).astype(float)
ours_s = gain_scores(train, test, C, best['C']); ours = chosen(ours_s)
rng = np.random.default_rng(SEED + 21); boot = rng.integers(0, len(test), (1000, len(test)))
test_table = {'gain model, set C': summary(ours_s, test)}
gaps = {}
for k, p in variants.items():
    sc = need_scores(train, test, p); test_table[k] = summary(sc, test)
    d = ours - chosen(sc)
    gaps[k] = {'diff': float(100 * d.mean()), 'ci95': [float(100 * x) for x in np.quantile(d[boot].mean(1), [.025, .975])]}
for r in search:
    r.pop('p')
out = {'grid_search': search, 'selected': {k: {kk: str(vv) for kk, vv in p.items()} for k, p in variants.items()},
       'cv': cv_table, 'test': {k: {kk: v[kk] for kk in ('acc_at_decision_budget', 'aubc', 'auc_helps')} for k, v in test_table.items()},
       'test_gap_gain_minus_need': gaps}
(R / 'results/need_tuning.json').write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ('selected', 'cv', 'test', 'test_gap_gain_minus_need')}, indent=1))
