"""Reviewer check: the test-set bootstrap ignores training variance. The whole protocol is repeated on 10 fresh
subject-grouped train/test splits (20% of subjects held out, like the original split): for each split the gain model
(set C) and the need classifier are each tuned on the same grid by subject-grouped 5-fold CV AUBC on that split's
training part, refit, and scored once on that split's test part at the 30% budget. Reported: per-split accuracies and
the mean, std and min of each gap over splits. Output: results/resplit.json"""
import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

R = Path(__file__).resolve().parents[1]
__file__ = str(R / 'src/experiment.py')
exec(open(__file__).read().split('# 1. hyperparameters')[0])
ENG.pop('retrieval match', None); C = A + [f for g in ENG.values() for f in g]
N_SPLITS = 10


def need_scores(tr, te, p):
    return gbm(C, p).fit(tr[C], 1 - tr.c_none).predict_proba(te[C])[:, 1]


def tune(tr_all, fn):
    fl = list(GroupKFold(5).split(tr_all, groups=tr_all.subj_id))
    res = [(np.mean([summary(fn(tr_all.iloc[a], tr_all.iloc[b], p), tr_all.iloc[b])['aubc'] for a, b in fl]), i) for i, p in enumerate(GRID)]
    return GRID[max(res)[1]]


def acc30(score, te):
    m = int(round(DECISION_BUDGET * len(te))); sel = np.zeros(len(te), bool); sel[np.argsort(-score, kind='stable')[:m]] = True
    return float(np.where(sel, te.c_bm25, te.c_none).mean())


rows = []
for k, (a, b) in enumerate(GroupShuffleSplit(N_SPLITS, test_size=0.2, random_state=SEED + 30).split(d, groups=d.subj_id)):
    tr, te = d.iloc[a].reset_index(drop=True), d.iloc[b].reset_index(drop=True)
    pg = tune(tr, lambda x, y, p: gain_scores(x, y, C, p)); pn = tune(tr, need_scores)
    r = {'split': k, 'n_train': len(tr), 'n_test': len(te), 'gain_params': {kk: str(v) for kk, v in pg.items()},
         'need_params': {kk: str(v) for kk, v in pn.items()},
         'never': float(te.c_none.mean()), 'always': float(te.c_bm25.mean()), 'popularity': acc30(-te.log_s_pop.to_numpy(), te),
         'need': acc30(need_scores(tr, te, pn), te), 'gain_C': acc30(gain_scores(tr, te, C, pg), te)}
    rows.append(r); print(r, flush=True)

pols = ['never', 'always', 'popularity', 'need', 'gain_C']
summ = {p: {'mean': float(np.mean([r[p] for r in rows]) * 100), 'std': float(np.std([r[p] for r in rows], ddof=1) * 100)} for p in pols}
gaps = {}
for p in ('always', 'popularity', 'need'):
    g = np.array([100 * (r['gain_C'] - r[p]) for r in rows])
    gaps[f'gain_C minus {p}'] = {'mean': float(g.mean()), 'std': float(g.std(ddof=1)), 'min': float(g.min()), 'max': float(g.max()),
                                 'n_positive': int((g > 0).sum())}
out = {'n_splits': N_SPLITS, 'test_subject_share': 0.2, 'accuracy_at_30pct_percent': summ, 'gaps_points': gaps, 'per_split': rows}
(R / 'results/resplit.json').write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ('accuracy_at_30pct_percent', 'gaps_points')}, indent=1))
