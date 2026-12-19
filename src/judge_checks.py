"""Checks added after the design was frozen, to answer reviewer questions. Choices are checked on the training split
(subject-grouped 5-fold CV); the test split is used only to report numbers for the frozen design.
1. Need classifier: ROC-AUC on its own label (wrong without retrieval), CV and test.
2. Sensitivity of the frozen defaults in CV: k of the top-k MI set, boosting iterations, 5 vs 10 folds.
3. Refusal fallback on the training split (a fixed rule, no fitting), so the test change is not the only evidence.
4. Collinearity between popularity and retrieval evidence on the training split (Spearman).
5. Paired bootstrap of the gain model against the popularity threshold at every budget on test, with one-sided p-values.
6. AUBC of the two alternative gain estimators (three-class classifier, S-learner), CV and test.
Output: results/judge_checks.json"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

R = Path(__file__).resolve().parents[1]
__file__ = str(R / 'src/experiment.py')
exec(open(__file__).read().split('# 1. hyperparameters')[0])
ENG.pop('retrieval match', None); C = A + [f for g in ENG.values() for f in g]
best = {k: {kk: (None if vv == 'None' else vv) for kk, vv in v.items()} for k, v in json.load(open(R / 'results/experiment.json'))['best_params'].items()}
pc = best['C']
out = {}
cv_mean = lambda f, fl=folds: [float(np.mean(x)), float(np.std(x, ddof=1))] if (x := [f(train.iloc[a], train.iloc[b]) for a, b in fl]) else None

# 1. need classifier on its own label
def need_auc(tr, te):
    s = gbm(C, pc).fit(tr[C], 1 - tr.c_none).predict_proba(te[C])[:, 1]
    return float(roc_auc_score(1 - te.c_none, s))
out['need_auc_own_label'] = {'cv': cv_mean(need_auc), 'test': need_auc(train, test)}

# 2. sensitivity of frozen defaults (CV accuracy at the 30% budget)
acc30 = lambda s, te: summary(s, te)['acc_at_decision_budget']
out['topk_cv_acc30'] = {k: cv_mean(lambda tr, te, k=k: acc30(gain_scores(tr, te, mi_top(tr, k), best['B']), te)) for k in (3, 5, 8, 10, 15)}
def iters(n):
    def f(tr, te):
        g = lambda y: HistGradientBoostingClassifier(max_iter=n, random_state=SEED, categorical_features=[c in CAT for c in C], **pc).fit(tr[C], y).predict_proba(te[C])[:, 1]
        return acc30(g(tr.c_bm25) - g(tr.c_none), te)
    return f
out['iterations_cv_acc30'] = {n: cv_mean(iters(n)) for n in (100, 300, 600)}
folds10 = list(GroupKFold(10).split(train, groups=train.subj_id))
out['folds_cv_acc30'] = {5: cv_mean(lambda tr, te: acc30(gain_scores(tr, te, C, pc), te)),
                         10: cv_mean(lambda tr, te: acc30(gain_scores(tr, te, C, pc), te), folds10)}

# 3. refusal fallback on the training split
gen = {col: {r['id']: r['output'] for r in map(json.loads, open(R / f'runs/{f}.out.jsonl'))} for f, col in (('popqa_none', 'none'), ('popqa_bm25top3', 'bm25'))}
ans = {r['id']: r['possible_answers'] for r in map(json.loads, open(R / 'runs/popqa_bm25top3.jsonl'))}
REFUSAL = re.compile(r"not mentioned|not provided|no information|does not (mention|say|state|provide)|cannot be determined|unknown|not specified|not stated|i don't know|not available", re.I)
ok = lambda o, a: int(any(x.lower() in o.lower() for x in a))
tr = train.copy()
tr['c_fb'] = [ok(gen['none'][i] if REFUSAL.search(gen['bm25'][i]) else gen['bm25'][i], ans[i]) for i in tr.id]
oof = np.zeros(len(tr))
for a, b in folds:
    oof[b] = gain_scores(tr.iloc[a], tr.iloc[b], C, pc)
sel = np.zeros(len(tr), bool); sel[np.argsort(-oof, kind='stable')[:int(round(DECISION_BUDGET * len(tr)))]] = True
out['fallback_train'] = {'always_before': float(tr.c_bm25.mean()), 'always_after': float(tr.c_fb.mean()),
                         'policy_oof_before': float(np.where(sel, tr.c_bm25, tr.c_none).mean()),
                         'policy_oof_after': float(np.where(sel, tr.c_fb, tr.c_none).mean())}

# 4. collinearity on the training split
out['spearman_train'] = {'log_pop_vs_page_in_top3': float(spearmanr(train.log_s_pop, train.wiki_title_in_top3)[0]),
                         'log_pop_vs_top1_bm25': float(spearmanr(train.log_s_pop, train.bm25_top1)[0])}

# 5. paired bootstrap against the popularity threshold at every budget on test
sg = gain_scores(train, test, C, pc); sp = -test.log_s_pop.to_numpy(); cn, cb = test.c_none.to_numpy(), test.c_bm25.to_numpy()
def chosen(score, b):
    m = np.zeros(len(score), bool); m[np.argsort(-score, kind='stable')[:int(round(b * len(score)))]] = True
    return np.where(m, cb, cn)
rng = np.random.default_rng(SEED + 7); boot = rng.integers(0, len(test), (1000, len(test)))
per_budget = {}
for b in BUDGETS[1:-1]:
    diff = chosen(sg, b).astype(float) - chosen(sp, b)
    bs = diff[boot].mean(axis=1)
    per_budget[f'{b:.1f}'] = {'diff': float(100 * diff.mean()), 'ci95': [float(100 * x) for x in np.quantile(bs, [.025, .975])],
                              'p_one_sided': float((bs <= 0).mean())}
out['gain_minus_pop_by_budget'] = per_budget

# 6. alternative gain estimators
def three_class(tr, te):
    m = HistGradientBoostingClassifier(max_iter=300, random_state=SEED, categorical_features=[c in CAT for c in C], **pc).fit(tr[C], tr.gain)
    p = m.predict_proba(te[C]); cl = list(m.classes_)
    return p[:, cl.index(1)] - p[:, cl.index(-1)]
def s_learner(tr, te):
    st = pd.concat([tr[C].assign(retrieve=0, y=tr.c_none.values), tr[C].assign(retrieve=1, y=tr.c_bm25.values)])
    m = HistGradientBoostingClassifier(max_iter=300, random_state=SEED, categorical_features=[c in CAT for c in C] + [False], **pc).fit(st[C + ['retrieve']], st.y)
    return m.predict_proba(te[C].assign(retrieve=1))[:, 1] - m.predict_proba(te[C].assign(retrieve=0))[:, 1]
out['learners'] = {name: {'cv_acc30': cv_mean(lambda a, b, f=f: acc30(f(a, b), b)), 'cv_aubc': cv_mean(lambda a, b, f=f: summary(f(a, b), b)['aubc']),
                          'test_acc30': acc30(f(train, test), test), 'test_aubc': summary(f(train, test), test)['aubc']}
                   for name, f in (('three-class', three_class), ('S-learner', s_learner))}

(R / 'results/judge_checks.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
