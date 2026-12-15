"""Main experiment: retrieve-or-not policies under a retrieval budget, compared by subject-grouped 5-fold CV on the
training split (model selection) and scored once on the held-out test split.
A policy ranks questions by a score and retrieves for the top share b of them; accuracy uses the observed
correctness of the chosen setting. AUBC = mean accuracy over budgets 0, 0.1, ..., 1.
Policies: never / always / random, popularity threshold, classifier of "wrong without retrieval", and the gain
model (T-learner: two gradient-boosting classifiers for P(correct | none) and P(correct | BM25)) on feature sets
A (raw columns), B (top-k by mutual information, chosen inside each fold) and C (A plus engineered groups).
Output: results/experiment.json"""
import json, itertools, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

R = Path(__file__).resolve().parents[1]; (R / 'results').mkdir(exist_ok=True)
SEED = 20261214
d = pd.read_parquet(R / 'data/features.parquet')
if '--qwen' in sys.argv:   # same questions, features and split; labels from Qwen2.5-7B-Instruct's two runs
    ans = {r['id']: r['possible_answers'] for r in map(json.loads, open(R / 'runs/popqa_bm25top3.jsonl'))}
    for col, f in (('c_none', 'qwen_none'), ('c_bm25', 'qwen_bm25top3')):
        m = {r['id']: int(any(x.lower() in r['output'].lower() for x in ans[r['id']])) for r in map(json.loads, open(R / f'runs/{f}.out.jsonl'))}
        d[col] = d.id.map(m)
    d['gain'] = d.c_bm25 - d.c_none
d['prop_code'] = d.prop.astype('category').cat.codes; d['wh_code'] = d.wh_word.astype('category').cat.codes
A = ['s_pop_raw', 'prop_code', 'q_len']
ENG = {'popularity': ['log_s_pop', 'pop_rank_in_relation'],
       'subject name': ['n_aliases', 'name_tokens', 'name_has_digit', 'name_has_paren', 'name_ambiguity', 'title_differs_from_name'],
       'question form': ['wh_code'],
       'retrieval evidence': ['bm25_top1', 'bm25_gap12', 'bm25_mean10', 'bm25_top1_minus_mean', 'bm25_entropy10',
                              'subj_in_top3_titles', 'wiki_title_in_top3', 'subj_mentions_top3'],
       'retrieval match': ['first_title_match_rank', 'n_title_match_top10', 'relation_word_in_top3', 'question_overlap_top1', 'distinct_titles_top10']}
if '--without-match' in sys.argv:   # the feature set before the second batch of retrieval features, for the CV comparison
    ENG.pop('retrieval match')
C = A + [f for g in ENG.values() for f in g]
CAT = {'prop_code', 'wh_code'}
BUDGETS = np.round(np.arange(0, 1.01, 0.1), 1); K_B = 5; DECISION_BUDGET = 0.3
FIXED = {'never retrieve': 'never', 'always retrieve': 'always'}
GRID = [dict(max_depth=md, learning_rate=lr) for md, lr in itertools.product([2, 3, 4, None], [0.03, 0.1])]


def gbm(cols, params):
    return HistGradientBoostingClassifier(max_iter=300, random_state=SEED, categorical_features=[c in CAT for c in cols], **params)


def policy_curve(score, cn, cb):
    order = np.argsort(-score, kind='stable'); acc = []
    for b in BUDGETS:
        ret = np.zeros(len(score), bool); ret[order[:int(round(b * len(score)))]] = True
        acc.append(float(np.where(ret, cb, cn).mean()))
    return np.array(acc)


def gain_scores(tr, te, cols, params):
    pn = gbm(cols, params).fit(tr[cols], tr.c_none).predict_proba(te[cols])[:, 1]
    pb = gbm(cols, params).fit(tr[cols], tr.c_bm25).predict_proba(te[cols])[:, 1]
    return pb - pn


def mi_top(tr, k):
    helps = (tr.gain == 1).astype(int)
    mi = mutual_info_classif(tr[C], helps, discrete_features=[c in CAT for c in C], random_state=SEED)
    return [C[i] for i in np.argsort(-mi)[:k]]


def policies(tr, te, params):
    rng = np.random.default_rng(SEED)
    s = {'never retrieve': np.full(len(te), -1.0), 'always retrieve': np.full(len(te), 1.0), 'random': rng.random(len(te)),
         'popularity threshold': -te.log_s_pop.to_numpy()}
    wrong = 1 - tr.c_none
    s['P(wrong without retrieval), set C'] = gbm(C, params['C']).fit(tr[C], wrong).predict_proba(te[C])[:, 1]
    s['gain model, set A'] = gain_scores(tr, te, A, params['A'])
    cols_b = mi_top(tr, K_B)
    s['gain model, set B'] = gain_scores(tr, te, cols_b, params['B'])
    s['gain model, set C'] = gain_scores(tr, te, C, params['C'])
    for g, cols in ENG.items():
        keep = [c for c in C if c not in cols]
        s[f'gain model, set C without {g}'] = gain_scores(tr, te, keep, params['C'])
    return s, cols_b


def summary(score, te, fixed=None):
    # fixed: 'never' or 'always' retrieve, which ignore the budget
    curve = (np.full(len(BUDGETS), te.c_none.mean()) if fixed == 'never' else np.full(len(BUDGETS), te.c_bm25.mean()) if fixed == 'always'
             else policy_curve(score, te.c_none.to_numpy(), te.c_bm25.to_numpy()))
    helps = (te.gain == 1).astype(int)
    return {'aubc': float(curve.mean()), 'acc_at_decision_budget': float(curve[list(BUDGETS).index(DECISION_BUDGET)]),
            'curve': [round(x, 4) for x in curve], 'auc_helps': float(roc_auc_score(helps, score)) if score.std() > 0 else 0.5}


train = d[d.split == 'train'].reset_index(drop=True); test = d[d.split == 'test'].reset_index(drop=True)
folds = list(GroupKFold(5).split(train, groups=train.subj_id))

# 1. hyperparameters per feature set, by CV AUBC of the gain policy on the training split only
search = {}
for name in ('A', 'B', 'C'):
    res = []
    for p in GRID:
        vals = []
        for tri, vai in folds:
            tr, va = train.iloc[tri], train.iloc[vai]
            cols = A if name == 'A' else C if name == 'C' else mi_top(tr, K_B)
            vals.append(summary(gain_scores(tr, va, cols, p), va)['aubc'])
        res.append({'params': p, 'cv_aubc_mean': float(np.mean(vals)), 'cv_aubc_std': float(np.std(vals, ddof=1))})
    search[name] = res
best = {n: max(r, key=lambda x: x['cv_aubc_mean'])['params'] for n, r in search.items()}

# 2. CV comparison of all policies with the selected hyperparameters
cv = {}
for tri, vai in folds:
    s, _ = policies(train.iloc[tri], train.iloc[vai], best)
    for k, v in s.items():
        cv.setdefault(k, []).append(summary(v, train.iloc[vai], FIXED.get(k)))
cv_table = {k: {m: [float(np.mean([x[m] for x in v])), float(np.std([x[m] for x in v], ddof=1))] for m in ('aubc', 'acc_at_decision_budget', 'auc_helps')}
            for k, v in cv.items()}

if '--cv-only' in sys.argv:
    tag = ('qwen_' if '--qwen' in sys.argv else '') + ('cv_without_match' if '--without-match' in sys.argv else 'cv')
    (R / f'results/experiment_{tag}.json').write_text(json.dumps({'best_params': {k: {kk: str(vv) for kk, vv in v.items()} for k, v in best.items()},
                                                                  'cv': cv_table, 'features_C': C}, indent=1))
    for k in cv_table:
        print(f"{k:46s} CV AUBC {cv_table[k]['aubc'][0]:.4f}±{cv_table[k]['aubc'][1]:.4f}  acc@30% {cv_table[k]['acc_at_decision_budget'][0]:.4f}±{cv_table[k]['acc_at_decision_budget'][1]:.4f}")
    sys.exit(0)

# 3. test, scored once
s, cols_b = policies(train, test, best)
test_table = {k: summary(v, test, FIXED.get(k)) for k, v in s.items()}
rng = np.random.default_rng(SEED + 1)


def boot(sa, sb, n=1000, b_always=False):
    cn, cb = test.c_none.to_numpy(), test.c_bm25.to_numpy(); diffs = []
    ia = np.argsort(-sa, kind='stable'); ib = np.argsort(-sb, kind='stable'); m = int(round(DECISION_BUDGET * len(test)))
    ra = np.zeros(len(test), bool); ra[ia[:m]] = True; rb = np.zeros(len(test), bool); rb[ib[:m]] = True
    ya, yb = np.where(ra, cb, cn), (cb if b_always else np.where(rb, cb, cn))
    for _ in range(n):
        i = rng.integers(0, len(test), len(test)); diffs.append(ya[i].mean() - yb[i].mean())
    return [float(x) for x in np.quantile(diffs, [.025, .975])]


ci = {f'gain C minus {k}': boot(s['gain model, set C'], s[k]) for k in ('popularity threshold', 'gain model, set A', 'gain model, set B', 'P(wrong without retrieval), set C')}
ci['gain C at 30% minus always retrieve (100%)'] = boot(s['gain model, set C'], s['always retrieve'], b_always=True)
out = {'n_train': len(train), 'n_test': len(test), 'best_params': {k: {kk: (vv if vv is not None else 'None') for kk, vv in v.items()} for k, v in best.items()},
       'search': search, 'set_B_features_on_full_train': cols_b, 'cv': cv_table, 'test': test_table, 'test_ci_acc_at_30pct': ci,
       'decision_budget': DECISION_BUDGET, 'always_retrieve_test_acc': float(test.c_bm25.mean())}
tag = 'experiment_qwen' if '--qwen' in sys.argv else 'experiment'
(R / f'results/{tag}.json').write_text(json.dumps(out, indent=1, default=str))
np.save(R / f'results/{tag}_test_scores.npy', np.vstack([s['gain model, set C'], test.id.to_numpy()]))
for k in cv_table:
    print(f"{k:42s} CV AUBC {cv_table[k]['aubc'][0]:.4f}±{cv_table[k]['aubc'][1]:.4f}  acc@30% {cv_table[k]['acc_at_decision_budget'][0]:.4f}±{cv_table[k]['acc_at_decision_budget'][1]:.4f}  | test AUBC {test_table[k]['aubc']:.4f} acc@30% {test_table[k]['acc_at_decision_budget']:.4f}")
print('best', best); print('set B', cols_b); print(json.dumps(ci, indent=1))
