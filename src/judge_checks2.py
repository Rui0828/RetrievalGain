"""Second round of reviewer checks for the frozen design (feature set C, parameters chosen by CV).
1. Paired bootstrap on test (1,000 resamples) of our gain model minus every main-table policy and every ablation
   variant, at the 30% budget.
2. Fold-wise paired comparison in subject-grouped 5-fold CV: our gain model minus the popularity threshold and the
   need classifier, per fold.
3. Relation slices on test: the policies rank all test questions; accuracy is read inside each relation.
4. H4 check on the training split: Spearman correlation between the subject-name features and whether the subject's
   page is in the BM25 top three.
5. Passage length: words in the three retrieved passages per question (the cost of retrieving).
Output: results/judge_checks2.json"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

R = Path(__file__).resolve().parents[1]
__file__ = str(R / 'src/experiment.py')
exec(open(__file__).read().split('# 1. hyperparameters')[0])
ENG.pop('retrieval match', None); C = A + [f for g in ENG.values() for f in g]
best = {k: {kk: (None if vv == 'None' else vv) for kk, vv in v.items()} for k, v in json.load(open(R / 'results/experiment.json'))['best_params'].items()}
out = {}
m = lambda n: int(round(DECISION_BUDGET * n))


def chosen(score, te):
    sel = np.zeros(len(te), bool); sel[np.argsort(-score, kind='stable')[:m(len(te))]] = True
    return np.where(sel, te.c_bm25.to_numpy(), te.c_none.to_numpy()).astype(float)


# 1. paired bootstrap on test
s, _ = policies(train, test, best)
fixed = {'never retrieve': test.c_none.to_numpy().astype(float), 'always retrieve': test.c_bm25.to_numpy().astype(float)}
acc = {k: (fixed[k] if k in fixed else chosen(v, test)) for k, v in s.items()}
def three_class(tr, te):
    mm = HistGradientBoostingClassifier(max_iter=300, random_state=SEED, categorical_features=[c in CAT for c in C], **best['C']).fit(tr[C], tr.gain)
    pr = mm.predict_proba(te[C]); cl = list(mm.classes_)
    return pr[:, cl.index(1)] - pr[:, cl.index(-1)]
def s_learner(tr, te):
    st = pd.concat([tr[C].assign(retrieve=0, y=tr.c_none.values), tr[C].assign(retrieve=1, y=tr.c_bm25.values)])
    mm = HistGradientBoostingClassifier(max_iter=300, random_state=SEED, categorical_features=[c in CAT for c in C] + [False], **best['C']).fit(st[C + ['retrieve']], st.y)
    return mm.predict_proba(te[C].assign(retrieve=1))[:, 1] - mm.predict_proba(te[C].assign(retrieve=0))[:, 1]
acc['three-class'] = chosen(three_class(train, test), test); acc['S-learner'] = chosen(s_learner(train, test), test)
ours = acc['gain model, set C']
rng = np.random.default_rng(SEED + 11); boot = rng.integers(0, len(test), (1000, len(test)))
out['test_gap_ours_minus'] = {}
for k, a in acc.items():
    if k == 'gain model, set C':
        continue
    d = ours - a; bs = d[boot].mean(axis=1)
    out['test_gap_ours_minus'][k] = {'diff': float(100 * d.mean()), 'ci95': [float(100 * x) for x in np.quantile(bs, [.025, .975])]}

# 2. fold-wise paired comparison in CV
pc = best['C']; rows = []
for a, b in folds:
    tr, te = train.iloc[a], train.iloc[b]
    g = chosen(gain_scores(tr, te, C, pc), te).mean()
    p = chosen(-te.log_s_pop.to_numpy(), te).mean()
    nd = chosen(gbm(C, pc).fit(tr[C], 1 - tr.c_none).predict_proba(te[C])[:, 1], te).mean()
    rows.append({'gain_minus_pop': 100 * (g - p), 'gain_minus_need': 100 * (g - nd)})
F = pd.DataFrame(rows)
out['cv_fold_gaps'] = {c: {'per_fold': [round(x, 2) for x in F[c]], 'mean': float(F[c].mean()), 'std': float(F[c].std(ddof=1)),
                           'n_positive': int((F[c] > 0).sum())} for c in F}

# 3. relation slices on test
t = test.copy()
for k in ('gain model, set C', 'popularity threshold', 'P(wrong without retrieval), set C', 'gain model, set A'):
    t[k] = acc[k]
t['never retrieve'] = fixed['never retrieve']; t['always retrieve'] = fixed['always retrieve']
pols = ['never retrieve', 'always retrieve', 'popularity threshold', 'P(wrong without retrieval), set C', 'gain model, set A', 'gain model, set C']
rel = t.groupby('prop')[pols].mean()
out['relation_slices'] = {'n_relations': int(len(rel)),
                          'gain_best_or_tied': int((rel['gain model, set C'] >= rel.drop(columns='gain model, set C').max(axis=1) - 1e-12).sum()),
                          'gain_beats_always': int((rel['gain model, set C'] > rel['always retrieve']).sum()),
                          'gain_beats_pop': int((rel['gain model, set C'] > rel['popularity threshold']).sum()),
                          'table': {r: {c: round(100 * v, 1) for c, v in row.items()} for r, row in rel.iterrows()}}

# 4. H4 on the training split
name_cols = [c for c in ENG['subject name']]
out['h4_spearman_with_page_in_top3'] = {c: float(spearmanr(train[c], train.wiki_title_in_top3)[0]) for c in name_cols}

# 5. passage length
inp = [json.loads(l) for l in open(R / 'runs/popqa_bm25top3.jsonl')]
words = [len(r['user'].split()) for r in inp if r['setting'] != 'none']
out['prompt_words_with_passages'] = {'mean': float(np.mean(words)), 'std': float(np.std(words)), 'p5': float(np.percentile(words, 5)), 'p95': float(np.percentile(words, 95))}

(R / 'results/judge_checks2.json').write_text(json.dumps(out, indent=1)); print(json.dumps({k: v for k, v in out.items() if k != 'relation_slices'}, indent=1)); print({k: v for k, v in out['relation_slices'].items() if k != 'table'})
