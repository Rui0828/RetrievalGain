"""Additional analyses for the final design (feature set C, parameters chosen by CV), test split unless stated.
1. Composition of the questions each policy selects at the 30% budget: helps / hurts / neither / both correct.
2. Learner choice: T-learner (two classifiers) against a three-class classifier of the gain and an S-learner (one
   classifier with a retrieve flag), by subject-grouped 5-fold CV on the training split and once on test.
3. Cost: wall-clock time of BM25 search, feature computation and the two classifiers per question; prompt tokens
   saved by skipping retrieval (Llama-3.1 tokenizer).
4. The first fix from the error analysis: when the answer with retrieval is a refusal, use the answer without it.
Output: results/extra.json"""
import json, os, re, time
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[1]
__file__ = str(R / 'src/experiment.py')
exec(open(__file__).read().split('# 1. hyperparameters')[0])
ENG.pop('retrieval match', None); C = A + [f for g in ENG.values() for f in g]
best = {k: {kk: (None if vv == 'None' else vv) for kk, vv in v.items()} for k, v in json.load(open(R / 'results/experiment.json'))['best_params'].items()}
pc = best['C']; m30 = lambda n: int(round(DECISION_BUDGET * n))
out = {}

# 1. composition of the selected questions
gain_s = gain_scores(train, test, C, pc)
need_s = gbm(C, pc).fit(train[C], 1 - train.c_none).predict_proba(test[C])[:, 1]
pop_s = -test.log_s_pop.to_numpy()
cat = np.select([test.gain == 1, test.gain == -1, (test.c_none == 0) & (test.c_bm25 == 0)], ['helps', 'hurts', 'neither'], 'both correct')
comp = {}
for k, sc in (('gain model', gain_s), ('need classifier', need_s), ('popularity threshold', pop_s), ('all test questions', None)):
    sel = np.arange(len(test)) if sc is None else np.argsort(-sc, kind='stable')[:m30(len(test))]
    comp[k] = {c: float((cat[sel] == c).mean()) for c in ('helps', 'hurts', 'neither', 'both correct')}
out['composition_at_30'] = comp

# 2. learner choice
def three_class(tr, te, cols, p):
    m = HistGradientBoostingClassifier(max_iter=300, random_state=SEED, categorical_features=[c in CAT for c in cols], **p).fit(tr[cols], tr.gain)
    pr = m.predict_proba(te[cols]); cl = list(m.classes_)
    return pr[:, cl.index(1)] - pr[:, cl.index(-1)]


def s_learner(tr, te, cols, p):
    stack = pd.concat([tr[cols].assign(retrieve=0, y=tr.c_none.values), tr[cols].assign(retrieve=1, y=tr.c_bm25.values)])
    mm = HistGradientBoostingClassifier(max_iter=300, random_state=SEED, categorical_features=[c in CAT for c in cols] + [False], **p).fit(stack[cols + ['retrieve']], stack.y)
    return mm.predict_proba(te[cols].assign(retrieve=1))[:, 1] - mm.predict_proba(te[cols].assign(retrieve=0))[:, 1]


learners = {'T-learner (two classifiers)': lambda tr, te: gain_scores(tr, te, C, pc), 'three-class gain classifier': lambda tr, te: three_class(tr, te, C, pc),
            'S-learner (one classifier, retrieve flag)': lambda tr, te: s_learner(tr, te, C, pc)}
lc = {}
for k, f in learners.items():
    cvv = [summary(f(train.iloc[a], train.iloc[b]), train.iloc[b])['acc_at_decision_budget'] for a, b in folds]
    lc[k] = {'cv_acc30': [float(np.mean(cvv)), float(np.std(cvv, ddof=1))], 'test_acc30': summary(f(train, test), test)['acc_at_decision_budget']}
out['learners'] = lc

# 3. cost
os.environ.setdefault('OPENAI_API_KEY', 'unused')
from pyserini.search.lucene import LuceneSearcher
searcher = LuceneSearcher.from_prebuilt_index('wikipedia-dpr-100w')
qs = test.question.tolist()[:500]
searcher.search(qs[0], k=10)
t0 = time.perf_counter()
for q in qs:
    hits = searcher.search(q, k=10); [searcher.doc(h.docid).raw() for h in hits[:3]]
bm25_ms = 1000 * (time.perf_counter() - t0) / len(qs)
mn = gbm(C, pc).fit(train[C], train.c_none); mb = gbm(C, pc).fit(train[C], train.c_bm25)
t0 = time.perf_counter()
for _ in range(20):
    mb.predict_proba(test[C]); mn.predict_proba(test[C])
gbm_us = 1e6 * (time.perf_counter() - t0) / (20 * len(test))
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('meta-llama/Llama-3.1-8B-Instruct')
rows = {r['id']: r for r in map(json.loads, open(R / 'runs/popqa_bm25top3.jsonl'))}
none_rows = {r['id']: r for r in map(json.loads, open(R / 'runs/popqa_none.jsonl'))}
ids = test.id.tolist()[:1000]
lt = np.mean([len(tok(rows[i]['user'])['input_ids']) for i in ids]); ln = np.mean([len(tok(none_rows[i]['user'])['input_ids']) for i in ids])
out['cost'] = {'bm25_top10_and_3_passages_ms_per_question': bm25_ms, 'two_gbm_inference_us_per_question': gbm_us,
               'prompt_tokens_with_passages': float(lt), 'prompt_tokens_without': float(ln),
               'prompt_tokens_saved_per_skipped_question': float(lt - ln)}

# 4. refusal fallback
gen = {}
for f, col in (('popqa_none', 'none'), ('popqa_bm25top3', 'bm25')):
    gen[col] = {r['id']: r['output'] for r in map(json.loads, open(R / f'runs/{f}.out.jsonl'))}
ans = {i: r['possible_answers'] for i, r in rows.items()}
REFUSAL = re.compile(r"not mentioned|not provided|no information|does not (mention|say|state|provide)|cannot be determined|unknown|not specified|not stated|i don't know|not available", re.I)
judge = lambda o, a: int(any(x.lower() in o.lower() for x in a))
d_all = d.copy()
d_all['refusal_bm25'] = [bool(REFUSAL.search(gen['bm25'][i])) for i in d_all.id]
d_all['c_bm25_fallback'] = [judge(gen['none'][i] if r else gen['bm25'][i], ans[i]) for i, r in zip(d_all.id, d_all.refusal_bm25)]
te = d_all[d_all.split == 'test'].reset_index(drop=True)
sel = np.zeros(len(te), bool); sel[np.argsort(-gain_s, kind='stable')[:m30(len(te))]] = True
out['refusal_fallback'] = {'refusal_rate_with_bm25_all': float(d_all.refusal_bm25.mean()),
                           'refusals_among_hurt_all': float(d_all[d_all.gain == -1].refusal_bm25.mean()),
                           'acc_bm25_all': float(d_all.c_bm25.mean()), 'acc_bm25_with_fallback_all': float(d_all.c_bm25_fallback.mean()),
                           'policy_test_acc30': float(np.where(sel, te.c_bm25, te.c_none).mean()),
                           'policy_test_acc30_with_fallback': float(np.where(sel, te.c_bm25_fallback, te.c_none).mean()),
                           'always_retrieve_test_with_fallback': float(te.c_bm25_fallback.mean())}
(R / 'results/extra.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
