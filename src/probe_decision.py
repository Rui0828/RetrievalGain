"""Probe of the retrieve-or-not decision on PopQA with the two runs (no retrieval, BM25 top-3).
Label: retrieval needed = wrong without retrieval. For a retrieval budget (share of questions that retrieve), the
policy retrieves for the questions with the highest predicted need and answers the rest without retrieval; its
accuracy uses the observed correctness of the chosen setting. Policies: popularity threshold (Mallen et al. 2023)
and gradient boosting on a few cheap features, both with subject-grouped 5-fold CV. Output: runs/probe_decision.json"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

R = Path(__file__).resolve().parents[1]
sc = pd.read_csv(R / 'runs/popqa_none.summary.scored.csv')[['id', 'correct']].rename(columns={'correct': 'c_none'})
gb = pd.DataFrame([json.loads(l) for l in open(R / 'runs/popqa_bm25top3.out.jsonl')])
ans = {r['id']: (r['possible_answers'], r['bm25']['scores']) for r in map(json.loads, open(R / 'runs/popqa_bm25top3.jsonl'))}
gb['c_bm25'] = [int(any(x.lower() in o.lower() for x in ans[i][0])) for i, o in zip(gb.id, gb.output)]
pq = pd.read_csv(R / 'data/popqa/popQA.tsv', sep='\t')
d = pq.merge(sc, on='id').merge(gb[['id', 'c_bm25']], on='id')
s = np.array([ans[i][1] for i in d.id])
d['bm25_top1'] = s[:, 0]; d['bm25_gap'] = s[:, 0] - s[:, 1]; d['bm25_mean10'] = s.mean(1)
d['log_s_pop'] = np.log10(d.s_pop.clip(lower=0) + 1); d['log_o_pop'] = np.log10(d.o_pop.clip(lower=0) + 1)
d['q_len'] = d.question.str.split().str.len(); d['prop_code'] = d.prop.astype('category').cat.codes
y = 1 - d.c_none.to_numpy()                                  # retrieval needed
out = {'n': len(d), 'acc_none': float(d.c_none.mean()), 'acc_bm25': float(d.c_bm25.mean()),
       'acc_oracle': float(np.maximum(d.c_none, d.c_bm25).mean()),
       'share': {'none_only': float(((d.c_none == 1) & (d.c_bm25 == 0)).mean()), 'bm25_only': float(((d.c_none == 0) & (d.c_bm25 == 1)).mean()),
                 'both': float(((d.c_none == 1) & (d.c_bm25 == 1)).mean()), 'neither': float(((d.c_none == 0) & (d.c_bm25 == 0)).mean())}}
X = d[['log_s_pop', 'log_o_pop', 'q_len', 'prop_code', 'bm25_top1', 'bm25_gap', 'bm25_mean10']]
p = np.zeros(len(d))
for tr, te in GroupKFold(5).split(X, y, groups=d.subj_id):
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, categorical_features=[3]).fit(X.iloc[tr], y[tr])
    p[te] = m.predict_proba(X.iloc[te])[:, 1]
# second policy: predict both outcomes and retrieve where the expected gain P(correct | BM25) - P(correct | none) is largest
pn, pb = np.zeros(len(d)), np.zeros(len(d))
for tr, te in GroupKFold(5).split(X, y, groups=d.subj_id):
    for target, arr in ((d.c_none.to_numpy(), pn), (d.c_bm25.to_numpy(), pb)):
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, categorical_features=[3]).fit(X.iloc[tr], target[tr])
        arr[te] = m.predict_proba(X.iloc[te])[:, 1]
gain = d.c_bm25.to_numpy() - d.c_none.to_numpy()
out['gain_label_share'] = {'helps': float((gain == 1).mean()), 'hurts': float((gain == -1).mean()), 'no_change': float((gain == 0).mean())}
scores = {'popularity': -d.log_s_pop.to_numpy(), 'gbm_wrong_without_retrieval': p, 'gbm_expected_gain': pb - pn}
out['auc_helps_vs_rest'] = {k: float(roc_auc_score((gain == 1).astype(int), v)) for k, v in scores.items()}
out['auc_need'] = {k: float(roc_auc_score(y, v)) for k, v in scores.items()}
cn, cb = d.c_none.to_numpy(), d.c_bm25.to_numpy()
curve = {}
for k, v in scores.items():
    order = np.argsort(-v); res = []
    for b in (0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0):
        ret = np.zeros(len(d), bool); ret[order[:int(round(b * len(d)))]] = True
        res.append([b, round(float(np.where(ret, cb, cn).mean()), 4)])
    curve[k] = res
out['accuracy_vs_retrieval_budget'] = curve
(R / 'runs/probe_decision.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
