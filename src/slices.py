"""Slice-level test accuracy of the policies at the 30% budget (the policy ranks all test questions; accuracy is then
read inside each slice): subject popularity quintiles (cut on the training split) and whether the subject's page is in
the BM25 top three. Output: results/slices.json"""
import json
from pathlib import Path
import numpy as np, pandas as pd
__file__ = str(Path(__file__).resolve().parents[1] / 'src/experiment.py')
exec(open(__file__).read().split('# 1. hyperparameters')[0])
ENG.pop('retrieval match', None); C = A + [f for g in ENG.values() for f in g]
best = {k: {kk: (None if vv == 'None' else vv) for kk, vv in v.items()} for k, v in json.load(open(R / 'results/experiment.json'))['best_params'].items()}
m = int(round(DECISION_BUDGET * len(test)))
scores = {'gain model, set C': gain_scores(train, test, C, best['C']), 'gain model, set A': gain_scores(train, test, A, best['A']),
          'popularity threshold': -test.log_s_pop.to_numpy()}
edges = np.quantile(train.log_s_pop, [.2, .4, .6, .8])
slc = {f'popularity Q{i + 1}': (np.digitize(test.log_s_pop, edges) == i) for i in range(5)}
slc['subject page in top 3'] = test.wiki_title_in_top3.to_numpy() == 1; slc['subject page not in top 3'] = test.wiki_title_in_top3.to_numpy() == 0
out = {}
for name, mask in slc.items():
    row = {'n': int(mask.sum()), 'never': float(test.c_none[mask].mean()), 'always': float(test.c_bm25[mask].mean())}
    for k, sc in scores.items():
        ret = np.zeros(len(test), bool); ret[np.argsort(-sc, kind='stable')[:m]] = True
        row[k] = float(np.where(ret, test.c_bm25, test.c_none)[mask].mean()); row[k + ' share retrieved'] = float(ret[mask].mean())
    out[name] = row
(R / 'results/slices.json').write_text(json.dumps(out, indent=1))
for k, v in out.items(): print(f"{k:28s} n={v['n']:4d} never {v['never']:.3f} always {v['always']:.3f} pop {v['popularity threshold']:.3f} A {v['gain model, set A']:.3f} C {v['gain model, set C']:.3f} (C retrieves {v['gain model, set C share retrieved']:.2f})")
