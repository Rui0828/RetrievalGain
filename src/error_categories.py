"""Categorise every error of the frozen policy at the 30% budget on the test split: retrieved questions that
retrieval hurt (refusal or not, subject page in the BM25 top three or not) and skipped questions that retrieval
would fix (subject page in the top three or not, popularity tercile). Output: results/error_categories.json"""
import json, re
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]
__file__ = str(R / 'src/experiment.py')
exec(open(__file__).read().split('# 1. hyperparameters')[0])
ENG.pop('retrieval match', None); C = A + [f for g in ENG.values() for f in g]
best = {k: {kk: (None if vv == 'None' else vv) for kk, vv in v.items()} for k, v in json.load(open(R / 'results/experiment.json'))['best_params'].items()}
s = gain_scores(train, test, C, best['C']); m = int(round(DECISION_BUDGET * len(test)))
t = test.copy(); t['ret'] = False; t.loc[np.argsort(-s, kind='stable')[:m], 'ret'] = True
gen = {r['id']: r['output'] for r in map(json.loads, open(R / 'runs/popqa_bm25top3.out.jsonl'))}
REFUSAL = re.compile(r"not mentioned|not provided|no information|does not (mention|say|state|provide)|cannot be determined|unknown|not specified|not stated|i don't know|not available", re.I)
hurt = t[t.ret & (t.gain == -1)].copy(); miss = t[~t.ret & (t.gain == 1)].copy()
hurt['refusal'] = [bool(REFUSAL.search(gen[i])) for i in hurt.id]
q = pd.qcut(train.log_s_pop, 3, retbins=True)[1]
miss['pop_tercile'] = np.digitize(miss.log_s_pop, q[1:-1])
t['refusal'] = [bool(REFUSAL.search(gen[i])) for i in t.id]
out = {'fallback_extra_calls_share_of_retrieved': float(t[t.ret].refusal.mean()), 'n_retrieved': int(t.ret.sum()),
       'retrieved_hurt': {'n': len(hurt), 'refusal': int(hurt.refusal.sum()), 'page_in_top3': int(hurt.wiki_title_in_top3.sum()),
                          'non_refusal_page_in_top3': int(((~hurt.refusal) & (hurt.wiki_title_in_top3 == 1)).sum())},
       'skipped_would_help': {'n': len(miss), 'page_in_top3': int(miss.wiki_title_in_top3.sum()),
                              'popularity_tercile_counts_low_mid_high': [int((miss.pop_tercile == k).sum()) for k in range(3)]}}
(R / 'results/error_categories.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
