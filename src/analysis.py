"""Section 8 analyses on the held-out test split with the frozen design (feature set C, parameters chosen by CV).
1. Permutation importance of every feature in the final gain model: drop in test accuracy at the 30% budget when the
   feature is shuffled (mean of 20 shuffles), with a 95% interval from 200 bootstrap resamples of test questions.
   Groups are also shuffled jointly, since popularity columns are redundant with each other.
2. Largest-error cases: test questions where the policy's decision cost the most, i.e. predicted gain far from the
   observed gain, with their inputs and both model answers.
Output: results/analysis.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

__file__ = str(Path(__file__).resolve())
R = Path(__file__).resolve().parents[1]
exec(open(R / 'src/experiment.py').read().split('# 1. hyperparameters')[0])
ENG.pop('retrieval match', None); C = A + [f for g in ENG.values() for f in g]
best = {k: {kk: (None if vv == 'None' else vv) for kk, vv in v.items()} for k, v in json.load(open(R / 'results/experiment.json'))['best_params'].items()}
pc = best['C']
mn = gbm(C, pc).fit(train[C], train.c_none); mb = gbm(C, pc).fit(train[C], train.c_bm25)
cn, cb = test.c_none.to_numpy(), test.c_bm25.to_numpy(); m = int(round(DECISION_BUDGET * len(test)))


def outcome(X):
    s = mb.predict_proba(X[C])[:, 1] - mn.predict_proba(X[C])[:, 1]
    ret = np.zeros(len(X), bool); ret[np.argsort(-s, kind='stable')[:m]] = True
    return np.where(ret, cb, cn), s


y0, s0 = outcome(test)
rng = np.random.default_rng(SEED + 2); boot = rng.integers(0, len(test), (200, len(test)))
units = {f: [f] for f in C}; units.update({f'[group] {g}': cols for g, cols in ENG.items()}); units['[group] raw columns (set A)'] = A
imp = {}
for name, cols in units.items():
    drops = []
    for k in range(20):
        X = test.copy(); perm = np.random.default_rng(SEED + 100 + k).permutation(len(X))
        for c in cols:
            X[c] = X[c].to_numpy()[perm]
        drops.append(y0 - outcome(X)[0])
    dvec = np.mean(drops, axis=0)
    bs = dvec[boot].mean(axis=1)
    imp[name] = {'drop_acc_at_30': float(dvec.mean()), 'ci95': [float(x) for x in np.quantile(bs, [.025, .975])]}

# largest-error cases: decisions with the largest cost, by sign of the mistake
t = test.copy(); t['pred_gain'] = s0; t['retrieved'] = False; t.loc[np.argsort(-s0, kind='stable')[:m], 'retrieved'] = True
gen = {}
for f, col in (('popqa_none', 'ans_none'), ('popqa_bm25top3', 'ans_bm25')):
    gen[col] = {r['id']: r['output'].strip() for r in map(json.loads, open(R / f'runs/{f}.out.jsonl'))}
inp = {r['id']: r for r in map(json.loads, open(R / 'runs/popqa_bm25top3.jsonl'))}
cases = []
hurt_retrieved = t[(t.retrieved) & (t.gain == -1)].sort_values('pred_gain', ascending=False).head(3)
help_skipped = t[(~t.retrieved) & (t.gain == 1)].sort_values('pred_gain').head(3)
for kind, rows in (('retrieved, retrieval hurt', hurt_retrieved), ('skipped, retrieval would help', help_skipped)):
    for r in rows.itertuples():
        cases.append({'kind': kind, 'id': int(r.id), 'question': r.question, 'relation': r.prop, 's_pop': int(r.s_pop), 'gold': inp[r.id]['possible_answers'][:3],
                      'pred_gain': round(float(r.pred_gain), 3), 'wiki_title_in_top3': int(r.wiki_title_in_top3), 'bm25_top1_minus_mean': round(float(r.bm25_top1_minus_mean), 2),
                      'answer_without': gen['ans_none'][r.id], 'answer_with_bm25': gen['ans_bm25'][r.id]})
# shared pattern among all mistakes of the policy
t['cost'] = np.where(t.retrieved, (t.gain == -1).astype(int), (t.gain == 1).astype(int))
pattern = {'retrieved_and_hurt': int(((t.retrieved) & (t.gain == -1)).sum()), 'skipped_and_would_help': int(((~t.retrieved) & (t.gain == 1)).sum()),
           'hurt_among_retrieved_by_title_match': t[t.retrieved].groupby('wiki_title_in_top3').apply(lambda g: float((g.gain == -1).mean())).to_dict(),
           'help_missed_by_title_match': t[~t.retrieved].groupby('wiki_title_in_top3').apply(lambda g: float((g.gain == 1).mean())).to_dict(),
           'hurt_among_retrieved_by_popularity_tercile': t[t.retrieved].groupby(pd.qcut(t[t.retrieved].log_s_pop, 3, labels=False)).apply(lambda g: float((g.gain == -1).mean())).to_dict()}
out = {'acc_at_30_unshuffled': float(y0.mean()), 'importance': imp, 'cases': cases, 'pattern': pattern}
(R / 'results/analysis.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))
for k, v in sorted(imp.items(), key=lambda kv: -kv[1]['drop_acc_at_30']):
    print(f"{k:42s} drop {v['drop_acc_at_30']:+.4f} CI [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
print(json.dumps(pattern, indent=1))
for c in cases: print(c)
