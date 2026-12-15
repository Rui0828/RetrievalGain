"""Score LLM outputs against PopQA's answer lists and summarise accuracy by subject popularity.
A generation counts as correct when any accepted answer appears in it, case-insensitively (PopQA's own rule).
Usage: evaluate.py --inp PROMPTS.jsonl --gen OUTPUTS.jsonl --out SUMMARY.json"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument('--inp', required=True); ap.add_argument('--gen', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args()
ans = {(r['id'], r['setting']): r['possible_answers'] for r in map(json.loads, open(a.inp))}
gen = pd.DataFrame([json.loads(l) for l in open(a.gen)])
gen['correct'] = [int(any(x.lower() in o.lower() for x in ans[(i, s)])) for i, s, o in zip(gen.id, gen.setting, gen.output)]
pq = pd.read_csv(Path(__file__).resolve().parents[1] / 'data/popqa/popQA.tsv', sep='\t')[['id', 'prop', 's_pop', 'o_pop']]
gen = gen.merge(pq, on='id')
out = {}
for s, g in gen.groupby('setting'):
    g = g.copy(); g['pop_bin'] = pd.qcut(np.log10(g.s_pop.clip(lower=0) + 1), 5, labels=False, duplicates='drop')
    out[s] = {'n': len(g), 'accuracy': float(g.correct.mean()),
              'accuracy_by_popularity_quintile': g.groupby('pop_bin').correct.mean().round(3).tolist(),
              'auc_log_s_pop': float(roc_auc_score(g.correct, np.log10(g.s_pop.clip(lower=0) + 1))),
              'auc_log_o_pop': float(roc_auc_score(g.correct, np.log10(g.o_pop.clip(lower=0) + 1))),
              'accuracy_by_relation': g.groupby('prop').correct.mean().round(3).sort_values().to_dict()}
Path(a.out).write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
gen.to_csv(Path(a.out).with_suffix('.scored.csv'), index=False)
