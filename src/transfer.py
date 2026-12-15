"""Transfer: a gain model trained on Llama-3.1-8B labels decides retrieval for Qwen2.5-7B (test split, 30% budget),
compared with a gain model trained on Qwen's own labels and with the popularity threshold. Output: results/transfer.json"""
import json
from pathlib import Path
import numpy as np
__file__ = str(Path(__file__).resolve().parents[1] / 'src/experiment.py')
exec(open(__file__).read().split('# 1. hyperparameters')[0])
ENG.pop('retrieval match', None); C = A + [f for g in ENG.values() for f in g]
best = {k: {kk: (None if vv == 'None' else vv) for kk, vv in v.items()} for k, v in json.load(open(R / 'results/experiment.json'))['best_params'].items()}
bq = {k: {kk: (None if vv == 'None' else vv) for kk, vv in v.items()} for k, v in json.load(open(R / 'results/experiment_qwen.json'))['best_params'].items()}
ans = {r['id']: r['possible_answers'] for r in map(json.loads, open(R / 'runs/popqa_bm25top3.jsonl'))}
q = {}
for col, f in (('qn', 'qwen_none'), ('qb', 'qwen_bm25top3')):
    q[col] = {r['id']: int(any(x.lower() in r['output'].lower() for x in ans[r['id']])) for r in map(json.loads, open(R / f'runs/{f}.out.jsonl'))}
for t in (train, test):
    t['q_none'] = t.id.map(q['qn']); t['q_bm25'] = t.id.map(q['qb'])
trq = train.assign(c_none=train.q_none, c_bm25=train.q_bm25)
m = int(round(DECISION_BUDGET * len(test)))
def acc(score):
    ret = np.zeros(len(test), bool); ret[np.argsort(-score, kind='stable')[:m]] = True
    return float(np.where(ret, test.q_bm25, test.q_none).mean())
s_llama = gain_scores(train, test, C, best['C']); s_qwen = gain_scores(trq, test, C, bq['C'])
out = {'qwen_test_acc30': {'gain model trained on Llama labels': acc(s_llama), 'gain model trained on Qwen labels': acc(s_qwen),
                           'popularity threshold': acc(-test.log_s_pop.to_numpy()), 'always retrieve (100%)': float(test.q_bm25.mean()), 'never': float(test.q_none.mean())},
       'spearman_of_scores': float(pd.Series(s_llama).corr(pd.Series(s_qwen), method='spearman'))}
(R / 'results/transfer.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
