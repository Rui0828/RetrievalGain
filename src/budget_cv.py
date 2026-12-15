"""Accuracy-budget curve of the gain model (set C) in subject-grouped 5-fold CV on the training split, to choose the
budget without the test split; Llama and Qwen labels. Output: results/budget_cv.json"""
import json, sys
from pathlib import Path
import numpy as np
base = Path(__file__).resolve().parents[1]
out = {}
for model in ('llama', 'qwen'):
    sys.argv = ['x', '--qwen'] if model == 'qwen' else ['x']
    g = {'__file__': str(base / 'src/experiment.py')}
    exec(open(base / 'src/experiment.py').read().split('# 1. hyperparameters')[0], g)
    g['ENG'].pop('retrieval match', None); C = g['A'] + [f for grp in g['ENG'].values() for f in grp]
    res = json.load(open(base / f"results/{'experiment_qwen' if model == 'qwen' else 'experiment'}.json"))
    pc = {k: (None if v == 'None' else v) for k, v in res['best_params']['C'].items()}
    tr = g['train']; curves = []
    for a, b in g['folds']:
        curves.append(g['summary'](g['gain_scores'](tr.iloc[a], tr.iloc[b], C, pc), tr.iloc[b])['curve'])
    c = np.mean(curves, axis=0)
    out[model] = {'cv_curve_mean': [round(float(x), 4) for x in c], 'cv_peak_budget': float(np.round(np.argmax(c) * 0.1, 1)), 'cv_peak_acc': float(c.max()),
                  'budgets_within_0.5pt_of_peak': [round(i * 0.1, 1) for i in range(11) if c.max() - c[i] <= 0.005]}
(base / 'results/budget_cv.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
