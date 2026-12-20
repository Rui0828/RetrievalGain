"""Published uncertainty baseline (Moskvoretskii et al., 2025): retrieve for the questions whose closed-book answer has
the highest Mean Entropy or Max Entropy (runs/{llama,qwen}_uncert.out.jsonl from run_llm_uncertainty.py). The ranking
needs no fitting, so cross-validation only reads the same folds as the other policies. Reported: CV and test accuracy
at the 30% budget, test AUBC, AUC for "retrieval helps", the paired bootstrap gap of our gain model on test, and how
often the regenerated closed-book answers match the original run. Output: results/uncertainty_baseline.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[1]
__file__ = str(R / 'src/experiment.py')
out = {}
for model, unc_file, none_file, flag in (('llama', 'llama_uncert', 'popqa_none', []), ('qwen', 'qwen_uncert', 'qwen_none', ['--qwen'])):
    sys.argv = ['x'] + flag
    g = {'__file__': str(R / 'src/experiment.py')}
    exec(open(R / 'src/experiment.py').read().split('# 1. hyperparameters')[0], g)
    g['ENG'].pop('retrieval match', None); C = g['A'] + [f for grp in g['ENG'].values() for f in grp]
    exp = json.load(open(R / f"results/experiment{'_qwen' if model == 'qwen' else ''}.json"))
    pc = {k: (None if v == 'None' else v) for k, v in exp['best_params']['C'].items()}
    U = {r['id']: r for r in map(json.loads, open(R / f'runs/{unc_file}.out.jsonl'))}
    orig = {r['id']: r['output'] for r in map(json.loads, open(R / f'runs/{none_file}.out.jsonl'))}
    same = np.mean([U[i]['output'].strip() == orig[i].strip() for i in U if i in orig])
    train, test, folds, summary, gain_scores = g['train'], g['test'], g['folds'], g['summary'], g['gain_scores']
    res = {'answers_identical_to_original_run': float(same)}
    m = int(round(g['DECISION_BUDGET'] * len(test)))
    ours_score = gain_scores(train, test, C, pc)

    def chosen(score, te, mm):
        sel = np.zeros(len(te), bool); sel[np.argsort(-score, kind='stable')[:mm]] = True
        return np.where(sel, te.c_bm25.to_numpy(), te.c_none.to_numpy()).astype(float)
    ours = chosen(ours_score, test, m)
    rng = np.random.default_rng(g['SEED'] + 13); boot = rng.integers(0, len(test), (1000, len(test)))
    for key in ('mean_entropy', 'max_entropy'):
        sc = lambda d: np.array([U[i][key] for i in d.id])
        cv = [summary(sc(train.iloc[b]), train.iloc[b])['acc_at_decision_budget'] for _, b in folds]
        te = summary(sc(test), test)
        d = ours - chosen(sc(test), test, m); bs = d[boot].mean(axis=1)
        res[key] = {'cv_acc30': [float(np.mean(cv)), float(np.std(cv, ddof=1))], 'test_acc30': te['acc_at_decision_budget'],
                    'test_aubc': te['aubc'], 'auc_helps': te['auc_helps'],
                    'gap_ours_minus': {'diff': float(100 * d.mean()), 'ci95': [float(100 * x) for x in np.quantile(bs, [.025, .975])]}}
    out[model] = res
(R / 'results/uncertainty_baseline.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
