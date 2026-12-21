"""Generate every number (generated/numbers.tex), the result tables (generated/tab_*.tex) and the accuracy-budget
figure (figures/budget.pdf) of the final-project paper from the result files, so the text carries no hand-typed number.
Sources: ../results/{experiment,experiment_qwen,experiment_cv_without_match,eda,analysis}.json, ../data/features.parquet."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

P = Path(__file__).resolve().parent; R = P.parent / 'results'; OUT = P / 'generated'; OUT.mkdir(exist_ok=True)
ex = json.loads((R / 'experiment.json').read_text()); qw = json.loads((R / 'experiment_qwen.json').read_text())
eda = json.loads((R / 'eda.json').read_text()); an = json.loads((R / 'analysis.json').read_text())
d = pd.read_parquet(P.parent / 'data/features.parquet')
M = {}
pct = lambda x: f'{100 * x:.1f}'; f3 = lambda x: f'{x:.3f}'; pp = lambda c: f'[{100 * c[0]:+.1f}, {100 * c[1]:+.1f}]'

# data
M['nQ'] = f'{len(d):,}'; M['nSubj'] = f"{d.subj_id.nunique():,}"; M['nRel'] = str(d.prop.nunique())
M['nTrain'] = f"{ex['n_train']:,}"; M['nTest'] = f"{ex['n_test']:,}"
M['nTrainSubj'] = f"{d[d.split == 'train'].subj_id.nunique():,}"; M['nTestSubj'] = f"{d[d.split == 'test'].subj_id.nunique():,}"
M['popMedian'] = f"{int(d.s_pop.median()):,}"; M['popMin'] = f"{int(d.s_pop.min()):,}"; M['popMax'] = f"{int(d.s_pop.max()):,}"
M['accNone'] = pct(d.c_none.mean()); M['accBm'] = pct(d.c_bm25.mean()); M['accOracle'] = pct(np.maximum(d.c_none, d.c_bm25).mean())
M['shareHelps'] = pct((d.gain == 1).mean()); M['shareHurts'] = pct((d.gain == -1).mean())
_eda = json.loads((R / 'eda.json').read_text()); M['trainHelps'] = pct(_eda['helps']); M['trainHurts'] = pct(_eda['hurts'])   # training split, for Figure 2(b)
M['shareNeither'] = pct(((d.c_none == 0) & (d.c_bm25 == 0)).mean()); M['shareBoth'] = pct(((d.c_none == 1) & (d.c_bm25 == 1)).mean())
# EDA (training split)
q = eda['by_popularity_quintile']
M['edaHelpsQone'] = pct(q['0']['helps']); M['edaHelpsQfive'] = pct(q['4']['helps']); M['edaHurtsQone'] = pct(q['0']['hurts']); M['edaHurtsQfive'] = pct(q['4']['hurts'])
M['edaAccNoneQfive'] = pct(q['4']['acc_none']); M['edaAccBmQfive'] = pct(q['4']['acc_bm25'])
t = eda['by_wiki_title_in_top3']
M['edaHelpsTitle'] = pct(t['yes']['helps']); M['edaHurtsTitle'] = pct(t['yes']['hurts']); M['edaHelpsNoTitle'] = pct(t['no']['helps']); M['edaHurtsNoTitle'] = pct(t['no']['hurts'])
M['edaNTitle'] = f"{t['yes']['n']:,}"
fa = eda['feature_association']
M['miTitle'] = f"{fa['wiki_title_in_top3']['mi_helps']:.3f}"; M['rhoTitle'] = f"{fa['wiki_title_in_top3']['spearman_helps']:.2f}"
M['rhoPopHelps'] = f"{fa['log_s_pop']['spearman_helps']:.2f}"; M['rhoPopHurts'] = f"{fa['log_s_pop']['spearman_hurts']:.2f}"
# hyperparameters
bp = ex['best_params']
for k in ('A', 'B', 'C'):
    M[f'depth{k}'] = str(bp[k]['max_depth']); M[f'lr{k}'] = str(bp[k]['learning_rate'])
M['setBfeatures'] = ', '.join(x.replace('_', '\\_') for x in ex['set_B_features_on_full_train'])
# main results
T, CV = ex['test'], ex['cv']
key = {'never retrieve': 'Never', 'always retrieve': 'Always', 'random': 'Random', 'popularity threshold': 'Pop',
       'P(wrong without retrieval), set C': 'Need', 'gain model, set A': 'GainA', 'gain model, set B': 'GainB', 'gain model, set C': 'GainC',
       'gain model, set C without retrieval evidence': 'NoRet', 'gain model, set C without popularity': 'NoPop',
       'gain model, set C without subject name': 'NoName', 'gain model, set C without question form': 'NoForm'}
for k, m in key.items():
    M[f'test{m}'] = pct(T[k]['acc_at_decision_budget']); M[f'cv{m}'] = pct(CV[k]['acc_at_decision_budget'][0]); M[f'cvsd{m}'] = pct(CV[k]['acc_at_decision_budget'][1])
    M[f'aubc{m}'] = pct(T[k]['aubc']); M[f'aucHelps{m}'] = f"{T[k]['auc_helps']:.2f}"
    M[f'qtest{m}'] = pct(qw['test'][k]['acc_at_decision_budget']); M[f'qcv{m}'] = pct(qw['cv'][k]['acc_at_decision_budget'][0])
ci = ex['test_ci_acc_at_30pct']
M['ciPop'] = pp(ci['gain C minus popularity threshold']); M['ciA'] = pp(ci['gain C minus gain model, set A']); M['ciB'] = pp(ci['gain C minus gain model, set B'])
# the text quotes the same paired bootstrap as the Delta column of the main table (results/judge_checks2.json)
_jg = json.loads((R / 'judge_checks2.json').read_text())['test_gap_ours_minus']
M['ciNeed'] = pp([x / 100 for x in _jg['P(wrong without retrieval), set C']['ci95']]); M['ciAlways'] = pp([x / 100 for x in _jg['always retrieve']['ci95']])   # stored in points
qci = qw['test_ci_acc_at_30pct']
M['qciPop'] = pp(qci['gain C minus popularity threshold']); M['qciAlways'] = pp(qci['gain C at 30% minus always retrieve (100%)'])
M['gainOverAlways'] = f"{100 * (T['gain model, set C']['acc_at_decision_budget'] - T['always retrieve']['acc_at_decision_budget']):.1f}"
popcurve = T['popularity threshold']['curve']; M['popBest'] = pct(max(popcurve)); M['popBestBudget'] = str(int(100 * np.round(np.argmax(popcurve) * 0.1, 1)))
gc = T['gain model, set C']['curve']; M['gainBest'] = pct(max(gc)); M['gainBestBudget'] = str(int(100 * np.round(np.argmax(gc) * 0.1, 1)))
# Qwen labels
qd = d.copy(); ans = {r['id']: r['possible_answers'] for r in map(json.loads, open(P.parent / 'runs/popqa_bm25top3.jsonl'))}
for col, f in (('qn', 'qwen_none'), ('qb', 'qwen_bm25top3')):
    mm = {r['id']: int(any(x.lower() in r['output'].lower() for x in ans[r['id']])) for r in map(json.loads, open(P.parent / f'runs/{f}.out.jsonl'))}
    qd[col] = qd.id.map(mm)
M['qAccNone'] = pct(qd.qn.mean()); M['qAccBm'] = pct(qd.qb.mean()); M['qHelps'] = pct((qd.qb - qd.qn == 1).mean()); M['qHurts'] = pct((qd.qb - qd.qn == -1).mean())
M['labelAgree'] = pct(((qd.qb - qd.qn) == d.gain).mean())
# importance
imp = an['importance']
M['impRet'] = pct(imp['[group] retrieval evidence']['drop_acc_at_30']); M['impRetCI'] = pp(imp['[group] retrieval evidence']['ci95'])
M['impTitle'] = pct(imp['wiki_title_in_top3']['drop_acc_at_30']); M['impTitleCI'] = pp(imp['wiki_title_in_top3']['ci95'])
M['impPop'] = pct(imp['[group] popularity']['drop_acc_at_30']); M['impPopCI'] = pp(imp['[group] popularity']['ci95'])
pat = an['pattern']; M['nHurtRetrieved'] = str(pat['retrieved_and_hurt']); M['nHelpSkipped'] = str(pat['skipped_and_would_help'])
M['DECISIONPCT'] = str(int(100 * ex['decision_budget']))
(OUT / 'numbers.tex').write_text(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in M.items()))

# Table: main results
rows = [('Never retrieve', 'never retrieve'), ('Always retrieve', 'always retrieve'), ('Random', 'random'),
        ('Popularity threshold', 'popularity threshold'), ('Need classifier', 'P(wrong without retrieval), set C'), None,
        ('\\textbf{Gain model (ours)}', 'gain model, set C')]
cand = [k for _, k in [r for r in rows if r]]
bt = max(T[k]['acc_at_decision_budget'] for k in cand); bc = max(CV[k]['acc_at_decision_budget'][0] for k in cand)
ba = max(T[k]['aubc'] for k in cand); bq = max(qw['test'][k]['acc_at_decision_budget'] for k in cand); bqc = max(qw['cv'][k]['acc_at_decision_budget'][0] for k in cand)
bh = max(T[k]['auc_helps'] for k in cand)
bqa = max(qw['test'][k]['aubc'] for k in cand); bqh = max(qw['test'][k]['auc_helps'] for k in cand)
B = lambda v, b, s: f'\\textbf{{{s}}}' if abs(v - b) < 1e-12 else s
def auc_cell(k, TT=None, b=None):
    TT, b = (T, bh) if TT is None else (TT, b)
    if k in ('never retrieve', 'always retrieve'):
        return 'N/A'
    return B(TT[k]['auc_helps'], b, f"{TT[k]['auc_helps']:.2f}")


jc2 = json.loads((R / 'judge_checks2.json').read_text())['test_gap_ours_minus']
def pad(x, w):
    # pad with phantom digits so every cell in a column has the same width and the decimal points line up
    v = f"{x:+.1f}"
    return '\\phantom{' + '0' * (w - len(v)) + '}{' + v + '}' if len(v) < w else v


def gap_fmt(g, w):
    return f"${pad(g['diff'], w[0])}$ {{\\tiny[${pad(g['ci95'][0], w[1])}$, ${pad(g['ci95'][1], w[2])}$]}}"


_ub = json.loads((R / 'uncertainty_baseline.json').read_text())
qg = json.loads((R / 'qwen_gaps.json').read_text())
_w = lambda gs: tuple(max(len(f"{x:+.1f}") for x in xs) for xs in zip(*[[g['diff'], g['ci95'][0], g['ci95'][1]] for g in gs]))
WM = _w(list(jc2.values()) + [_ub['llama'][k]['gap_ours_minus'] for k in ('mean_entropy', 'max_entropy')])   # ablation rows are in jc2 too
WQ = _w(list(qg.values()) + [_ub['qwen'][k]['gap_ours_minus'] for k in ('mean_entropy', 'max_entropy')])


def gap_cell(k, w):
    if k not in jc2:
        return ''
    return gap_fmt(jc2[k], w)


lines = []
for r in rows:
    if r is None:
        lines.append('\\midrule[\\lightrulewidth]'); continue
    n, k = r
    lines.append(f"{n} & {B(CV[k]['acc_at_decision_budget'][0], bc, pct(CV[k]['acc_at_decision_budget'][0]))} {{\\tiny$\\pm${pct(CV[k]['acc_at_decision_budget'][1])}}} & "
                 f"{B(T[k]['acc_at_decision_budget'], bt, pct(T[k]['acc_at_decision_budget']))} & {gap_cell(k, WM)} & {B(T[k]['aubc'], ba, pct(T[k]['aubc']))} & "
                 f"{auc_cell(k)} & "
                 f"{B(qw['cv'][k]['acc_at_decision_budget'][0], bqc, pct(qw['cv'][k]['acc_at_decision_budget'][0]))} {{\\tiny$\\pm${pct(qw['cv'][k]['acc_at_decision_budget'][1])}}} & "
                 f"{B(qw['test'][k]['acc_at_decision_budget'], bq, pct(qw['test'][k]['acc_at_decision_budget']))} & "
                 f"{gap_fmt(qg[k], WQ) if k in qg else ''} & {B(qw['test'][k]['aubc'], bqa, pct(qw['test'][k]['aubc']))} & {auc_cell(k, qw['test'], bqh)} \\\\")
ub = json.loads((R / 'uncertainty_baseline.json').read_text())
urows = []
for key, name in (('mean_entropy', 'Mean entropy'), ('max_entropy', 'Max entropy')):
    L, Q = ub['llama'][key], ub['qwen'][key]; gp = L['gap_ours_minus']
    urows.append(f"{name} & {pct(L['cv_acc30'][0])} {{\\tiny$\\pm${pct(L['cv_acc30'][1])}}} & {pct(L['test_acc30'])} & "
                 f"{gap_fmt(gp, WM)} & {pct(L['test_aubc'])} & {L['auc_helps']:.2f} & "
                 f"{pct(Q['cv_acc30'][0])} {{\\tiny$\\pm${pct(Q['cv_acc30'][1])}}} & {pct(Q['test_acc30'])} & "
                 f"{gap_fmt(Q['gap_ours_minus'], WQ)} & {pct(Q['test_aubc'])} & {Q['auc_helps']:.2f} \\\\")
k = lines.index('\\midrule[\\lightrulewidth]'); lines[k:k] = urows
M_unc = {'uncMaxTest': pct(ub['llama']['max_entropy']['test_acc30']), 'uncMeanTest': pct(ub['llama']['mean_entropy']['test_acc30']),
         'uncMaxGapCI': f"[{ub['llama']['max_entropy']['gap_ours_minus']['ci95'][0]:+.1f}, {ub['llama']['max_entropy']['gap_ours_minus']['ci95'][1]:+.1f}]",
         'uncAucMax': f"{max(ub['llama'][k]['auc_helps'] for k in ('mean_entropy', 'max_entropy')):.2f}",
         'uncSameLlama': f"{100 * ub['llama']['answers_identical_to_original_run']:.1f}"}
with open(OUT / 'numbers.tex', 'a') as f:
    f.write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in M_unc.items()))
# teammate checks: need classifier tuned on its own, 10 resplits with tuning, leave-relation-out
_nt = json.loads((R / 'need_tuning.json').read_text()); _rs = json.loads((R / 'resplit.json').read_text()); _lr = json.loads((R / 'leave_relation_out.json').read_text())
_ntacc = [100 * v['acc_at_decision_budget'] for k, v in _nt['test'].items() if k.startswith('need, tuned')]
_g = _rs['gaps_points']; _pb = _lr['pooled_budget']
M_tm = {'needTunedLo': f"{min(_ntacc):.1f}", 'needTunedHi': f"{max(_ntacc):.1f}", 'rsN': str(_rs['n_splits']),
        'rsGain': f"{_rs['accuracy_at_30pct_percent']['gain_C']['mean']:.1f}", 'rsGainSd': f"{_rs['accuracy_at_30pct_percent']['gain_C']['std']:.1f}",
        'rsAlw': f"{_g['gain_C minus always']['mean']:.1f}", 'rsAlwSd': f"{_g['gain_C minus always']['std']:.1f}",
        'rsPop': f"{_g['gain_C minus popularity']['mean']:.1f}", 'rsPopSd': f"{_g['gain_C minus popularity']['std']:.1f}",
        'rsAllPos': str(min(_g[k]['n_positive'] for k in _g)),
        'lroGain': f"{_pb['accuracy_percent']['gain_lro']:.1f}", 'lroDrop': f"{_pb['gaps']['gain_in minus gain_lro']['diff']:.1f}",
        'lroDropCI': '[{:+.1f}, {:+.1f}]'.format(*_pb['gaps']['gain_in minus gain_lro']['ci95']).replace('-0.0', '0.0'),
        'lroAlwCI': '[{:+.1f}, {:+.1f}]'.format(*_pb['gaps']['gain_lro minus always']['ci95'])}
assert all(_g[k]['n_positive'] == _rs['n_splits'] for k in _g)
with open(OUT / 'numbers.tex', 'a') as f:
    f.write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in M_tm.items()))
(OUT / 'tab_main.tex').write_text('\n'.join(lines) + '\n\\bottomrule\n')

# Table: feature ablation (same learner, split and tuning; only the feature set changes)
arows = [('\\textbf{Gain model (ours)}', 'gain model, set C'), None,
         ('raw columns only', 'gain model, set A'), ('top-5 by MI', 'gain model, set B'), None,
         ('w/o retrieval evidence', 'gain model, set C without retrieval evidence'), ('w/o popularity', 'gain model, set C without popularity'),
         ('w/o subject name', 'gain model, set C without subject name'), ('w/o question form', 'gain model, set C without question form')]
jc = json.loads((R / 'judge_checks.json').read_text())
acand = [k for _, k in [r for r in arows if r]]
abc = max(round(100 * CV[k]['acc_at_decision_budget'][0], 1) for k in acand); abt = max(round(100 * T[k]['acc_at_decision_budget'], 1) for k in acand)
aba = max(round(100 * T[k]['aubc'], 1) for k in acand)
Bv = lambda v, b: f'\\textbf{{{v:.1f}}}' if round(v, 1) == b else f'{v:.1f}'
alines = []
for r in arows:
    if r is None:
        alines.append('\\cmidrule(lr){1-5}'); continue
    n, k = r
    alines.append(f"{n} & {Bv(100 * CV[k]['acc_at_decision_budget'][0], abc)} {{\\tiny$\\pm${pct(CV[k]['acc_at_decision_budget'][1])}}} & "
                  f"{Bv(100 * T[k]['acc_at_decision_budget'], abt)} & {gap_cell(k, (4, 4, 4))} & {Bv(100 * T[k]['aubc'], aba)} \\\\")
alt = [('three-class classifier', jc['learners']['three-class'], 'three-class'), ('S-learner', jc['learners']['S-learner'], 'S-learner')]
abc = max([abc] + [round(100 * v['cv_acc30'][0], 1) for _, v, _ in alt]); abt = max([abt] + [round(100 * v['test_acc30'], 1) for _, v, _ in alt])
aba = max([aba] + [round(100 * v['test_aubc'], 1) for _, v, _ in alt])
alines = []
for r in arows:
    if r is None:
        alines.append('\\cmidrule(lr){1-5}'); continue
    n, k = r
    alines.append(f"{n} & {Bv(100 * CV[k]['acc_at_decision_budget'][0], abc)} {{\\tiny$\\pm${pct(CV[k]['acc_at_decision_budget'][1])}}} & "
                  f"{Bv(100 * T[k]['acc_at_decision_budget'], abt)} & {gap_cell(k, (4, 4, 4))} & {Bv(100 * T[k]['aubc'], aba)} \\\\")
alines.append('\\cmidrule(lr){1-5}')
for n, v, key in alt:
    alines.append(f"{n} & {Bv(100 * v['cv_acc30'][0], abc)} {{\\tiny$\\pm${pct(v['cv_acc30'][1])}}} & {Bv(100 * v['test_acc30'], abt)} & {gap_cell(key, (4, 4, 4))} & {Bv(100 * v['test_aubc'], aba)} \\\\")
(OUT / 'tab_ablation.tex').write_text('\n'.join(alines) + '\n\\bottomrule\n')
# macros from the reviewer checks (src/judge_checks.py)
J = {'needAucCV': f"{jc['need_auc_own_label']['cv'][0]:.2f}", 'needAucTest': f"{jc['need_auc_own_label']['test']:.2f}",
     'topkSpread': f"{100 * (max(v[0] for v in jc['topk_cv_acc30'].values()) - min(v[0] for v in jc['topk_cv_acc30'].values())):.1f}",
     'iterSpread': f"{100 * (max(v[0] for v in jc['iterations_cv_acc30'].values()) - min(v[0] for v in jc['iterations_cv_acc30'].values())):.1f}",
     'foldStd': pct(jc['folds_cv_acc30']['5'][1]), 'cvTenFold': pct(jc['folds_cv_acc30']['10'][0]),
     'fbTrAlwaysB': pct(jc['fallback_train']['always_before']), 'fbTrAlwaysA': pct(jc['fallback_train']['always_after']),
     'fbTrPolB': pct(jc['fallback_train']['policy_oof_before']), 'fbTrPolA': pct(jc['fallback_train']['policy_oof_after']),
     'rhoPopPage': f"{jc['spearman_train']['log_pop_vs_page_in_top3']:.2f}",
     'ciLowMin': f"{min(v['ci95'][0] for v in jc['gain_minus_pop_by_budget'].values()):+.1f}",
     'impRel': pct(imp['prop_code']['drop_acc_at_30']), 'impRelCI': pp(imp['prop_code']['ci95']),
     'miFifth': f"{sorted((v['mi_helps'] for v in eda['feature_association'].values()), reverse=True)[4]:.3f}",
     'rhoTitleHelps': f"{eda['feature_association']['wiki_title_in_top3']['spearman_helps']:.2f}",
     'rhoParenHelps': f"{eda['feature_association']['name_has_paren']['spearman_helps']:.2f}",
     'ablRetDrop': f"{100 * (T['gain model, set C']['acc_at_decision_budget'] - T['gain model, set C without retrieval evidence']['acc_at_decision_budget']):.1f}",
     'refAlwaysTestGain': (lambda r: f"{100 * (r['always_retrieve_test_with_fallback'] - T['always retrieve']['acc_at_decision_budget']):.1f}")(json.loads((R / 'extra.json').read_text())['refusal_fallback']),
     'refPolicyTestGain': (lambda r: f"{100 * (r['policy_test_acc30_with_fallback'] - r['policy_test_acc30']):.1f}")(json.loads((R / 'extra.json').read_text())['refusal_fallback']),
     **(lambda ec: {'errHurtN': str(ec['retrieved_hurt']['n']), 'errHurtPage': str(ec['retrieved_hurt']['page_in_top3']), 'errHurtRef': str(ec['retrieved_hurt']['refusal']),
        'errMissN': str(ec['skipped_would_help']['n']), 'errMissPage': str(ec['skipped_would_help']['page_in_top3']),
        'errMissPopHigh': str(ec['skipped_would_help']['popularity_tercile_counts_low_mid_high'][2]),
        'fbExtraPct': f"{100 * ec['fallback_extra_calls_share_of_retrieved']:.1f}"})(json.loads((R / 'error_categories.json').read_text())),
     'impPopQ': (lambda F: f"{imp['[group] popularity']['drop_acc_at_30'] * (F.split == 'test').sum():.0f}")(pd.read_parquet(R.parent / 'data/features.parquet')),
     'impRetQ': (lambda F: f"{imp['[group] retrieval evidence']['drop_acc_at_30'] * (F.split == 'test').sum():.0f}")(pd.read_parquet(R.parent / 'data/features.parquet')),
     'subjPerFold': (lambda F: f"{F[F.split == 'train'].subj_id.nunique() / 5:,.0f}")(pd.read_parquet(R.parent / 'data/features.parquet')),
     **(lambda J2: {'foldGapPop': f"{J2['cv_fold_gaps']['gain_minus_pop']['mean']:.1f}", 'foldGapPopSd': f"{J2['cv_fold_gaps']['gain_minus_pop']['std']:.1f}",
        'foldGapNeed': f"{J2['cv_fold_gaps']['gain_minus_need']['mean']:.1f}", 'foldGapNeedSd': f"{J2['cv_fold_gaps']['gain_minus_need']['std']:.1f}",
        'foldPosPop': str(J2['cv_fold_gaps']['gain_minus_pop']['n_positive']), 'foldPosNeed': str(J2['cv_fold_gaps']['gain_minus_need']['n_positive']),
        'relN': str(J2['relation_slices']['n_relations']), 'relBest': str(J2['relation_slices']['gain_best_or_tied']),
        'relBeatAlways': str(J2['relation_slices']['gain_beats_always']),
        'hFourRho': f"{min(J2['h4_spearman_with_page_in_top3'].values()):.2f}",
        'promptWords': f"{J2['prompt_words_with_passages']['mean']:.0f}", 'promptWordsSd': f"{J2['prompt_words_with_passages']['std']:.0f}"})(json.loads((R / 'judge_checks2.json').read_text())),
     'impName': pct(imp['[group] subject name']['drop_acc_at_30']), 'impNameCI': pp(imp['[group] subject name']['ci95']),
     'tokCutPct': (lambda cc: f"{100 * 0.7 * cc['prompt_tokens_saved_per_skipped_question'] / cc['prompt_tokens_with_passages']:.0f}")(json.loads((R / 'extra.json').read_text())['cost'])}
with open(OUT / 'numbers.tex', 'a') as f:
    f.write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in J.items()))

# Table: feature importance (every feature of the final model)
names = {'s_pop_raw': 'subject page views', 'prop_code': 'relation type', 'q_len': 'question length', 'log_s_pop': 'log page views',
         'pop_rank_in_relation': 'popularity rank in relation', 'n_aliases': 'number of aliases', 'name_tokens': 'name length',
         'name_has_digit': 'name has a digit', 'name_has_paren': 'title has a qualifier', 'name_ambiguity': 'name shared by subjects',
         'title_differs_from_name': 'title differs from name', 'wh_code': 'question word', 'bm25_top1': 'top-1 BM25 score',
         'bm25_gap12': 'gap of top two scores', 'bm25_mean10': 'mean top-10 score', 'bm25_top1_minus_mean': 'top-1 minus mean',
         'bm25_entropy10': 'score entropy', 'subj_in_top3_titles': 'name in top-3 titles', 'wiki_title_in_top3': 'subject page in top 3',
         'subj_mentions_top3': 'name mentions in top 3'}
grp = {f: g for g, cols in {'raw': ['s_pop_raw', 'prop_code', 'q_len'], 'popularity': ['log_s_pop', 'pop_rank_in_relation'],
       'name': ['n_aliases', 'name_tokens', 'name_has_digit', 'name_has_paren', 'name_ambiguity', 'title_differs_from_name'],
       'question': ['wh_code'], 'retrieval': ['bm25_top1', 'bm25_gap12', 'bm25_mean10', 'bm25_top1_minus_mean', 'bm25_entropy10',
       'subj_in_top3_titles', 'wiki_title_in_top3', 'subj_mentions_top3']}.items() for f in cols}
feat = sorted([(k, v) for k, v in imp.items() if not k.startswith('[group]')], key=lambda kv: -kv[1]['drop_acc_at_30'])
def imp_row(k, v):
    d, lo, hi = 100 * v['drop_acc_at_30'], 100 * v['ci95'][0], 100 * v['ci95'][1]
    cells = [names[k], grp[k], f'${d:+.2f}$', f'[${lo:+.2f}$, ${hi:+.2f}$]']
    if round(lo, 2) > 0:   # the 95% interval excludes zero
        cells = [f'\\textbf{{{c}}}' if i < 2 else f'\\textbf{{\\boldmath{c}}}' for i, c in enumerate(cells)]
    return ' & '.join(cells) + ' \\\\'
lines = [imp_row(k, v) for k, v in feat]
(OUT / 'tab_importance.tex').write_text('\n'.join(lines) + '\n\\bottomrule\n')

# Table: error cases
cases = an['cases']
esc = lambda s: s.replace('&', '\\&').replace('_', '\\_').replace('%', '\\%')
lines = []
ok = lambda out, gold: any(g.lower() in out.lower() for g in gold)   # PopQA's rule, as in src/evaluate.py
mark = lambda out, gold: esc(out.strip()) + (' \\checkmark' if ok(out, gold) else ' $\\times$')
for c in cases[:2] + cases[3:5]:
    obs = int(ok(c['answer_with_bm25'], c['gold'])) - int(ok(c['answer_without'], c['gold']))
    lines.append(f"{esc(c['question'])} & {c['s_pop']:,} & {'yes' if c['wiki_title_in_top3'] else 'no'} & ${c['pred_gain']:+.2f}$ & ${obs:+d}$ & "
                 f"{mark(c['answer_without'], c['gold'])} & {mark(c['answer_with_bm25'], c['gold'])} & {esc(c['gold'][0])} \\\\")
(OUT / 'tab_cases.tex').write_text('\n'.join(lines[:2]) + '\n\\cmidrule(lr){1-8}\n' + '\n'.join(lines[2:]) + '\n\\bottomrule\n')

# Figure: accuracy against the retrieval budget on the test split
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'font.size': 8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6})
fig, ax = plt.subplots(figsize=(3.2, 2.0)); xb = np.arange(0, 101, 10)
for k, lab, col, ls in (('gain model, set C', 'gain model (ours)', '#1F7A72', '-'), ('gain model, set A', 'raw columns only', '#7FB8B1', '-'),
                        ('popularity threshold', 'popularity threshold', '#B85C12', '-'), ('P(wrong without retrieval), set C', 'need classifier', '#262A30', '--'),
                        ('random', 'random', '#9A9EA5', ':')):
    ax.plot(xb, 100 * np.array(T[k]['curve']), color=col, ls=ls, lw=1.2, label=lab, marker='o', ms=2)
ax.axhline(100 * T['always retrieve']['aubc'], color='#9A9EA5', lw=0.8, label='always retrieve')
ax.axvline(30, color='#9A9EA5', lw=0.6, ls=':'); ax.set_xlabel('share of questions retrieved (%)'); ax.set_ylabel('test accuracy (%)')
ax.legend(frameon=True, facecolor='white', edgecolor='none', framealpha=1, fontsize=6.6, loc='lower center', ncol=2, handlelength=1.6, columnspacing=0.8, borderpad=0.2)
ax.set_ylim(16, 40); fig.tight_layout(pad=0.3); fig.savefig(P / 'figures/budget.pdf')
import shutil; shutil.copy(P.parent / 'figures/eda_effects.pdf', P / 'figures/eda_effects.pdf')   # drawn by src/eda.py
print(len(M), 'macros')

# extra analyses (src/extra.py)
xa = json.loads((R / 'extra.json').read_text())
cp = xa['composition_at_30']
M2 = {'compGainHelps': pct(cp['gain model']['helps']), 'compGainHurts': pct(cp['gain model']['hurts']), 'compGainNeither': pct(cp['gain model']['neither']),
      'compNeedNeither': pct(cp['need classifier']['neither']), 'compNeedHelps': pct(cp['need classifier']['helps']),
      'compPopNeither': pct(cp['popularity threshold']['neither']), 'compPopHelps': pct(cp['popularity threshold']['helps']),
      'compAllHelps': pct(cp['all test questions']['helps'])}
lr = xa['learners']
for k, t in (('T-learner (two classifiers)', 'T'), ('three-class gain classifier', 'Three'), ('S-learner (one classifier, retrieve flag)', 'S')):
    M2[f'lrn{t}'] = pct(lr[k]['cv_acc30'][0]); M2[f'lrnsd{t}'] = pct(lr[k]['cv_acc30'][1]); M2[f'lrnTest{t}'] = pct(lr[k]['test_acc30'])
c = xa['cost']
M2['costBm'] = f"{c['bm25_top10_and_3_passages_ms_per_question']:.1f}"; M2['costGbm'] = f"{c['two_gbm_inference_us_per_question']:.1f}"
M2['tokWith'] = f"{c['prompt_tokens_with_passages']:.0f}"; M2['tokWithout'] = f"{c['prompt_tokens_without']:.0f}"; M2['tokSaved'] = f"{c['prompt_tokens_saved_per_skipped_question']:.0f}"
M2['tokSavedPolicy'] = f"{0.7 * c['prompt_tokens_saved_per_skipped_question']:.0f}"
rf = xa['refusal_fallback']
M2['refRate'] = pct(rf['refusal_rate_with_bm25_all']); M2['refHurt'] = pct(rf['refusals_among_hurt_all'])
M2['refAlwaysBefore'] = pct(rf['acc_bm25_all']); M2['refAlwaysAfter'] = pct(rf['acc_bm25_with_fallback_all'])
M2['refPolicyBefore'] = pct(rf['policy_test_acc30']); M2['refPolicyAfter'] = pct(rf['policy_test_acc30_with_fallback'])
M2['refAlwaysTestAfter'] = pct(rf['always_retrieve_test_with_fallback'])
with open(OUT / 'numbers.tex', 'a') as f:
    f.write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in M2.items()))

# Figure: composition of the selected questions at the 30% budget
fig, ax = plt.subplots(figsize=(3.77, 1.35))
cats = [('helps', '#1F7A72'), ('both correct', '#C9CCD1'), ('neither', '#8E939B'), ('hurts', '#B85C12')]
rowsf = [('gain model', 'gain model (ours)'), ('popularity threshold', 'popularity'), ('need classifier', 'need classifier'), ('all test questions', 'all questions')]
for yi, (k, lab) in enumerate(rowsf):
    left = 0
    for cname, col in cats:
        v = 100 * cp[k][cname]; ax.barh(yi, v, left=left, color=col, height=0.62, linewidth=0)
        if v >= 7:
            ax.text(left + v / 2, yi, f'{v:.0f}', ha='center', va='center', fontsize=6.6, color='white' if cname in ('helps', 'neither', 'hurts') else '#262A30')
        left += v
ax.set_yticks(range(len(rowsf)), [r[1] for r in rowsf]); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel('% of selected questions')
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=c, label=n) for n, c in cats], frameon=False, fontsize=6.6, ncol=4, loc='lower center', bbox_to_anchor=(0.45, 1.0), handlelength=0.9, columnspacing=0.8)
ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
fig.tight_layout(pad=0.3); fig.savefig(P / 'figures/composition.pdf')
print('extra macros', len(M2))

# Table: slices (src/slices.py)
sl = json.loads((R / 'slices.json').read_text())
cols = [('never', 'never'), ('always', 'always'), ('popularity threshold', 'popularity threshold'), ('gain model, set A', 'gain model, set A'), ('gain model, set C', 'gain model, set C')]
names_sl = {'popularity Q1': 'Popularity Q1 (lowest)', 'popularity Q2': 'Popularity Q2', 'popularity Q3': 'Popularity Q3', 'popularity Q4': 'Popularity Q4',
            'popularity Q5': 'Popularity Q5 (highest)', 'subject page in top 3': 'Subject page in top 3', 'subject page not in top 3': 'Subject page not in top 3'}
lines = []
for i, (k, v) in enumerate(sl.items()):
    best_v = max(v[c] for c, _ in cols)
    cells = [(f'\\textbf{{{pct(v[c])}}}' if abs(v[c] - best_v) < 1e-12 else pct(v[c])) for c, _ in cols]
    lines.append(f"{names_sl[k]} & {v['n']:,} & {' & '.join(cells)} & {pct(v['gain model, set C share retrieved'])} \\\\")
    if k == 'popularity Q5':
        lines.append('\\cmidrule(lr){1-8}')
(OUT / 'tab_slices.tex').write_text('\n'.join(lines) + '\n\\bottomrule\n')
with open(OUT / 'numbers.tex', 'a') as f:
    f.write(f"\\newcommand{{\\slQfiveRet}}{{{pct(sl['popularity Q5']['gain model, set C share retrieved'])}}}\n\\newcommand{{\\slQoneRet}}{{{pct(sl['popularity Q1']['gain model, set C share retrieved'])}}}\n"
            f"\\newcommand{{\\slQfiveAlways}}{{{pct(sl['popularity Q5']['always'])}}}\n\\newcommand{{\\slQfiveNever}}{{{pct(sl['popularity Q5']['never'])}}}\n\\newcommand{{\\slQfiveGain}}{{{pct(sl['popularity Q5']['gain model, set C'])}}}\n"
            f"\\newcommand{{\\slPageRet}}{{{pct(sl['subject page in top 3']['gain model, set C share retrieved'])}}}\n\\newcommand{{\\slNoPageRet}}{{{pct(sl['subject page not in top 3']['gain model, set C share retrieved'])}}}\n")

# transfer (src/transfer.py) and the feature-association table (src/eda.py)
tf = json.loads((R / 'transfer.json').read_text())['qwen_test_acc30']; tsp = json.loads((R / 'transfer.json').read_text())['spearman_of_scores']
fa = eda['feature_association']
top = sorted(fa.items(), key=lambda kv: -kv[1]['mi_helps'])[:8]
lines = [f"{names[k]} & {v['mi_helps']:.3f} & {v['spearman_helps']:+.2f} & {v['spearman_hurts']:+.2f} \\\\" for k, v in top]
(OUT / 'tab_assoc.tex').write_text('\n'.join(lines) + '\n\\bottomrule\n')
with open(OUT / 'numbers.tex', 'a') as f:
    f.write(f"\\newcommand{{\\trLlama}}{{{pct(tf['gain model trained on Llama labels'])}}}\n\\newcommand{{\\trQwen}}{{{pct(tf['gain model trained on Qwen labels'])}}}\n"
            f"\\newcommand{{\\trAlways}}{{{pct(tf['always retrieve (100%)'])}}}\n\\newcommand{{\\trPop}}{{{pct(tf['popularity threshold'])}}}\n\\newcommand{{\\trRho}}{{{tsp:.2f}}}\n")

# budget choice by CV (src/budget_cv.py)
bcv = json.loads((R / 'budget_cv.json').read_text())
with open(OUT / 'numbers.tex', 'a') as f:
    L, Q = bcv['llama'], bcv['qwen']
    f.write(f"\\newcommand{{\\bcvPeakB}}{{{int(round(100 * L['cv_peak_budget']))}}}\n\\newcommand{{\\bcvPeak}}{{{pct(L['cv_peak_acc'])}}}\n"
            f"\\newcommand{{\\bcvLo}}{{{int(round(100 * min(L['budgets_within_0.5pt_of_peak'])))}}}\n\\newcommand{{\\bcvHi}}{{{int(round(100 * max(L['budgets_within_0.5pt_of_peak'])))}}}\n"
            f"\\newcommand{{\\bcvThirty}}{{{pct(L['cv_curve_mean'][3])}}}\n\\newcommand{{\\bcvNinety}}{{{pct(L['cv_curve_mean'][9])}}}\n"
            f"\\newcommand{{\\bcvQLo}}{{{int(round(100 * min(Q['budgets_within_0.5pt_of_peak'])))}}}\n\\newcommand{{\\bcvQThirtyGap}}{{{100 * (Q['cv_peak_acc'] - Q['cv_curve_mean'][3]):.1f}}}\n")
