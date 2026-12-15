"""Exploratory analysis on the training split only (Llama-3.1-8B-Instruct labels): how the effect of retrieval
(helps / hurts / no change) varies with subject popularity, relation type and retrieval evidence; association of every
candidate feature with "retrieval helps" (Spearman, mutual information); redundancy among features.
Outputs: results/eda.json and figures/eda_*.pdf"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_classif

R = Path(__file__).resolve().parents[1]; (R / 'figures').mkdir(exist_ok=True)
d = pd.read_parquet(R / 'data/features.parquet'); d = d[d.split == 'train'].copy()
d['helps'] = (d.gain == 1).astype(int); d['hurts'] = (d.gain == -1).astype(int)
out = {'n_train': len(d), 'helps': float(d.helps.mean()), 'hurts': float(d.hurts.mean())}

# popularity quintiles
d['pop_q'] = pd.qcut(d.log_s_pop, 5, labels=False)
g = d.groupby('pop_q').agg(helps=('helps', 'mean'), hurts=('hurts', 'mean'), acc_none=('c_none', 'mean'), acc_bm25=('c_bm25', 'mean'),
                           lo=('s_pop', 'min'), hi=('s_pop', 'max'), n=('id', 'size'))
out['by_popularity_quintile'] = g.round(4).to_dict(orient='index')
# relations
r = d.groupby('prop').agg(helps=('helps', 'mean'), hurts=('hurts', 'mean'), acc_none=('c_none', 'mean'), n=('id', 'size')).sort_values('helps')
out['by_relation'] = r.round(4).to_dict(orient='index')
# retrieval evidence
d['title_match'] = d.wiki_title_in_top3.map({0: 'no', 1: 'yes'})
t = d.groupby('title_match').agg(helps=('helps', 'mean'), hurts=('hurts', 'mean'), n=('id', 'size'))
out['by_wiki_title_in_top3'] = t.round(4).to_dict(orient='index')
d['margin_q'] = pd.qcut(d.bm25_top1_minus_mean, 5, labels=False)
out['by_bm25_margin_quintile'] = d.groupby('margin_q').agg(helps=('helps', 'mean'), hurts=('hurts', 'mean')).round(4).to_dict(orient='index')

# association of each candidate feature with "helps"
F = ['s_pop_raw', 'q_len', 'log_s_pop', 'pop_rank_in_relation', 'n_aliases', 'name_tokens', 'name_has_digit', 'name_has_paren',
     'name_ambiguity', 'title_differs_from_name', 'bm25_top1', 'bm25_gap12', 'bm25_mean10', 'bm25_top1_minus_mean', 'bm25_entropy10',
     'subj_in_top3_titles', 'wiki_title_in_top3', 'subj_mentions_top3']
mi = mutual_info_classif(d[F], d.helps, random_state=20261214)
out['feature_association'] = {f: {'spearman_helps': round(float(spearmanr(d[f], d.helps)[0]), 4), 'spearman_hurts': round(float(spearmanr(d[f], d.hurts)[0]), 4),
                                  'mi_helps': round(float(m), 5)} for f, m in zip(F, mi)}
corr = d[F].corr(method='spearman')
out['redundant_pairs_abs_rho_ge_0.8'] = [[a, b, round(float(corr.loc[a, b]), 3)] for i, a in enumerate(F) for b in F[i + 1:] if abs(corr.loc[a, b]) >= 0.8]
(R / 'results/eda.json').write_text(json.dumps(out, indent=1))

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'font.size': 8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6})
HELP, HURT = '#1F7A72', '#B85C12'
fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.35), gridspec_kw={'width_ratios': [1, 1.6, 0.8]})
x = np.arange(5)
ax[0].bar(x - .18, 100 * g.helps, .36, color=HELP, label='helps'); ax[0].bar(x + .18, 100 * g.hurts, .36, color=HURT, label='hurts')
ax[0].set_xticks(x, [f'Q{i + 1}' for i in x]); ax[0].set_xlabel('subject popularity quintile'); ax[0].set_ylabel('% of questions')
ax[0].set_ylim(0, 29); ax[0].legend(frameon=False, fontsize=6.5, loc='upper center', ncol=2, handlelength=1.0, columnspacing=0.8, borderaxespad=0.0); ax[0].set_title('(a) popularity', loc='left', fontsize=8)
rr = r[r.n >= 50]; y = np.arange(len(rr))
ax[1].barh(y, 100 * rr.helps, color=HELP); ax[1].barh(y, -100 * rr.hurts, color=HURT)
ax[1].set_yticks(y, rr.index, fontsize=6.5); ax[1].axvline(0, color='#262A30', lw=.6); ax[1].set_xlabel('% hurts (left) and helps (right)')
ax[1].set_title('(b) relation', loc='left', fontsize=8)
ax[2].bar([0, 1], 100 * t.helps.values, .36, color=HELP); ax[2].bar([.36, 1.36], 100 * t.hurts.values, .36, color=HURT)
ax[2].set_xticks([.18, 1.18], ['no', 'yes']); ax[2].set_xlabel('subject page\nin top 3'); ax[2].set_ylabel('% of questions'); ax[2].set_title('(c) retrieval', loc='left', fontsize=8)
fig.tight_layout(pad=.3, w_pad=.6); fig.savefig(R / 'figures/eda_effects.pdf')
print(json.dumps({k: out[k] for k in ('helps', 'hurts', 'by_popularity_quintile', 'by_wiki_title_in_top3', 'redundant_pairs_abs_rho_ge_0.8')}, indent=1))
top = sorted(out['feature_association'].items(), key=lambda kv: -kv[1]['mi_helps'])[:8]
for f, v in top: print(f, v)
