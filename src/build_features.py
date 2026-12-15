"""Build the question table: labels from the two runs, prediction-time features, and the subject-grouped split.
Features use only what is known before the LLM is called: the question, the subject entity's metadata (popularity,
aliases, Wikipedia title), the relation type, and the BM25 results. Nothing about the answer object is used.
Output: data/features.parquet"""
import json, os, re
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import GroupShuffleSplit

R = Path(__file__).resolve().parents[1]
os.environ.setdefault('OPENAI_API_KEY', 'unused')   # pyserini imports an OpenAI client at import time
from pyserini.search.lucene import LuceneSearcher

pq = pd.read_csv(R / 'data/popqa/popQA.tsv', sep='\t', keep_default_na=False)   # subjects such as "None" are names, not missing
inp = {r['id']: r for r in map(json.loads, open(R / 'runs/popqa_bm25top3.jsonl'))}
judge = lambda o, ans: int(any(x.lower() in o.lower() for x in ans))
c_none = {r['id']: judge(r['output'], inp[r['id']]['possible_answers']) for r in map(json.loads, open(R / 'runs/popqa_none.out.jsonl'))}
c_bm25 = {r['id']: judge(r['output'], inp[r['id']]['possible_answers']) for r in map(json.loads, open(R / 'runs/popqa_bm25top3.out.jsonl'))}
d = pq[['id', 'subj', 'subj_id', 'prop', 's_pop', 's_aliases', 's_wiki_title', 'question']].copy()
d['c_none'] = d.id.map(c_none); d['c_bm25'] = d.id.map(c_bm25); d['gain'] = d.c_bm25 - d.c_none

# raw columns (Set A)
d['s_pop_raw'] = d.s_pop; d['q_len'] = d.question.str.split().str.len()
# popularity group
d['log_s_pop'] = np.log10(d.s_pop.clip(lower=0) + 1)
d['pop_rank_in_relation'] = d.groupby('prop').s_pop.rank(pct=True)
# subject name and ambiguity group (computed over all question texts, no labels involved)
aliases = d.s_aliases.map(json.loads)
d['n_aliases'] = aliases.str.len()
d['name_tokens'] = d.subj.str.split().str.len()
d['name_has_digit'] = d.subj.str.contains(r'\d').astype(int)
d['name_has_paren'] = d.s_wiki_title.astype(str).str.contains(r'\(').astype(int)
d['name_ambiguity'] = d.groupby('subj').subj_id.transform('nunique')
d['title_differs_from_name'] = (d.s_wiki_title.astype(str).str.lower() != d.subj.str.lower()).astype(int)
# question form group
d['wh_word'] = d.question.str.extract(r'^(\w+)', expand=False).str.lower()
# retrieval evidence group
searcher = LuceneSearcher.from_prebuilt_index('wikipedia-dpr-100w')
feats = []
STOP = {'what', 'who', 'is', 'the', 'of', 'was', 'in', 'which', 'for', 'a', 'an', 'did', 'does', 'by', 'to', 'where', 'whom'}
# words that a passage stating the relation would usually contain (my list, one per relation, written before modelling)
REL = {'occupation': ['occupation', 'profession', 'worked as', 'is a', 'was a'], 'place of birth': ['born'], 'genre': ['genre'],
       'father': ['father', 'son of', 'daughter of'], 'mother': ['mother', 'son of', 'daughter of'], 'country': ['country'],
       'producer': ['produced', 'producer'], 'director': ['directed', 'director'], 'capital of': ['capital'], 'capital': ['capital'],
       'screenwriter': ['written', 'screenplay', 'screenwriter'], 'composer': ['composed', 'composer', 'music'], 'color': ['color', 'colour'],
       'religion': ['religion', 'religious'], 'sport': ['sport', 'played', 'player'], 'author': ['written', 'author', 'novel', 'book']}
for i, subj, title, q, prop in zip(d.id, d.subj, d.s_wiki_title.astype(str), d.question, d.prop):
    b = inp[i]['bm25']; sc = np.array(b['scores']); top = [json.loads(searcher.doc(x).raw())['contents'] for x in b['docids'][:3]]
    titles = [t.split('\n', 1)[0].strip('"').lower() for t in top]
    p = np.exp(sc - sc.max()); p /= p.sum()
    titles10 = [json.loads(searcher.doc(x).raw())['contents'].split('\n', 1)[0].strip('"').lower() for x in b['docids']]
    match = [int(subj.lower() == t or title.lower() == t) for t in titles10]
    q_terms = set(re.findall(r'\w+', q.lower())) - set(re.findall(r'\w+', subj.lower())) - STOP
    top1_terms = set(re.findall(r'\w+', top[0].lower()))
    rel_words = REL.get(prop, [])
    extra = {'first_title_match_rank': (match.index(1) + 1) if 1 in match else 11, 'n_title_match_top10': sum(match),
             'relation_word_in_top3': int(any(w in t.lower() for w in rel_words for t in top)),
             'question_overlap_top1': len(q_terms & top1_terms) / max(len(q_terms), 1), 'distinct_titles_top10': len(set(titles10))}
    feats.append({**extra, 'bm25_top1': sc[0], 'bm25_gap12': sc[0] - sc[1], 'bm25_mean10': sc.mean(), 'bm25_top1_minus_mean': sc[0] - sc.mean(),
                  'bm25_entropy10': float(-(p * np.log(p)).sum()),
                  'subj_in_top3_titles': sum(subj.lower() in t for t in titles), 'wiki_title_in_top3': int(title.lower() in titles),
                  'subj_mentions_top3': sum(t.lower().count(subj.lower()) for t in top)})
d = pd.concat([d.reset_index(drop=True), pd.DataFrame(feats)], axis=1)
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=20261214).split(d, groups=d.subj_id))
d['split'] = 'train'; d.loc[te, 'split'] = 'test'
d.to_parquet(R / 'data/features.parquet', index=False)
print(len(d), d.split.value_counts().to_dict(), 'subjects train/test', d[d.split == 'train'].subj_id.nunique(), d[d.split == 'test'].subj_id.nunique())
print('overlap subjects', len(set(d[d.split == 'train'].subj_id) & set(d[d.split == 'test'].subj_id)))
print(d[['c_none', 'c_bm25']].mean().round(4).to_dict(), d.gain.value_counts(normalize=True).round(4).to_dict())
