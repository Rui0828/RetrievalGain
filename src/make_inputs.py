"""Build the LLM inputs for PopQA: one prompt without retrieval and one with the top-k BM25 passages from the
Wikipedia DPR 100-word passages (Pyserini prebuilt index, the corpus PopQA's authors used for BM25).
Usage: make_inputs.py --n N --seed S --k K --out FILE   (N = 0 means all questions; K = 0 writes only the no-retrieval prompts)
Each output line: {id, setting, system, user, possible_answers, and with K > 0 bm25 (scores and passage ids of the top 10)}"""
import argparse, json, os
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, required=True); ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--k', type=int, required=True); ap.add_argument('--out', required=True)
a = ap.parse_args()
os.environ.setdefault('OPENAI_API_KEY', 'unused')   # pyserini imports an OpenAI client at import time
if a.k:
    from pyserini.search.lucene import LuceneSearcher

df = pd.read_csv(Path(__file__).resolve().parents[1] / 'data/popqa/popQA.tsv', sep='\t')
if a.n:
    df = df.sample(n=a.n, random_state=a.seed)
searcher = LuceneSearcher.from_prebuilt_index('wikipedia-dpr-100w') if a.k else None
SYS = 'Answer the question with a short phrase. Do not explain.'
with open(a.out, 'w') as f:
    for r in df.itertuples():
        meta = {'id': int(r.id), 'possible_answers': json.loads(r.possible_answers)}
        if not a.k:
            f.write(json.dumps({**meta, 'setting': 'none', 'system': SYS, 'user': f'Question: {r.question}\nAnswer:'}) + '\n'); continue
        hits = searcher.search(r.question, k=10)
        top = [json.loads(searcher.doc(h.docid).raw()) for h in hits[:a.k]]
        ctx = '\n\n'.join(t['contents'] for t in top)
        meta['bm25'] = {'docids': [h.docid for h in hits], 'scores': [float(h.score) for h in hits]}
        f.write(json.dumps({**meta, 'setting': f'bm25_top{a.k}', 'system': SYS,
                            'user': f'Passages:\n{ctx}\n\nQuestion: {r.question}\nAnswer:'}) + '\n')
print('wrote', a.out, len(df), 'prompts')
