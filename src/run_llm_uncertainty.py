"""Closed-book greedy generation with token log-probabilities, for the uncertainty baseline of Moskvoretskii et al.
(2025): Mean Entropy and Max Entropy of the generated answer. Each token's entropy is computed over the top-20
log-probabilities that vLLM returns, renormalised. Same prompts, model and decoding as run_llm.py, so the answers
should match the earlier closed-book run.
Usage: run_llm_uncertainty.py --model PATH --inp FILE --out FILE --max_tokens N --topk K
Prints the resolved configuration first and a DONE marker last."""
import argparse, json, math, time

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True); ap.add_argument('--inp', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--max_tokens', type=int, required=True); ap.add_argument('--topk', type=int, required=True)
a = ap.parse_args()
from vllm import LLM, SamplingParams
import vllm, torch
rows = [json.loads(l) for l in open(a.inp)]
rows = [r for r in rows if r['setting'] == 'none']
print(json.dumps({'model': a.model, 'inp': a.inp, 'out': a.out, 'max_tokens': a.max_tokens, 'topk': a.topk, 'prompts': len(rows),
                  'vllm': vllm.__version__, 'torch': torch.__version__, 'gpus': torch.cuda.device_count(), 'decoding': 'greedy'}), flush=True)
llm = LLM(model=a.model, dtype='bfloat16', max_model_len=4096, seed=0)
sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens, logprobs=a.topk)
t0 = time.time()
msgs = [[{'role': 'system', 'content': r['system']}, {'role': 'user', 'content': r['user']}] for r in rows]


def entropies(lps):
    out = []
    for step in lps:
        p = [math.exp(v.logprob) for v in step.values()]
        z = sum(p)
        out.append(-sum((x / z) * math.log(x / z) for x in p if x > 0))
    return out


with open(a.out, 'w') as f:
    for i in range(0, len(rows), 2000):
        outs = llm.chat(msgs[i:i + 2000], sp, use_tqdm=False)
        for r, o in zip(rows[i:i + 2000], outs):
            e = entropies(o.outputs[0].logprobs or [])
            f.write(json.dumps({'id': r['id'], 'output': o.outputs[0].text, 'n_tokens': len(e),
                                'mean_entropy': sum(e) / len(e) if e else 0.0, 'max_entropy': max(e) if e else 0.0}) + '\n')
        f.flush(); print(f'{i + len(outs)}/{len(rows)} in {time.time() - t0:.0f}s', flush=True)
print(f'DONE {len(rows)} generations in {time.time() - t0:.0f}s', flush=True)
