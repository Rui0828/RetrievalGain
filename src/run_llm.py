"""Greedy short-answer generation with vLLM for the prompts written by make_inputs.py.
Usage: run_llm.py --model PATH --inp FILE --out FILE --max_tokens N
Prints the resolved configuration first and a DONE marker last. Skips ids already present in --out (resume)."""
import argparse, json, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True); ap.add_argument('--inp', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--max_tokens', type=int, required=True)
a = ap.parse_args()
from vllm import LLM, SamplingParams
import vllm, torch
rows = [json.loads(l) for l in open(a.inp)]
done = set()
if Path(a.out).exists():
    done = {(r['id'], r['setting']) for r in map(json.loads, open(a.out))}
todo = [r for r in rows if (r['id'], r['setting']) not in done]
print(json.dumps({'model': a.model, 'inp': a.inp, 'out': a.out, 'max_tokens': a.max_tokens, 'prompts': len(rows), 'todo': len(todo),
                  'vllm': vllm.__version__, 'torch': torch.__version__, 'gpus': torch.cuda.device_count(), 'decoding': 'greedy'}), flush=True)
llm = LLM(model=a.model, dtype='bfloat16', max_model_len=4096, seed=0)
sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens)
t0 = time.time()
msgs = [[{'role': 'system', 'content': r['system']}, {'role': 'user', 'content': r['user']}] for r in todo]
with open(a.out, 'a') as f:
    for i in range(0, len(todo), 2000):
        outs = llm.chat(msgs[i:i + 2000], sp, use_tqdm=False)
        for r, o in zip(todo[i:i + 2000], outs):
            f.write(json.dumps({'id': r['id'], 'setting': r['setting'], 'output': o.outputs[0].text}) + '\n')
        f.flush(); print(f'{i + len(outs[:2000])}/{len(todo)} in {time.time() - t0:.0f}s', flush=True)
print(f'DONE {len(todo)} generations in {time.time() - t0:.0f}s', flush=True)
