# RetrievalGain


Code and data for the NYCU Data Mining final project (Group 12), *Gain-Aware Adaptive Retrieval for Budget-Constrained Question Answering*.

A question-answering system that adds retrieved passages to every prompt pays for a much longer prompt on every question, and the passages also mislead the LLM on some questions it could answer alone. We decide per question whether to give the LLM its BM25 passages. Each PopQA question is answered twice, closed-book and with the BM25 top three passages. Two gradient-boosting classifiers learn the probability of a correct answer in each setting, and their difference is the predicted gain of retrieval. Under a budget, the policy retrieves for the questions with the highest predicted gain.

## Layout

```
data/popqa/popQA.tsv          PopQA (Mallen et al., 2023), 14,267 questions
data/features.parquet         features, labels and the subject-grouped train/test split (built by src/build_features.py)
runs/                         LLM inputs (popqa_none.jsonl, popqa_bm25top3.jsonl) and outputs (*.out.jsonl) for
                              Llama-3.1-8B-Instruct (popqa_*) and Qwen2.5-7B-Instruct (qwen_*)
src/                          all scripts, listed below in run order
results/                      every number in the report (JSON) and the logs of the final runs
paper/make_numbers.py         writes the report's tables (paper/generated/) and Figures 4-5 (paper/figures/)
```

## Environments

Two environments, both managed with [uv](https://docs.astral.sh/uv/).

* **LLM generation** (GPU, CUDA 12.4 driver): `requirements-llm.txt` (vLLM 0.9.2, torch 2.7.0+cu126, transformers 4.53.2).
* **Retrieval and analysis** (CPU): `requirements.txt`. Pyserini needs Java 21 (`JAVA_HOME`). The BM25 index is Pyserini's prebuilt `wikipedia-dpr-100w` (about 21M passages), downloaded on first use.

```bash
uv venv .venv && uv pip install -r requirements.txt
```

## Reproduce

The LLM outputs are included, so steps 1-2 can be skipped.

```bash
# 1. prompts: closed-book (K=0) and with the BM25 top 3 passages (K=3), all questions
uv run python src/make_inputs.py --n 0 --seed 0 --k 0 --out runs/popqa_none.jsonl
uv run python src/make_inputs.py --n 0 --seed 0 --k 3 --out runs/popqa_bm25top3.jsonl

# 2. greedy answers (GPU env); repeat with Qwen2.5-7B-Instruct and output names qwen_*.out.jsonl
python src/run_llm.py --model meta-llama/Llama-3.1-8B-Instruct --inp runs/popqa_none.jsonl --out runs/popqa_none.out.jsonl --max_tokens 32
python src/run_llm.py --model meta-llama/Llama-3.1-8B-Instruct --inp runs/popqa_bm25top3.jsonl --out runs/popqa_bm25top3.out.jsonl --max_tokens 32

# 3. features, labels and split; exploratory analysis on the training split
uv run python src/build_features.py
uv run python src/eda.py

# 4. main experiment: policies compared by subject-grouped 5-fold CV, test split scored once (final design)
OMP_NUM_THREADS=4 uv run python src/experiment.py --without-match
OMP_NUM_THREADS=4 uv run python src/experiment.py --without-match --qwen
uv run python src/budget_cv.py

# 5. analyses reported in the paper
uv run python src/analysis.py     # permutation importance, error cases
uv run python src/extra.py        # composition of selected questions, learner choice, cost, refusal fallback
uv run python src/slices.py       # accuracy by popularity and retrieval slices
uv run python src/transfer.py     # Llama-trained gain model deciding for Qwen
uv run python src/need_tuning.py  # need classifier tuned on its own (same grid, CV on training split only)
uv run python src/resplit.py      # whole protocol repeated on 10 fresh subject-grouped splits (training variance)
uv run python src/leave_relation_out.py  # each relation decided by models trained on the other 15 relations

# 6. tables and figures of the report
cd paper && uv run python make_numbers.py
```

`src/evaluate.py` scores a run on its own (PopQA's rule: correct when any accepted answer appears in the output). `src/probe_decision.py` is the first feasibility probe of the decision task. Set `OMP_NUM_THREADS` on a shared machine. Without it, one run of ours stalled for 44 minutes on thread oversubscription and finished in 4 seconds with `OMP_NUM_THREADS=4`.

## Data

PopQA is from Mallen et al. (2023), *When Not to Trust Language Models: Investigating Effectiveness of Parametric and Non-Parametric Memories*.
