# Path B: TinyChaucer Assistant (CPT → SFT → DPO → GGUF)

Implements [`docs/guide_path_b.md`](../docs/guide_path_b.md): Qwen2.5-1.5B adapted into a chat model that answers in
14th-century Middle English, with QLoRA on one Colab L4 in about 35 minutes.

- **Model:** [zwfiles/tinychaucer-assistant-1.5b](https://huggingface.co/zwfiles/tinychaucer-assistant-1.5b) (merged
  weights, GGUF Q4_K_M, LoRA adapter, card with every number)
- **Ollama:** `ollama run zwfiles/tinychaucer-assistant "What is the best cure for a toothache?"`
- **Data:** [zwfiles/middle-english-qa-synthetic](https://huggingface.co/datasets/zwfiles/middle-english-qa-synthetic)

| | base | + CPT | + SFT | + DPO |
|---|---|---|---|---|
| perplexity on held-out ME passages | 43.1 | **25.3** | 52.1 | 59.0 |
| ME marker-word share of answers (reference answers: 0.40) | 0.09 | 0.14 | 0.36 | **0.42** |
| answers containing a modern word | 15% | 1.5% | 0% | 0% |
| answers that end on their own | 27% | 34% | 100% | 97% |
| prefers the ME answer over the modern one | 4% | 27% | 100% | 100% |

![stage metrics](results/run2/stages.png)

## Files

| path | what |
|---|---|
| `gen_data.py` | Gemini writes 10 Q&A items per call through Colab's `google.colab.ai` (runs only in a browser-opened Colab notebook) |
| `me_corpus.py` | the Path A Gutenberg corpus (download + cleaning), used for CPT and for the vocabulary filter |
| `filter_data.py` | keeps items whose Middle English is in the corpus vocabulary, drops modern words, splits SFT/DPO/eval by question |
| `notebook_src.py` | the notebook's source (percent format); `python build_notebook.py --src path_b/notebook_src.py --out path_b/tinychaucer_assistant.ipynb` |
| `tinychaucer_assistant.ipynb` | the notebook: CPT, SFT, DPO, an evaluation after every stage, chart, zip of the adapter |
| `tinychaucer_assistant_executed.ipynb` | the published run (run 2) with outputs |
| `colab_run.sh` | runs the notebook on a Colab GPU with the Colab CLI (`GPU=L4 KEEP=1 MERGE=0 ./path_b/colab_run.sh`) |
| `merge_export.py` | merges the DPO adapter into the 16-bit base on a CPU (then llama.cpp: `convert_hf_to_gguf.py --outtype f16`, `llama-quantize ... Q4_K_M`) |
| `Modelfile` | the Ollama model: ChatML, the clerk system prompt, stops at `<|im_end|>` / `<|endoftext|>` |
| `dpo_sweep.py` | run 1's DPO retries (lr 5e-6; lr 2e-5 + SFT loss), run in the notebook's kernel |
| `results/run1`, `results/run2` | `eval.json` (metrics and all 67 held-out answers per stage), chart, run 1's notebook |

The data is not in git; put the dataset's `sft_train.jsonl`, `dpo_train.jsonl`, `eval.jsonl` and `vocab.json` in
`path_b/data/qa/` (the notebook also downloads them from the Hub when they are missing).

## Changes from the guide, and why

- **Synthetic data, filtered against real Middle English.** The guide's "MultiSynt-style" step became 1,410 items
  from Gemini (Colab's built-in AI, stopped at its quota after 141 of 220 calls), each with a Middle English answer
  and two to reject: modern English and mock-archaic English with anachronisms. 1,349 passed `filter_data.py`.
- **Evaluation after every stage** on 67 held-out questions and 166 held-out passages: perplexity, Middle English
  marker words (corpus words the modern answers never use), modern words, whether answers end, and log-prob
  preference for the Middle English answer.
- **`<|im_end|>` fix.** Qwen2.5-1.5B *base* never trained `<|im_end|>` (embedding norm 0.41 against a mean of 1.02;
  tied embeddings), so in run 1 no answer ever ended. The notebook copies the `<|endoftext|>` embedding into
  `<|im_end|>` before training, and `merge_export.py` does the same before merging. PEFT's
  `trainable_token_indices` also fixes it, but TRL's DPO trainer reads the LM head directly and crashes on it.
- **Gentler DPO.** The guide's lr 5e-5 drove reward margins to 14.8 while held-out perplexity went from 48 to 114.
  The notebook uses lr 2e-5 with an equal-weight SFT term on the chosen answer (`loss_type=["sigmoid", "sft"]`, RPO).
- **Merge and GGUF on a CPU**, not in Colab: the merge takes 12 s, conversion and Q4_K_M quantisation about a minute.
- Library updates: TRL 1.x has no `warmup_ratio` (fractional `warmup_steps`), `dtype` instead of `torch_dtype`,
  prompt-completion datasets for completion-only loss, bf16 only on compute capability 8.0+ (a T4 emulates it).

The model's Middle English *style* is convincing; its facts are not. See the model card's limitations.
