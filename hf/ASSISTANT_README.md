---
language:
- enm
- en
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B
library_name: transformers
pipeline_tag: text-generation
tags:
- middle-english
- chaucer
- qlora
- continued-pretraining
- sft
- dpo
- gguf
- ollama
datasets:
- zwfiles/middle-english-qa-synthetic
---

# TinyChaucer Assistant 1.5B

A chat model that answers in late-14th-century Middle English prose, in the style of Chaucer's prose and *The Forme of
Cury*. Ask it in modern English or in Middle English and it answers like a clerk of about 1390.

It is a teaching model for the standard adaptation pipeline, run on one Google Colab L4 GPU in about 35 minutes:
**Qwen2.5-1.5B → continued pretraining → supervised fine-tuning → preference tuning (DPO) → merge → GGUF Q4_K_M.**
Its sibling, [zwfiles/tinychaucer-15m](https://huggingface.co/zwfiles/tinychaucer-15m), shows the other route:
pretraining a tiny model from scratch.

**New to LLMs?** The [beginner's tutorial](tutorial/README.md) walks through how this model was made (base models,
QLoRA, continued pretraining, SFT, DPO, the `<|im_end|>` bug) with figures measured on the real run, why each choice
was made, and whether the model can think (it can't; a side-by-side test with Qwen3-1.7B shows what thinking looks
like).

> **It makes things up.** The *style* is learned; the *facts* are not. Remedies, dates, saints' days and farming
> advice in its answers are usually invented, and its spelling is a plausible blend, not any one manuscript's. Read it
> as a period voice, not a source. Don't use its remedies.

```
Q: What is the best cure for a toothache?
A: Take the mylk of an hool boyst, and y-mylve it with a litel galle of clene water, and medle ther-to a smal
   quantitee of sauge-leves. Eek take the flessh of a grete bote of olympe, and caste it in to the mylk ...

Q: How shal a yong man chese a good wyf?
A: Chese nat the fayre, but the feithful and the hool, for swich as the brenneth of the tyme is softe to the eyen,
   but he that hath stantynge charitee and trewe wordes. Seke nat a wyf for thy lustes, but for the good of thy
   soule ...
```
(Q4_K_M in Ollama, greedy decoding.)

## Use it

**Ollama**

```bash
ollama run zwfiles/tinychaucer-assistant "How should I keep my horse healthy in winter?"
```

**llama.cpp**: `tinychaucer-assistant-1.5b-Q4_K_M.gguf` (986 MB), ChatML template built in.

**transformers** (4.57 or 5.x)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
repo = "zwfiles/tinychaucer-assistant-1.5b"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype="auto")
msgs = [{"role": "user", "content": "Tell me how to bake bread."}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
out = model.generate(**ids, max_new_tokens=200, repetition_penalty=1.1)
print(tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True))
```

The default system prompt (used when you give none) is the one it was trained with:
*"Thou art a wise clerk of fourteenth-century Engelond. Answere alle questiouns in trewe Middel Englissh prose."*
Generation stops at `<|im_end|>` or `<|endoftext|>`.

## How it was made

All three stages are QLoRA (4-bit NF4 base, LoRA r=16, alpha=32, dropout 0.05, on every attention and MLP
projection: 18.5M trainable parameters, 1.2%). The notebook is `notebook/tinychaucer_assistant.ipynb`; the run that
produced this model is `notebook/tinychaucer_assistant_executed.ipynb`.

| stage | data | settings | L4 time |
|---|---|---|---|
| continued pretraining | 5,394 passages of about 1,500 characters from 11 Project Gutenberg volumes of Middle English (Chaucer, Gower, Langland, *Sir Gawain*, Malory, *The Forme of Cury*; the corpus of tinychaucer-15m) | packed 512-token sequences, lr 1e-4 cosine, batch 16, 1 epoch | 25 min |
| SFT | 945 synthetic Q&A pairs ([dataset](https://huggingface.co/datasets/zwfiles/middle-english-qa-synthetic)), half asked in modern English | Qwen ChatML template, loss on the answer only, lr 2e-4, 2 epochs | 4 min |
| DPO | 337 pairs: the Middle English answer against a modern-English or mock-archaic one | beta 0.1, lr 2e-5, sigmoid loss + an equal-weight SFT loss on the chosen answer (RPO), 1 epoch, reference = the SFT model | 2 min |

Then the DPO adapter was merged into the 16-bit base on a CPU and converted with llama.cpp
(`convert_hf_to_gguf.py`, then `llama-quantize ... Q4_K_M`).

### Results on held-out data

67 held-out questions (never trained on) and 166 held-out Middle English passages.

![stage metrics](results/stages.png)

| | base | + CPT | + SFT | + DPO |
|---|---|---|---|---|
| perplexity on held-out ME passages | 43.1 | **25.3** | 52.1 | 59.0 |
| share of answer words that are ME markers | 0.09 | 0.14 | 0.36 | **0.42** |
| answers containing a modern word | 15% | 1.5% | 0% | 0% |
| answers that end on their own (≤160 tokens) | 27% | 34% | 100% | 97% |
| prefers the ME answer over the modern one (log-prob) | 4% | 27% | 100% | 100% |
| prefers the ME answer over the mock-archaic one | 58% | 90% | 100% | 100% |

*ME markers* are words of the real Middle English corpus that never occur in the modern-English answers (*whan,
nat, swich, eek, thou, y-cleped ...*). The reference answers in the dataset score 0.40, so the final model is at the
level of its training data. Held-out DPO reward accuracy was 100% (margin 5.9).

Perplexity on plain passages rises after SFT because the model now expects a chat turn, not running text; it is
reported to show the trade-off, not as a defect. The base model, given a Middle English question without chat
training, typically drifts into modern English or Chinese and doesn't stop.

### Two things that went wrong first

1. **It never stopped talking.** Qwen2.5-1.5B *base* has an untrained `<|im_end|>` embedding (norm 0.41 against a
   mean of 1.02), and the embeddings are tied, so the model gave `<|im_end|>` a probability of about 0.0003 after a
   finished answer, even after SFT. Copying the `<|endoftext|>` row into the `<|im_end|>` row before training (and
   again before merging) fixed it: 0% → 100% of answers ending on their own. PEFT's `trainable_token_indices`
   would be the cleaner fix, but it breaks TRL's DPO trainer, which reads the LM head directly.
2. **DPO at lr 5e-5 over-optimised.** Reward margins reached 14.8 while held-out perplexity doubled (48 → 114) and
   answers degraded. lr 2e-5 with the added SFT loss reached the reference answers' marker share at a small
   perplexity cost (`results/run1_eval.json` has the first run).

## Files

| file | what |
|---|---|
| `model.safetensors`, `config.json`, `tokenizer*`, `chat_template.jinja` | merged bf16 model (transformers) |
| `tinychaucer-assistant-1.5b-Q4_K_M.gguf` | llama.cpp / Ollama |
| `lora_adapter/` | the DPO LoRA adapter, to apply to Qwen/Qwen2.5-1.5B (copy the `<|endoftext|>` embedding into `<|im_end|>` first, as `scripts/merge_export.py` does) |
| `notebook/` | Colab notebook and the executed run |
| `scripts/` | merge + export, Ollama Modelfile, Colab CLI runner |
| `results/` | metrics and all 67 held-out answers of every stage (`eval.json`), chart |

## Limitations

- Invents facts, as above; 1.5B parameters and 945 examples teach a register, not knowledge.
- Its Middle English is a mix of dialects and spellings, and of its synthetic training data's habits (made by
  Gemini, checked only against a word list).
- Answers modern topics in period voice too, with confident nonsense (a smartphone is "the fader of al the newe
  taryt that men han y-schryven").
- No thinking (reasoning) mode: Qwen2.5 has no `<think>` tokens, the training data has no worked steps, and Ollama
  rejects `think: true`. It answers arithmetic and calendar questions in period prose without a number
  ([tutorial, section 9](tutorial/README.md#9-does-tinychaucer-assistant-think)).
- English only; the base model's other languages were not tested after tuning.

License: Apache-2.0, as Qwen2.5-1.5B. The training texts are public domain.
