---
language:
- enm
license: apache-2.0
library_name: transformers
pipeline_tag: text-generation
tags:
- llama
- middle-english
- chaucer
- pretraining
- from-scratch
- wsd-schedule
- gguf
- ollama
datasets:
- project-gutenberg
---

# TinyChaucer-15M

A tiny Middle English language model, **pretrained from scratch** in 87 seconds on one Google Colab L4 GPU.
It is a teaching model: it shows the whole pretraining lifecycle (corpus cleaning, a custom BPE tokenizer, sequence
packing, a Llama-style architecture, a Warmup-Stable-Decay schedule) at a scale anyone can rerun in a few minutes.

- **12.6M parameters**: Llama architecture (RoPE, RMSNorm, SwiGLU, grouped-query attention with 6 query
  and 2 key/value heads), 6 layers, hidden size 384, context 512, tied input/output embeddings. ("15M" is the guide's
  name; the model is 12.6M.)
- **8,192-token byte-level BPE** trained on the corpus itself, so `þ` and spellings such as *knyght* and *thurgh*
  get their own tokens (the rarer `ȝ` is stored as its two UTF-8 bytes).
- **2.35M tokens** from 11 public-domain Project Gutenberg volumes, about 7.9M characters after cleaning.
- **Validation loss 3.839 (perplexity 46.5)** on a held-out 5% of blocks. The final 15% of steps (LR
  decay) alone took the validation loss from 4.04 to 3.84.

**New to LLMs?** The [beginner's tutorial](tutorial/README.md) walks through how this model was trained, from the
tokenizer to backpropagation, with figures and animations measured on this checkpoint, and explains why each choice
was made over the alternatives.

It is a **base model**, not a chat model. Give it the start of a line, a speech or a recipe and it continues in
Middle English. It knows no facts and can't follow instructions.

## Use it

**Ollama**

```bash
ollama run zwfiles/tinychaucer "Whan that Aprille with his shoures soote"
```

`zwfiles/tinychaucer` (f16, 25 MB) and `zwfiles/tinychaucer:q8_0` (14 MB). The Modelfile sends the prompt raw and stops
at `<|endoftext|>`, with temperature 0.8, top-p 0.92 and repeat penalty 1.15. The GGUF files are also in this repo, so
`ollama run hf.co/zwfiles/tinychaucer-15m:F16` works too.

**Transformers**

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained("zwfiles/tinychaucer-15m")
model = AutoModelForCausalLM.from_pretrained("zwfiles/tinychaucer-15m")
ids = tok("And whan the knyght cam unto the castel,", return_tensors="pt")
out = model.generate(**ids, max_new_tokens=120, do_sample=True, temperature=0.8, top_p=0.92, repetition_penalty=1.15)
print(tok.decode(out[0], skip_special_tokens=True))
```

## Samples

Sampled with top-p 0.92 and repetition penalty 1.15. More are in `samples.json`, from the same run.

> And whan the knyght cam unto the castel,
> I sette a litel while,
> Sette hym on a day,
> Al this place for evere.
> 
> "My wif and my fader," quod I tho,
> "And heve I go noght;
> Nake ye noght what me liketh,
> As I shal telle yow somme."
> 
> Thanne was Mostenses of Conscience,
> And seide to hem bothe:
> "I have no lif
> To kepe as I myghte."
> 
> "Gooth," quod Clergie,
> "That the Sauter hath?"
> 
> "Ye, sir,' quod

*(prompt "And whan the knyght cam unto the castel,", temperature 0.8)*

> Take pork and seeþ it wel, and drawe it in a litel
> 
> folde it. drawe a prikke a quantite fortour of an aneys of brede on the
> sernde, bake hemselve yfilled, medlede and frowes  of wyne, wherein may
> þerto the zolkes y-safyne & seeþ it wel. cast þerinne an hewe
> of vynegur & messe it forth. Vyntes in dynger. Imustes in
> labbesse.
> 
> BORYNDES OF SYRUTE DISE. XXIII. III

*(prompt "Take pork and seeþ it wel, and", temperature 1.1; it has learned the shape of* The Forme of Cury*'s recipes)*

## Training data

The six texts of the original guide, plus five more volumes of real Middle English, since the guide's Malory is a
modern-spelling edition and the six alone are only about 1M tokens:

| text | Gutenberg | characters after cleaning |
|---|---|---|
| canterbury tales | [22120](https://www.gutenberg.org/ebooks/22120) | 1,046,589 |
| morte darthur 1 | [1251](https://www.gutenberg.org/ebooks/1251) | 878,784 |
| morte darthur 2 | [1252](https://www.gutenberg.org/ebooks/1252) | 1,006,100 |
| sir gawain | [14568](https://www.gutenberg.org/ebooks/14568) | 162,992 |
| forme of cury | [8102](https://www.gutenberg.org/ebooks/8102) | 213,218 |
| piers plowman 1 | [43660](https://www.gutenberg.org/ebooks/43660) | 300,610 |
| chaucer vol1 romaunt minor poems | [43089](https://www.gutenberg.org/ebooks/43089) | 1,018,630 |
| chaucer vol2 boece troilus | [44833](https://www.gutenberg.org/ebooks/44833) | 890,510 |
| chaucer vol3 fame legend astrolabe | [45027](https://www.gutenberg.org/ebooks/45027) | 972,723 |
| gower confessio amantis | [266](https://www.gutenberg.org/ebooks/266) | 1,076,340 |
| piers plowman 2 | [43661](https://www.gutenberg.org/ebooks/43661) | 369,960 |

Cleaning: the Project Gutenberg header and licence are removed, and so are lines that are editorial apparatus rather
than text: trailing line numbers, footnote markers, and textual-variant notes from Skeat's and Macaulay's editions
(lines with manuscript sigla such as `Cp. Ed. Hl.`, or more than 5% digits). The editions' modern-English introductions
and glosses are **not** removed, and Malory is in modern spelling, so the model mixes some modern English with Middle
English. Blocks of 512 tokens were shuffled and split 95/5 into train and validation, so validation blocks come from
the same books as training.

## Training

| | |
|---|---|
| hardware | 1 x NVIDIA L4 (Google Colab), bf16 autocast |
| steps | 1360 = 5 epochs x 272 batches of 16 x 512 tokens (~8k tokens per step) |
| optimizer | AdamW, betas (0.9, 0.95), weight decay 0.1, grad clip 1.0 |
| LR schedule | Warmup-Stable-Decay: linear warmup 10% to 1e-3, stable 75%, linear decay 15% to 5% of peak |
| final loss | train 3.55 (mean of the last steps), validation 3.839 |

![loss curve](loss_curve.png)

Validation loss was still falling at the end of epoch 5, so this corpus is not yet the data ceiling for a model of this
size. The full per-eval log is in `train_log.json`.

## GGUF check

The GGUF files were made with llama.cpp's `convert_hf_to_gguf.py`, with the pre-tokenizer declared as GPT-2's byte-level
regex (which is what the tokenizer uses). Against the fp32 Transformers checkpoint, through Ollama, on 6 prompts
including `þ`/`ȝ` spellings: the prompt token counts are identical in all 6, and the greedy continuations (24 tokens) are
identical in 4 to 5 of 6 per run. Where they differ, it is a near-tie flipping partway through, not a tokenizer
problem.

## Limitations

A 12.6M-parameter model trained for 90 seconds. Its text is plausible-looking Middle English verse and recipe prose
with little sense, frequent invented words and no factual reliability. It reflects the views of 14th- and 15th-century
texts. Use it to learn and experiment, not as a source on Middle English.

## Reproduce

`tinychaucer.ipynb` in this repo is the notebook that produced this model, with its outputs (Colab L4, bf16). The same
notebook on a free-tier Colab T4 (fp16 with loss scaling) trains in 157 s to validation loss 3.843, against 3.839 here.
The GGUF conversion and the Ollama check are `scripts/convert_gguf.py` and `scripts/check_gguf.py` in this repo.
