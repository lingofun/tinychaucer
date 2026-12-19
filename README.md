# TinyChaucer

A 12.6M-parameter Middle English language model, pretrained from scratch on one Google Colab GPU in about 90
seconds. This repo implements [`docs/guide.md`](docs/guide.md) ("Path A: Pretraining TinyChaucer from Scratch"):
corpus cleaning, an 8k byte-level BPE tokenizer, packed 512-token blocks, a Llama-style model (RoPE, RMSNorm, SwiGLU,
GQA) and a Warmup-Stable-Decay learning-rate schedule.

- **Model:** [huggingface.co/zwfiles/tinychaucer-15m](https://huggingface.co/zwfiles/tinychaucer-15m) (safetensors + GGUF)
- **Ollama:** `ollama run zwfiles/tinychaucer "Whan that Aprille with his shoures soote"`
- **Result:** validation loss 3.839 (perplexity 46.5) on 2.35M tokens of Middle English; the WSD decay phase alone
  took validation loss from 4.04 to 3.84.

![loss curve](results/loss_curve.png)

**New to LLMs?** [`docs/tutorial/`](docs/tutorial/README.md) is a beginner's tutorial built on this model: tokenizer,
embeddings, neurons, attention, RoPE, logits, loss, backpropagation, AdamW, learning-rate schedules, overfitting and
sampling, with figures and animations measured on the published checkpoint, and why each choice beat the alternatives.
[`docs/tutorial_path_b/`](docs/tutorial_path_b/README.md) does the same for Path B: base models, QLoRA, CPT, SFT,
the `<|im_end|>` bug, DPO and its over-optimisation, and whether the assistant can think (it can't; a measured
comparison with Qwen3-1.7B shows what thinking looks like).

**Path B** ([`path_b/`](path_b/README.md), guide [`docs/guide_path_b.md`](docs/guide_path_b.md)): Qwen2.5-1.5B turned
into a Middle English *assistant* with QLoRA continued pretraining, SFT and DPO on one Colab L4, exported to GGUF.
[zwfiles/tinychaucer-assistant-1.5b](https://huggingface.co/zwfiles/tinychaucer-assistant-1.5b),
`ollama run zwfiles/tinychaucer-assistant`, data
[zwfiles/middle-english-qa-synthetic](https://huggingface.co/datasets/zwfiles/middle-english-qa-synthetic).

## Files (Path A)

| path | what |
|---|---|
| `notebook_src.py` | the notebook's source, in percent format (`# %%` cells); edit this |
| `build_notebook.py` | `notebook_src.py` -> `tinychaucer.ipynb` (`--script out.py` for a plain script without `!pip`) |
| `tinychaucer.ipynb` | the notebook to open in Colab |
| `tinychaucer_executed.ipynb` | the notebook with the outputs of the published run (Colab L4; run before the T4 precision fix, which changes nothing on an L4) |
| `scripts/colab_run.sh` | runs the notebook on a Colab GPU with the [Colab CLI](https://pypi.org/project/google-colab-cli/), fetches `tinychaucer-15m.zip`, releases the VM |
| `scripts/convert_gguf.py` | llama.cpp's HF -> GGUF converter, with the custom tokenizer declared as GPT-2 byte-level |
| `scripts/check_gguf.py` | the GGUF model in Ollama against the HF checkpoint: prompt token counts and greedy text |
| `scripts/Modelfile` | the Ollama model: raw prompt (base model), stop at `<|endoftext|>` |
| `hf/README.md` | the Hugging Face model card |
| `results/` | `train_log.json` (every eval, the LR of every step, corpus sources), `samples.json`, `loss_curve.png`, `gguf_check.txt` |

## Changes from the guide

- **More real Middle English.** The guide's six Gutenberg books are kept, but its Malory (1251/1252) is a
  modern-spelling edition, and the six give only about 1M tokens. Skeat's Chaucer vols 1-3, Gower's *Confessio
  Amantis* and *Piers Plowman* vol 2 bring it to 2.35M tokens.
- **Line-level cleaning.** Skeat's and Gower's editions carry line numbers and textual-variant notes ("Cp. Ed. which
  that; Cm. om."); lines with manuscript sigla or more than 5% digits are dropped, and trailing line numbers stripped.
- The tokenizer is trained on the documents (not on the joined file with literal `<|endoftext|>` strings) with the full
  256-byte alphabet, and returns no `token_type_ids` (Llama's `generate()` rejects them).
- `torch.amp` instead of the deprecated `torch.cuda.amp`: bf16 on L4/A100, fp16 with a GradScaler on T4.
- The logged train loss is the mean since the last eval rather than one batch, the LR is recorded every step, and the
  run writes `train_log.json` and a loss/LR plot.

What the guide predicts and what happened: the decay-phase drop is clearly there. Overfitting comes later than the
guide says, because the corpus is twice as big: at 5 epochs validation loss was still falling. A 10-epoch run
(`results/e10/`, same notebook with `EPOCHS=10`) shows the ceiling. Validation loss flattens near 3.85 from epoch 5,
its lowest point is 3.812 at step 1900 (epoch 7), and it ends at 3.909. Train loss meanwhile falls to 2.32, dropping in
steps at each epoch boundary as the model memorises the corpus. The published 5-epoch model (3.839) is kept.

![10-epoch loss curve](results/e10/loss_curve.png)

## Run it

In Colab: open `tinychaucer.ipynb`, pick a GPU runtime, run all. It downloads its own data. Measured: L4 (bf16)
87 s of training, validation loss 3.839; T4 (fp16 + GradScaler) 157 s, 3.843. (`torch.cuda.is_bf16_supported()` says
True on a T4, through emulation, and took 619 s, so the notebook picks bf16 only on compute capability 8.0 and up.)

From a terminal, with the Colab CLI signed in:

```bash
GPU=L4 ./scripts/colab_run.sh             # or GPU=T4; EPOCHS=10 for a longer run; KEEP=1 keeps the VM
```

Locally (any CUDA GPU or CPU): `python build_notebook.py --script run.py && python run.py`
(`TINYCHAUCER_SMOKE=1` runs a 20-step check on two books).

## Publishing

```bash
python scripts/convert_gguf.py ~/llama.cpp dist/tinychaucer-15m --outfile dist/gguf/tinychaucer-15m-f16.gguf --outtype f16
python scripts/convert_gguf.py ~/llama.cpp dist/tinychaucer-15m --outfile dist/gguf/tinychaucer-15m-q8_0.gguf --outtype q8_0
cd dist/gguf && cp ../../scripts/Modelfile . && ollama create zwfiles/tinychaucer -f Modelfile
python scripts/check_gguf.py dist/tinychaucer-15m zwfiles/tinychaucer
ollama push zwfiles/tinychaucer
hf upload zwfiles/tinychaucer-15m <folder with the checkpoint, GGUFs, card, notebook>
```

The texts are public domain (Project Gutenberg); the code and model are Apache-2.0.


