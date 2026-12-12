# TinyChaucer

A 12.6M-parameter **Middle English** language model, pretrained from scratch in 90 seconds on one Google Colab L4 GPU: Llama architecture (RoPE, RMSNorm, SwiGLU, GQA), an 8,192-token byte-level BPE trained on the corpus, and a Warmup-Stable-Decay schedule. Validation perplexity is 46.5 on 2.35M tokens of public-domain Chaucer, Gower, Langland, *Sir Gawain*, Malory and *The Forme of Cury*.

It is a **base model**, not a chat model. Give it the opening of a line, a speech or a recipe and it continues.

```
ollama run zwfiles/tinychaucer "Whan that Aprille with his shoures soote"
ollama run zwfiles/tinychaucer "Take pork and seeþ it wel, and"
```

- `latest` / `f16`: 25 MB. `q8_0`: 14 MB, with the same greedy output on 5 of 6 test prompts.
- The prompt is sent raw (no template), generation stops at `<|endoftext|>`; defaults: temperature 0.8, top_p 0.92, repeat_penalty 1.15, context 512.

Example (temperature 0.8):

```
And whan the knyght cam unto the castel,
I sette a litel while,
Sette hym on a day,
Al this place for evere.

"My wif and my fader," quod I tho,
"And heve I go noght;
Nake ye noght what me liketh,
As I shal telle yow somme."
```

It writes plausible-looking verse and recipe prose with little sense and many invented words: a teaching model for the pretraining lifecycle, not a source on Middle English.

Weights, notebook, training log and model card: https://huggingface.co/zwfiles/tinychaucer-15m
