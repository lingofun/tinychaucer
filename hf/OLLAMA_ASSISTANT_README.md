# TinyChaucer Assistant

A 1.5B chat model that answers in **late-14th-century Middle English** prose, like a clerk of about 1390. Ask in modern English or in Middle English.

It is Qwen2.5-1.5B adapted on one Google Colab L4 GPU in about 35 minutes: continued pretraining on public-domain Middle English (Chaucer, Gower, Langland, *Sir Gawain*, Malory, *The Forme of Cury*), then supervised fine-tuning on 945 synthetic Q&A pairs, then DPO against modern and mock-archaic answers. All three stages are QLoRA.

```
ollama run zwfiles/tinychaucer-assistant "What is the best cure for a toothache?"
```

```
Q: How shal a yong man chese a good wyf?
A: Chese nat the fayre, but the feithful and the hool, for swich as the brenneth of the tyme is softe to the eyen,
   but he that hath stantynge charitee and trewe wordes. Seke nat a wyf for thy lustes, but for the good of thy
   soule ...
```

**It makes things up.** The style is learned; the facts are not. Its remedies, dates and advice are usually invented. Read it as a period voice, not a source.

- Q4_K_M, 986 MB. ChatML template; default system prompt: *"Thou art a wise clerk of fourteenth-century Engelond. Answere alle questiouns in trewe Middel Englissh prose."*
- Defaults: temperature 0.7, top_p 0.9, repeat_penalty 1.1, context 2048, up to 256 tokens.
- On 67 held-out questions: 0% of answers contain a modern word (base model: 15%), 97% end on their own, and the share of Middle English marker words is 0.42 (the reference answers: 0.40).

Weights, notebook, metrics and the full write-up: [huggingface.co/zwfiles/tinychaucer-assistant-1.5b](https://huggingface.co/zwfiles/tinychaucer-assistant-1.5b). Training data: [zwfiles/middle-english-qa-synthetic](https://huggingface.co/datasets/zwfiles/middle-english-qa-synthetic). The from-scratch sibling: [zwfiles/tinychaucer](https://ollama.com/zwfiles/tinychaucer).

License: Apache-2.0 (as Qwen2.5).
