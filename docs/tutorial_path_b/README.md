# Turning a big model into a Middle English assistant, explained with TinyChaucer (Path B)

*A beginner's tutorial. No machine-learning background needed. If words like "token", "loss" or "learning rate" are
new to you, the [Path A tutorial](../tutorial/README.md) explains them from zero; this one recaps them in a sentence
when they come up.*

[Path A](../tutorial/README.md) trained a 12.6-million-parameter model **from scratch**. It learned to *sound* like
Chaucer, but it couldn't answer a question: it only continues text. Path B builds an **assistant**: you ask, it
answers, in 14th-century English, and stops.

> **You:** How can someone keep birds and crows off newly sown grain?
>
> **TinyChaucer Assistant:** Whan the seed is y-sown, sette thyne owene fowles upon the grounde with swynes or houndes
> that han stronge brawnes. Thanne shal no bird fly ther-to ne caste his eyr, for they knowen wel the grece wher-as
> it is y-caste. Eek smyte the erthe with stafes of hevy stone, so that noon may lepe thurgh the drynkes to take hire
> mete.

*(A real answer to a question it never saw in training. The Middle English is convincing; the farming advice is
nonsense. Keep that in mind; we come back to it.)*

Instead of starting from random numbers, Path B starts from **Qwen2.5-1.5B**, a 1.5-billion-parameter model that
Alibaba already trained on about 18 trillion tokens, and teaches it in three short stages on one rented GPU in about
35 minutes. This is how almost every real assistant is made: nobody trains from scratch what they can adapt.

Every number and figure below is measured from the published run (`path_b/results/run2/`), its first attempt
(`results/run1/`), the training data, or the published model, by [`make_figures.py`](make_figures.py) and
[`thinking_test.py`](thinking_test.py).

- Model: [zwfiles/tinychaucer-assistant-1.5b](https://huggingface.co/zwfiles/tinychaucer-assistant-1.5b) ·
  `ollama run zwfiles/tinychaucer-assistant`
- Data: [zwfiles/middle-english-qa-synthetic](https://huggingface.co/datasets/zwfiles/middle-english-qa-synthetic)
- Notebook: [`path_b/tinychaucer_assistant.ipynb`](../../path_b/tinychaucer_assistant.ipynb)

---

## Contents

0. [The big picture: base models, assistants, and the three stages](#0-the-big-picture)
1. [Step 1. Pick a base model](#step-1-pick-a-base-model)
2. [Step 2. Fit it on one GPU: quantization and LoRA (QLoRA)](#step-2-fit-it-on-one-gpu-quantization-and-lora-qlora)
3. [Step 3. The data: real books and synthetic questions](#step-3-the-data-real-books-and-synthetic-questions)
4. [Step 4. Stage 1, continued pretraining (CPT): learn the language](#step-4-stage-1-continued-pretraining-cpt)
5. [Step 5. Stage 2, supervised fine-tuning (SFT): learn to answer](#step-5-stage-2-supervised-fine-tuning-sft)
6. [Step 6. Stage 3, preference tuning (DPO): learn what "better" means](#step-6-stage-3-preference-tuning-dpo)
7. [Step 7. Measuring every stage](#step-7-measuring-every-stage)
8. [Step 8. Shipping: merge, quantize, Ollama](#step-8-shipping-merge-quantize-ollama)
9. [Does TinyChaucer Assistant think?](#9-does-tinychaucer-assistant-think) (no; here is the evidence, and what thinking looks like)
10. [Every choice at a glance](#every-choice-at-a-glance) · [Try it yourself](#try-it-yourself) · [Glossary](#glossary)

---

## 0. The big picture

**A base model** (or *pretrained model*) has read a huge amount of text and learned one skill: continue it. Give it
a question and it does what text on the internet does after a question: often, another question.

**An assistant** (or *chat* / *instruct* model) is a base model with extra training that teaches it a conversation
format: a user turn, then an answer, then stop.

Path B adds three stages of training on top of the base model. Each teaches something different:

```mermaid
flowchart TD
    Q["Qwen2.5-1.5B base model<br/>1.5B parameters, ~18 trillion tokens<br/>knows modern English, can't chat"]
    Q --> L["Load in 4-bit and attach LoRA adapters<br/>(QLoRA: only 1.2% of numbers will train)"]
    L --> C["Stage 1: CPT<br/>read 5,394 passages of real Middle English<br/>learns: the language"]
    C --> S["Stage 2: SFT<br/>945 question/answer examples<br/>learns: to answer, in Middle English, and stop"]
    S --> D["Stage 3: DPO<br/>337 pairs: a better and a worse answer<br/>learns: prefer real Middle English"]
    D --> M["Merge adapters into the model<br/>quantize to 4-bit GGUF (986 MB)"]
    M --> O["Ollama: ollama run zwfiles/tinychaucer-assistant"]
```

Here is what one held-out question looks like after each stage (real answers from the published run):

![The same question answered after each stage](figures/02_stage_answers.gif)

*Base: it doesn't answer; it invents more questions, then gets stuck in a loop (including a stray Chinese
character, a glitch of the raw model). After CPT: still a question, but no loop. After SFT: an answer in Middle
English that stops by itself. After DPO: still more Middle English words.*

| | Path A | Path B |
|---|---|---|
| starting point | 12.6M random numbers | Qwen2.5-1.5B, already trained |
| what's trained | every number | 18.5M adapter numbers (1.2%) |
| training text | 2.35M tokens | the same books + 1,282 synthetic examples |
| result | continues Middle English text | answers questions in Middle English |
| GPU time | 87 s | about 35 minutes (L4) |

---

## Step 1. Pick a base model

**Choice: Qwen2.5-1.5B (the *base* version, not *Instruct*).**

| Option | Why (not) |
|---|---|
| Train from scratch (Path A) | Learns style, but 2.35M tokens can never teach it to understand questions. |
| A 7B-70B model | Better, but needs a bigger GPU and many times the training time. |
| **Qwen2.5-1.5B base** ✓ | Small enough for one L4 with QLoRA, big enough to understand questions; Apache-2.0 licence; and *base* means no existing chat habits to fight. |
| Qwen2.5-1.5B **Instruct** | Already chats, but in modern English, with an assistant personality to unlearn. Starting from base shows every stage clearly. |

**Transfer learning** is the key idea: the base model already knows grammar, how questions work, what bread and
birds and sheep are. We don't teach those again; we only *adapt* it. That's why 1,282 examples are enough when
training from scratch would need millions.

---

## Step 2. Fit it on one GPU: quantization and LoRA (QLoRA)

Training normally changes every parameter. For 1.5B parameters, training with the standard optimizer (AdamW, see
[Path A step 7](../tutorial/README.md#step-7-the-training-loop)) needs about 16 bytes per parameter: the weight, its
gradient, and the optimizer's two running averages.

![Memory three ways](figures/04_memory.png)

*Estimates for the model's numbers only; the activations (intermediate results) need more on top. Full fine-tuning
would not fit on an L4. QLoRA needs about 1.4 GB.*

Two tricks make it fit:

### Trick 1: quantization, storing each weight in 4 bits

A weight is normally a 16-bit number. **Quantization** rounds it to one of only 16 possible values (4 bits), plus one
shared scale for each block of 64 weights. Path B uses **NF4** ("NormalFloat 4"), whose 16 values are spaced to fit
the bell-curve shape that trained weights follow, and *double quantization*, which also compresses the scales. The
base model shrinks from 3.1 GB to about 1.1 GB. (The embedding table stays 16-bit.)

Rounding loses some precision, which would be bad if we were training these weights. We aren't: they are **frozen**.

### Trick 2: LoRA, training a small add-on instead of the model

**LoRA** (Low-Rank Adaptation) leaves each big weight matrix W untouched and adds a small correction next to it:
two thin matrices B and A whose product has W's shape.

![LoRA with real shapes](figures/03_lora.png)

```mermaid
flowchart LR
    X["input x<br/>1,536 numbers"] --> W["W (frozen, 4-bit)<br/>1,536 × 1,536"]
    X --> A["A (trained)<br/>16 × 1,536<br/>squeeze to 16 numbers"]
    A --> B["B (trained)<br/>1,536 × 16<br/>expand back"]
    W --> P(("+"))
    B -- "× alpha / r = 2" --> P
    P --> Y["output"]
```

- **Rank r = 16:** the correction squeezes the input through just 16 numbers. That's enough to learn "speak Middle
  English" without the capacity to rewrite the model. For `q_proj`, 49,152 trained numbers stand in for 2,359,296.
- **Where:** all 7 weight matrices of each of the 28 layers (`q, k, v, o` in attention; `gate, up, down` in the MLP).
  Total: **18,464,768 trainable parameters, 1.18%** of 1.56 billion.
- **alpha = 32:** the correction is multiplied by alpha / r = 2: a volume knob for how strongly the adapter acts.
- **B starts at zero,** so at step 0 the adapter changes nothing and training starts from the exact base model.
- **Dropout 0.05:** during training, 5% of the adapter's inputs are randomly zeroed, a mild guard against memorising.

**QLoRA** = 4-bit frozen base (**Q**) + **LoRA** adapters trained in 16-bit.

| Alternative | Why not |
|---|---|
| Full fine-tuning | ~25 GB for weights and optimizer alone; doesn't fit; and with 1,282 examples, easy to wreck what the base knows. |
| LoRA on a 16-bit base | Fits on an L4 too, but uses 3× the memory for the frozen weights; QLoRA works almost as well. |
| A smaller or larger rank (r = 4, 8, 64) | Not tried here; r = 16 is a common default for style and format tasks. |
| Only attention matrices | The original LoRA paper did this; the QLoRA paper found that adapting every layer was needed to match full fine-tuning. |

---

## Step 3. The data: real books and synthetic questions

```mermaid
flowchart TD
    G["11 Gutenberg books<br/>(Path A's cleaned corpus)"] --> P["cut into ~1,500-character passages"]
    P --> CT["5,394 passages for CPT"]
    P --> CH["166 held out<br/>(to measure perplexity)"]
    GM["Gemini (Colab's built-in AI)<br/>141 calls × 10 items, 40 topics"] --> R["1,410 items: question +<br/>Middle English answer +<br/>modern answer +<br/>mock-archaic answer"]
    R --> F["filter_data.py<br/>keep if most words are in the<br/>real corpus and none is modern"]
    F --> K["1,349 kept"]
    K --> SFT["945 for SFT"]
    K --> DPO["337 for DPO"]
    K --> EV["67 held out for evaluation<br/>(split by question)"]
```

**Two kinds of data, two jobs.**

- **Real text** (Path A's cleaned books, cut into passages) teaches the *language*. It is authentic but has no
  questions and answers.
- **Synthetic Q&A** teaches the *task*. Nobody wrote 1,000 question-and-answer pairs in Middle English in 1390, so
  Path B asked a large model (Gemini) to write them: a question (each written both in modern and in Middle English;
  the evaluation set uses 33 modern and 34 Middle English ones) on
  one of 40 medieval topics (*keeping sheep, herbs and remedies, the parish church, craft guilds...*), plus three
  answers: one in Middle English, one in plain modern English, and one in fake "ye olde" English with
  anachronisms.

**Why filter?** A model writing "Middle English" may slip in modern words or invent spellings. `filter_data.py` keeps
an item only if most of its Middle English words appear in the real corpus and none is on a list of things nobody in
1390 knew (*phone, vitamin, potato, kilogram...*). 1,349 of 1,410 survived. The real books act as the referee.

**Why split by question?** The 67 evaluation questions never appear in training in any form, so a good score can't
come from memorising.

A real SFT example:

> **Q:** How can I cure scab or mange in my sheep?
> **A:** Take pych and tarre, and menge hem wel with unslaked talgh of motoun, and anoynte therwith the bare place of
> the sheep whan the wulle is pulled awey. Kepe hem eek out of wet pastures and reyn, for reyn fedeth this evyl in the
> skyn. Thus shul thy sheep ben y-kepte fro the rot and fro the los of hire flees.

A real DPO pair (the rejected answer is of the "anachronistic" kind):

> **Q:** Why is the crafte y-cleped a mysterye, and may a man open the poyntes therof to straungers?
> **Chosen:** It is y-cleped a mysterye of the word misterium, which is to seyn an art or office that is y-kept
> priuey amonges the bretheren. No man ne oghte to discure the priuytees of the crafte to no foreyn ne aliaunt...
> **Rejected:** Thou shalt not posteth thy secret industrial designs on ye Reddit forum, for trade secrets are
> protected by modern patent laws and registered intellectual property.

**An honest limit.** Synthetic data is only as good as the model that wrote it. Gemini's Middle English *style*
passed the filter, but its medieval "facts" were never checked, and the assistant learned the same confident tone.
(The generation stopped at Colab's free AI quota after 141 of 220 planned calls, which is why there are 1,410 items,
not 2,200.)

---

## Step 4. Stage 1: continued pretraining (CPT)

**What:** keep doing exactly what pretraining did (predict the next token) but on Middle English passages. No
questions, no answers: just reading. One pass over 5,394 passages, packed into 512-token blocks
([packing](../tutorial/README.md#step-3-packing-tokens-into-training-examples)), 25 minutes on an L4.

**Why first:** the base model has seen little Middle English. Reading it first teaches spelling (*whan, nat, swich,
y-sown*), grammar (*thou hast, he gooth*) and vocabulary, so the later stages can build on it.

**Result:** perplexity on 166 held-out passages fell from **43.1 to 25.3**: the model got much less surprised by real
Middle English. (Perplexity is e^loss, roughly "how many tokens it is choosing between"; lower is better. See
[Path A step 5](../tutorial/README.md#step-5-the-loss-how-wrong-was-the-guess).) Answers with a modern word dropped
from 15% to 1.5%.

**Settings and why:**

| setting | value | why |
|---|---|---|
| learning rate | 1e-4, cosine decay | Low enough not to wipe out what the model knows (**catastrophic forgetting**: training hard on narrow data can destroy general skills). |
| epochs | 1 | One careful read; more would start memorising Chaucer. |
| batch | 8 blocks × 2 accumulation steps = 16 | **Gradient accumulation** adds up gradients from 2 small batches before each update, as if the batch were twice as big, without the memory. |
| held out | 3% of passages | A fair test of language knowledge, never trained on. |

CPT alone doesn't create an assistant: the gif above shows it still answers a question with a question.

---

## Step 5. Stage 2: supervised fine-tuning (SFT)

**What:** show the model 945 examples of *(question → ideal answer)* and train it to produce the answer. Two passes,
4 minutes.

### The chat template

A chat model sees a conversation as one long string, with **special tokens** marking whose turn it is. Qwen uses
the *ChatML* format:

![One training example as tokens](figures/05_chat_template.png)

*A real training example, tokenized by Qwen's tokenizer. `<|im_start|>` and `<|im_end|>` ("input message start /
end") wrap each turn. The **system prompt** ("Thou art a wise clerk of fourteenth-century Engelond...") sets the
persona; Ollama sends it automatically.*

### Loss on the answer only (loss masking)

The **loss** ([Path A step 5](../tutorial/README.md#step-5-the-loss-how-wrong-was-the-guess)) is computed only on the
blue tokens: the answer and the closing `<|im_end|>`. The grey prompt tokens are input, not targets. Otherwise the
model would spend effort learning to *write questions* and to repeat the system prompt, instead of learning to
answer.

### The bug that ate the first run: `<|im_end|>`

In the first run, **no answer ever ended**: every one ran on until the 160-token limit. The cause is visible in the
base model's own numbers:

![Embedding norms of the base model](figures/06_im_end_norm.png)

*Each token's embedding is a vector; its length roughly reflects how much training it received. Most tokens sit
around 1.0. `<|im_end|>` (0.41) sits in a spike of about 2,700 tokens at the bottom: the ones the base model barely
ever saw. The base model was not trained to chat, so it never learned this token.*

Why couldn't SFT just teach it? Qwen's input and output share the same embedding table
([tied embeddings](../tutorial/README.md#4f-the-output-logits-and-softmax)), and LoRA doesn't train embeddings. To
end an answer, the model has to give `<|im_end|>` a high score, and its nearly blank vector made that almost
impossible: after a complete answer, the base model gave it a probability of about 0.0003.

**The fix (one line of code):** before training, copy the embedding of `<|endoftext|>` (a token the base model knows
very well as "the text ends here") into `<|im_end|>`. Then LoRA only has to learn *when* to end, not what ending is.
Run 2: **100% of answers ended on their own after SFT** (27% for the base model).

This is a good example of real ML work: the failure looked like a training problem, but the cause was in the data
the base model had never seen.

### Settings and why

| setting | value | why |
|---|---|---|
| learning rate | 2e-4, cosine | Higher than CPT: the task (answer format) is new and LoRA adapters are small. |
| epochs | 2 | A small set of short examples; two passes take 4 minutes (other values weren't compared). |
| eos token | `<|im_end|>` | The training answers end with the same token that stops generation in Ollama. |

**Result:** distinctly Middle English words went from 14% to **36%** of answer words (human-checked reference answers:
40%); 0% modern words; 100% of answers stop.

Perplexity on raw Middle English passages *rose* (25 → 52). That's expected: the adapter now expects a system prompt
and a question, then an answer in a particular style, and raw book passages look less like that. A model is always
specialised towards what it was last trained on.

---

## Step 6. Stage 3: preference tuning (DPO)

SFT shows the model *good* answers. It never shows it *bad* ones. **Preference tuning** does: for the same question,
here is a better answer (*chosen*) and a worse one (*rejected*); make the better one more likely, relative to the
worse.

```mermaid
flowchart LR
    Q["question"] --> P["model being trained"]
    Q --> R["reference model<br/>(frozen copy of the SFT model)"]
    C["chosen answer<br/>(real Middle English)"] --> P
    C --> R
    J["rejected answer<br/>(modern or fake-archaic)"] --> P
    J --> R
    P --> S["how much MORE likely does the trained model<br/>find chosen than rejected,<br/>compared with the reference model?"]
    R --> S
    S --> U["loss: push that gap up,<br/>but gently (beta = 0.1)"]
```

**DPO (Direct Preference Optimization)** does this with one loss and no extra models. Before DPO (2023), the standard
was RLHF with PPO: train a separate *reward model* on the preferences, then use reinforcement learning against it.
That's more steps, more memory and less stable. DPO gets a similar effect directly from the pairs.

**The reference model** is a frozen copy of the model *before* DPO (here, the SFT model). DPO measures improvement
relative to it, and **beta** (0.1) sets how strongly the model is held close to it. Without that anchor, the easiest
way to "prefer" the chosen answer is to make the *rejected* one absurdly unlikely, even if the chosen one also gets
worse.

### When DPO overdoes it: run 1

The first run used the guide's settings (learning rate 5e-5, plain DPO loss). Telling Middle English from modern
English is very easy, so DPO pushed the chosen and rejected answers far apart: a **reward margin** of 14.8. And it
paid for it:

![DPO settings compared](figures/07_dpo_settings.png)

Perplexity on real Middle English more than doubled (48 → 114) and answers became visibly less coherent: the model
learned "avoid anything modern" so hard that its language got worse. This is **over-optimisation**: the model games
the training signal instead of improving.

Two retries:

- **Learning rate 5e-6** (10× lower): safe, but changed almost nothing (Middle English share 0.36 → 0.37).
- **Learning rate 2e-5 plus an SFT term** on the chosen answers (`loss_type=["sigmoid", "sft"]`, also called
  **RPO**): the extra term keeps "write the chosen answer well" in the loss, so DPO can't win by wrecking everything
  else. Middle English share reached the reference answers' 0.40, at a small perplexity cost. **This is the published
  setting.**

**Published run 2:** reward margin 5.9; Middle English share 0.36 → **0.42**; prefers the Middle English answer over
a modern one in 100% of held-out pairs; 97% of answers still end on their own.

| Alternative | Why not |
|---|---|
| Skip preference tuning | SFT reached 0.36; DPO added the last stretch to the reference level. |
| RLHF with PPO | A reward model and RL on top: more moving parts for a task this simple. |
| Plain DPO at the guide's rate | Measured: over-optimised (above). |
| **DPO + SFT term (RPO)** ✓ | Keeps the gain, limits the damage. |

---

## Step 7. Measuring every stage

You can't improve what you don't measure. After every stage the notebook answered the same 67 held-out questions
(greedy decoding, so the answers are repeatable) and scored them automatically:

![Metrics after every stage](figures/01_stages.png)

| metric | what it catches | base | + CPT | + SFT | + DPO |
|---|---|---|---|---|---|
| perplexity on 166 unseen passages | knowledge of the language | 43.1 | **25.3** | 52.1 | 59.0 |
| distinctly Middle English words | style (reference answers: 0.40) | 0.09 | 0.14 | 0.36 | **0.42** |
| answers with a modern word | anachronisms | 15% | 1.5% | 0% | 0% |
| answers that end on their own | the `<|im_end|>` fix | 27% | 34% | **100%** | 97% |
| prefers Middle English over modern | DPO's target, by comparing probabilities | 4% | 27% | 100% | 100% |

Notice what is *not* measured: **whether the answers are true.** No automatic score here can check medieval
sheep-care. That gap is exactly where the assistant fails (next section), and it's the hardest part of evaluating
any language model.

---

## Step 8. Shipping: merge, quantize, Ollama

1. **Merge.** The adapters were trained next to the 4-bit base. For release, they are added into the *16-bit* base
   weights once (W + B × A × 2), giving a normal model with no adapter (12 seconds on a CPU). The same
   `<|im_end|>` fix is applied first, so the merged model matches what was trained.
2. **Convert and quantize.** llama.cpp converts it to GGUF and quantizes it to **Q4_K_M**: mostly 4-bit blocks, with
   more bits for the most sensitive layers; about 5 bits per weight on average. 3.1 GB → **986 MB**.
3. **Ollama.** The `Modelfile` sets the ChatML template, the clerk system prompt, sampling (temperature 0.7, top-p
   0.9, repeat penalty 1.1) and the stop tokens (`<|im_end|>`, `<|endoftext|>`, `<|im_start|>`).

```bash
ollama run zwfiles/tinychaucer-assistant "What is the best cure for a toothache?"
```

---

## 9. Does TinyChaucer Assistant think?

**No.** TinyChaucer Assistant has no thinking (reasoning) mode. It reads the question and immediately writes the
answer, one token at a time.

### What "thinking" means

Some newer models (OpenAI o1/o3, DeepSeek-R1, Qwen3, Claude with extended thinking, Gemini thinking models) are
trained to **write a hidden scratchpad before the answer**: they work the problem out, check it, sometimes change
their mind, then answer. In Qwen3 the scratchpad sits between `<think>` and `</think>` tokens, and apps like Ollama
show it separately or hide it.

```mermaid
flowchart LR
    subgraph N["TinyChaucer Assistant (no thinking)"]
        Q1["question"] --> A1["answer, token by token"]
    end
    subgraph T["A thinking model (e.g. Qwen3)"]
        Q2["question"] --> TH["&lt;think&gt;<br/>work it out, check,<br/>try again...<br/>&lt;/think&gt;"] --> A2["answer"]
    end
```

The model doesn't get smarter; it gets **more tokens to work with**. Every token is one pass through the network, so
writing out intermediate steps gives the model more computation per answer, and each step can build on the last.

### The evidence that Path B can't

1. **The base model wasn't built for it.** Qwen2.5's vocabulary has no `<think>` or `</think>` tokens (checked:
   `make_figures.py` records it in `facts.json`). Qwen3, the next generation, added them.
2. **Nothing in its training taught it.** Every SFT and DPO answer goes straight to the answer: no worked steps.
   Thinking has to be trained (see below); it doesn't appear by itself in a 1.5B model.
3. **Ollama says so.** `ollama show zwfiles/tinychaucer-assistant` lists its capabilities as `completion` and
   `tools`, without `thinking`. Asking for it fails:
   ```
   $ curl localhost:11434/api/chat -d '{"model":"zwfiles/tinychaucer-assistant","think":true, ...}'
   {"error":"\"zwfiles/tinychaucer-assistant\" does not support thinking"}
   ```
4. **Its behaviour shows it.** [`thinking_test.py`](thinking_test.py) asked it five questions that need a few steps
   of reasoning, and asked **Qwen3-1.7B**, a thinking model of about the same size, the same questions with thinking
   off and on. Greedy decoding, run locally with Ollama on 2026-12-19:

![Thinking test results](figures/08_thinking_grid.png)

### Watching a model think

Here is one question from the test, answered three ways:

![TinyChaucer vs Qwen3 without and with thinking](figures/09_thinking.gif)

- **TinyChaucer Assistant** answers instantly, in beautiful Middle English, and never gives a number:
  *"Yif thou have 100 men in thy grist, they shul bynde hem in a ringe and turnen hem aboute as an herthe, for
  togyder they mowe doon the work of foure or fiftene maner."* It learned to *sound* like a medieval clerk, not to
  calculate.
- **Qwen3 with thinking off** answers quickly and confidently: **500 hours. Wrong.** It multiplied instead of
  noticing that more millers share the work.
- **Qwen3 with thinking on** writes 1,740 words to itself first. Partway through it gets 500, notices *"Wait, but
  that seems like 500 hours? But that contradicts the previous answer. Wait, maybe my reasoning here is wrong"*, works
  out each miller's rate (1/5 bushel per hour), checks it two ways, and answers **5 hours. Right.** It used 3,308
  tokens and 22 seconds instead of 273 tokens and 1.8 seconds.

### What the test teaches

- **Thinking helps on tricky multi-step problems** (the millers: wrong → right).
- **Thinking costs time and tokens:** 7 to 18 times more tokens than thinking off, on these five questions.
- **Thinking isn't magic.** On the two Middle English riddles (*"three loves of breed"*; *"If Estre falleth on the
  fourthe day of Aprille..."*) Qwen3 got them wrong with and without thinking. It spent over 2,000 words on the Easter
  question and still answered "Monday". When the same bread question was asked in modern English, both modes got
  1.5 right. The problem was reading Middle English, not reasoning: thinking can't fix a misunderstanding of the
  question.
- **TinyChaucer Assistant was never meant to reason;** it is a *style* model. That's also why its farming advice is
  nonsense: nothing in its training checked facts, and nothing gave it the means to work anything out.

### What it would take to give Path B a thinking mode

Not done in this project, but the recipe is known:

1. **Start from a model that can already think** (e.g. Qwen3-1.7B, which has the `<think>` tokens and the habit), and
   repeat Path B's three stages with its thinking left on; or
2. **Teach thinking with SFT:** add examples whose answers contain a worked scratchpad (*question → `<think>` steps
   `</think>` → answer*), in modern or Middle English; then
3. **Reinforce it with verifiable rewards** (GRPO, as used for DeepSeek-R1): ask questions with checkable answers
   (arithmetic, calendar dates), sample several answers with thinking, and reward the ones whose final answer is
   right. The model learns which kinds of thinking lead to correct answers.

---

## Every choice at a glance

| step | Path B's choice | main alternative | why this choice |
|---|---|---|---|
| Starting point | Qwen2.5-1.5B **base** | from scratch; Instruct version; a bigger model | knows English and questions; fits one L4; no chat habits to unlearn |
| Memory | QLoRA: NF4 4-bit base + 16-bit LoRA | full fine-tuning; 16-bit LoRA | ~1.4 GB instead of ~25 GB |
| Adapter | LoRA r = 16, alpha = 32, all 7 matrices × 28 layers | fewer matrices or rank | 1.18% of parameters; enough for style and format |
| Language data | Path A's cleaned books, 5,394 passages | raw editions | editors' notes stay out |
| Task data | 1,282 Gemini-written items, filtered against the real corpus | hand-written; unfiltered | enough examples, checked for modern words |
| Evaluation | 67 held-out questions, split by question, after every stage | eyeballing | shows what each stage adds |
| Stage 1 | CPT, lr 1e-4, 1 epoch | skip | perplexity 43 → 25; fewer modern words |
| Stage 2 | SFT, lr 2e-4, 2 epochs, loss on answers only | loss on everything | teaches answering, not question-writing |
| `<|im_end|>` | copy `<|endoftext|>`'s embedding into it | train it with LoRA (can't) | 100% of answers end, vs none in run 1 |
| Stage 3 | DPO + SFT term, lr 2e-5, beta 0.1 | plain DPO at lr 5e-5; RLHF | plain DPO over-optimised (perplexity 48 → 114) |
| Export | merge into 16-bit base → GGUF Q4_K_M → Ollama | ship the adapter only | one 986 MB file that runs anywhere |
| Thinking | none | start from Qwen3; add reasoning traces + GRPO | the goal was style; thinking would need different data and training |

---

## Try it yourself

1. **Talk to it:** `ollama run zwfiles/tinychaucer-assistant`, then ask about bread, pilgrims, sheep or knights. Ask
   it to count something and watch it not.
2. **Rerun the training:** open [`path_b/tinychaucer_assistant.ipynb`](../../path_b/tinychaucer_assistant.ipynb) in
   Colab with an L4 or A100 runtime and *Run all* (about 35 minutes on an L4). It downloads the data from Hugging
   Face. Experiments:
   - Comment out `init_im_end(model)` and watch the "stopped" metric stay low (step 5).
   - Set the DPO learning rate to 5e-5 and `loss_type="sigmoid"` to reproduce the over-optimisation (step 6).
   - Skip CPT and compare the Middle English share after SFT.
3. **Run the thinking test:**
   ```bash
   ollama pull zwfiles/tinychaucer-assistant && ollama pull qwen3:1.7b
   python docs/tutorial_path_b/thinking_test.py
   ```
   Add your own questions. Greedy decoding on a GPU isn't perfectly repeatable, so your wording may differ slightly.
4. **Rebuild the figures:** `python docs/tutorial_path_b/make_figures.py` (it downloads Qwen's tokenizer and,
   once, the 467 MB embedding table).

---

## Glossary

*(For token, loss, perplexity, learning rate, epoch, logits and the other basics, see the
[Path A glossary](../tutorial/README.md#glossary).)*

| term | meaning |
|---|---|
| **Adapter** | A small set of trained numbers added to a frozen model (here: LoRA). |
| **Base model** | A pretrained model that only continues text; it hasn't been taught to chat. |
| **Catastrophic forgetting** | Losing general abilities by training too hard on narrow data. |
| **Chat template / ChatML** | The text format with special tokens (`<|im_start|>`, `<|im_end|>`) that marks system, user and assistant turns. |
| **Continued pretraining (CPT)** | More next-token training on new raw text, to learn a language or domain. |
| **DPO** | Direct Preference Optimization: training on (chosen, rejected) answer pairs to prefer the chosen one. |
| **Gradient accumulation** | Adding up gradients from several small batches before one update, to simulate a bigger batch. |
| **GGUF / Q4_K_M** | llama.cpp's model file format / a 4-bit quantization that keeps sensitive layers at higher precision. |
| **GRPO** | A reinforcement-learning method that rewards answers checked as correct; used to teach reasoning. |
| **Instruct / chat model** | A base model further trained to follow instructions in a conversation. |
| **LoRA** | Low-Rank Adaptation: train two thin matrices B·A beside each frozen weight matrix. |
| **Loss masking** | Computing the loss only on the tokens the model should learn to write (the answer). |
| **Merge** | Adding the trained adapter into the base weights to get one ordinary model. |
| **NF4** | A 4-bit number format matched to the bell-curve distribution of trained weights. |
| **Over-optimisation** | Pushing a training signal so hard that the model games it and gets worse overall. |
| **QLoRA** | LoRA on top of a 4-bit quantized, frozen base model. |
| **Quantization** | Storing numbers with fewer bits (here 4) to save memory. |
| **Reference model** | In DPO, the frozen pre-DPO model the trained model is compared against. |
| **Reward margin** | In DPO, how much more the model prefers the chosen answer than the rejected one, relative to the reference. |
| **RLHF / PPO** | The older preference-tuning route: train a reward model, then optimise against it with reinforcement learning. |
| **RPO** | DPO plus an SFT loss on the chosen answers, which keeps DPO from over-optimising. |
| **SFT** | Supervised fine-tuning: training on (prompt → ideal answer) examples. |
| **Special token** | A vocabulary entry with a structural job (turn markers, end of text), not ordinary text. |
| **Synthetic data** | Training data written by another AI model. |
| **System prompt** | An instruction at the start of every conversation that sets the assistant's role. |
| **Thinking / reasoning mode** | A model writing a hidden scratchpad (`<think>...</think>`) before its answer; TinyChaucer Assistant has none. |
| **Transfer learning** | Reusing what a pretrained model knows, so a new task needs little data. |
