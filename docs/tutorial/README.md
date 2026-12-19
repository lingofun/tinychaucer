# How an LLM is trained, explained with TinyChaucer

*A beginner's tutorial. No machine-learning background needed; some comfort with "a list of numbers" helps.*

TinyChaucer is a small language model that writes Middle English, the English of Chaucer (about 1400). It was trained
**from scratch**: it started as 12.6 million random numbers and, after 87 seconds on one rented GPU, it writes this:

> **Whan that Aprille with his shoures soote**  *(the prompt we gave it)*
> Up-on the distres, that in the see was he.
> Somtyme a stark strook was this h…

![TinyChaucer writing one token at a time](figures/15_generation.gif)

*The real model generating text. Top: the text so far. Bottom: the six tokens the model considered most likely next.
Orange is the one it actually picked (by a weighted dice roll, explained in [step 9](#step-9-generating-text)).
Temperature 0.8, random seed 3, one of ten seeds tried.*

The steps, ideas and maths that built TinyChaucer are the same ones behind ChatGPT, Claude, Gemini and Llama. The big
models are just much larger and trained on much more text. This tutorial walks through every step of TinyChaucer's
training ("Path A" of the TinyChaucer project), explains each idea from zero, and says **why each choice was made instead of the
alternatives**.

Every number and figure here is **measured on the published model**
([huggingface.co/zwfiles/tinychaucer-15m](https://huggingface.co/zwfiles/tinychaucer-15m)) and its training logs, by
[`make_figures.py`](make_figures.py). The two toy illustrations say so in their titles.

---

## Contents

0. [The big picture](#0-the-big-picture)
1. [Step 1. Collect and clean the text](#step-1-collect-and-clean-the-text)
2. [Step 2. The tokenizer: turning text into numbers](#step-2-the-tokenizer-turning-text-into-numbers)
3. [Step 3. Packing tokens into training examples](#step-3-packing-tokens-into-training-examples)
4. [Step 4. The model: a neuron, a layer, a transformer](#step-4-the-model-a-neuron-a-layer-a-transformer)
   - [4a. Embeddings](#4a-embeddings-a-token-becomes-384-numbers) ·
     [4b. Neurons and the MLP](#4b-neurons-and-the-mlp) ·
     [4c. Attention](#4c-attention-letting-tokens-look-at-each-other) ·
     [4d. Position (RoPE)](#4d-position-how-does-the-model-know-word-order) ·
     [4e. Residuals and RMSNorm](#4e-the-residual-stream-and-rmsnorm) ·
     [4f. Logits](#4f-the-output-logits-and-softmax) ·
     [4g. The whole model and its size](#4g-the-whole-model-and-where-the-parameters-live)
5. [Step 5. The loss: how wrong was the guess?](#step-5-the-loss-how-wrong-was-the-guess)
6. [Step 6. Backpropagation and gradient descent](#step-6-backpropagation-and-gradient-descent)
7. [Step 7. The training loop: optimizer, learning rate, batches, precision](#step-7-the-training-loop)
8. [Step 8. Did it work? Validation, perplexity, overfitting](#step-8-did-it-work-validation-perplexity-overfitting)
9. [Step 9. Generating text](#step-9-generating-text)
10. [Step 10. Shipping the model](#step-10-shipping-the-model-safetensors-gguf-ollama)
11. [Every choice at a glance](#every-choice-at-a-glance)
12. [Try it yourself](#try-it-yourself) · [Glossary](#glossary)

---

## 0. The big picture

A language model does one thing: **given some text, guess the next piece of text.** That's all. Writing a poem,
answering a question or translating are this one skill repeated: guess a piece, add it to the text, guess again.

Training means showing the model real text, letting it guess every next piece, measuring how wrong it was, and
nudging its numbers so it is a little less wrong next time. Repeat that millions of times. Nobody writes rules about
grammar or spelling: the model has to discover them because they help it guess.

```mermaid
flowchart TD
    A["11 public-domain books<br/>Chaucer, Gower, Langland,<br/>Gawain, Malory, recipes"] --> B["Clean<br/>remove line numbers,<br/>editors' notes"]
    B --> C["Tokenizer<br/>learn 8,192 text pieces"]
    C --> D["Encode + pack<br/>2.35M tokens into<br/>4,587 blocks of 512"]
    D --> E["Split<br/>95% train<br/>5% validation"]
    E --> F["Model<br/>12.6M random numbers"]
    F --> G["Training loop<br/>1,360 steps, 87 s"]
    G --> H["Check<br/>validation loss 3.84"]
    H --> I["Generate<br/>Middle English"]
    I --> J["Ship<br/>Hugging Face, Ollama"]
```

| | TinyChaucer | a large modern model (for scale) |
|---|---|---|
| Parameters (the adjustable numbers) | 12.6 million | hundreds of billions |
| Training text | 2.35 million tokens | 10+ trillion tokens |
| Hardware | 1 Colab L4 GPU | thousands of GPUs |
| Training time | 87 seconds | months |

Same recipe; about a million times smaller in every direction. That is why TinyChaucer is a good way to learn:
you can run the whole thing yourself for less than one compute unit.

---

## Step 1. Collect and clean the text

**What happens.** The notebook downloads 11 public-domain books from Project Gutenberg: Chaucer's works (Skeat's
edition, vols 1-4), *Sir Gawain and the Green Knight*, Gower's *Confessio Amantis*, *Piers Plowman*, Malory's
*Morte Darthur*, and *The Forme of Cury* (a 14th-century cookbook). Total: 7.9 million characters.

**Concept: the corpus.** The collection of training text is called the *corpus*. The model can only learn what is in
it. Everything it will ever "know" (spelling, rhyme, who Arthur is, how to stew pork) comes from these books.

**Why these books:**

- **Public domain.** Written 600 years ago and edited over 100 years ago, so anyone may train on them and publish
  the result.
- **Poetry *and* prose.** With only Chaucer's verse the model would only write rhyming couplets. Malory's prose and
  the cookbook teach it other kinds of sentences: compare the recipe it writes in [step 9](#step-9-generating-text).
- **More books than the original guide.** The guide TinyChaucer follows used six books, about 1 million tokens. Four
  more volumes bring it to 2.35 million. With a corpus this small, more real text was the single biggest improvement
  available ([step 8](#step-8-did-it-work-validation-perplexity-overfitting) shows why).

**Cleaning.** Scholarly editions are full of things that are not Middle English: line numbers (`1215`), and notes
about how manuscripts differ (`Cp. Ed. which that; Cm. om.`). If those stay in, the model learns them as if they
were the language, and its writing will be sprinkled with fake manuscript codes. The cleaning code drops:

- the Project Gutenberg licence header and footer;
- line numbers at the end of verse lines;
- lines that are more than 5% digits (indexes, page references);
- lines containing manuscript abbreviations such as `Cp.` or `MSS.`;
- `[Footnote ...]` and `[Illustration]` markers.

**Alternatives and why not:**

| Alternative | Why not here |
|---|---|
| Use the raw files | Line numbers and editors' notes become part of "Middle English". |
| Add modern English text (Wikipedia etc.) | More data, but the model would mostly learn modern English. To *mix* languages, start from an existing model instead: that is Path B. |
| Clean with an AI model | Slow and could rewrite the text. Simple rules are fast and predictable. |

**An honest flaw.** Malory's edition here uses *modern* spelling. The model learned that too: one of its neurons
responds to the modern word "said" (you will meet its cousin in [step 4b](#4b-neurons-and-the-mlp)). Data decisions
leave fingerprints in the model.

---

## Step 2. The tokenizer: turning text into numbers

A neural network can only do arithmetic. Text has to become numbers first. The tool that does it is the
**tokenizer**. It cuts text into pieces called **tokens** and gives each piece an ID number.

![How TinyChaucer's tokenizer cuts text](figures/01_tokens.png)

*Real output of TinyChaucer's tokenizer. Common words like ` with` and ` knyght` are single tokens. Rarer words are
cut into common parts (` sh` + `oures`). The letter ȝ (yogh) is so rare it has no token: it is stored as its two
raw bytes.*

### How the vocabulary is learned: Byte-Pair Encoding (BPE)

TinyChaucer's tokenizer was *trained* on the corpus with **byte-level BPE**:

1. Start with the 256 possible bytes: every character, in any language, is one or more bytes, so nothing can ever be
   "unknown".
2. Count every pair of neighbouring pieces in the corpus. The most common pair (say `t` + `h`) becomes a new piece
   `th`.
3. Repeat: `th` + `e` → `the`, then ` ` + `the` → ` the`, and so on.
4. Stop when the vocabulary has **8,192** pieces.

The result is a vocabulary tuned to Middle English: ` knyght`, ` seyde`, ` quod` and ` seeþ` are single tokens
because they are frequent *in these books*. On the whole corpus, a token is 3.38 characters on average.

### Why a custom tokenizer, and why 8,192?

| Option | Tokens for the corpus | Problem |
|---|---|---|
| One token per character | ~7.9M (3.4× more) | Every sentence becomes 3.4× longer, so the model sees 3.4× less text in its 512-token window, and training is 3.4× slower. |
| One token per word | short | Middle English spells the same word many ways (*seyde, seide, sayde, said*). The vocabulary explodes and every unseen spelling is "unknown". |
| Borrow GPT-2's or Llama's tokenizer | (not measured) | Built for modern English: its pieces fit modern spellings, and its 32,000-50,000-token vocabulary is too big for a tiny model (see below). |
| **Byte-level BPE, 8,192, trained here** ✓ | 2.35M | Never "unknown" (bytes), short sequences, and small. |

**Why the vocabulary size matters for a small model.** Each token gets its own row of 384 numbers in the model (its
*embedding*, [step 4a](#4a-embeddings-a-token-becomes-384-numbers)). So:

- 8,192 tokens × 384 = **3.15M parameters**, a quarter of the model;
- a 32,000-token vocabulary would need 12.3M, the size of the entire model;
- 50,257 (GPT-2's) would need 19.3M.

A small vocabulary leaves the parameter budget for the parts that do the thinking.

**Special tokens.** Two IDs are reserved: `<|endoftext|>` (ID 0) marks the boundary between two books, and
`<|pad|>` (ID 1) is a filler that, thanks to step 3, is never actually needed.

---

## Step 3. Packing tokens into training examples

The model reads a fixed window of **512 tokens** at a time (its *context length*). The 2.35M-token corpus has to be
cut into pieces of exactly that size.

The obvious way is one example per paragraph or stanza, filling the rest of the 512 slots with `<|pad|>`. The corpus
has 20,306 paragraphs, and the middle one is only 63 tokens long. So:

![Padding versus packing](figures/02_packing.png)

*Top: padding. 80% of the GPU's work would go into the grey filler. Bottom: packing, what TinyChaucer does. All
books are joined into one long stream (separated by `<|endoftext|>`) and cut every 512 tokens. No waste.*

Packing gives 4,587 blocks. They are shuffled and split: **4,357 for training** and **230 for validation** (a held-out
5% the model never trains on, used to check it is learning rather than memorising; see
[step 8](#step-8-did-it-work-validation-perplexity-overfitting)).

**Why 512 tokens?** About 1,700 characters: several stanzas or a whole recipe, enough to learn rhyme and structure.
Attention's cost grows with the *square* of the length ([step 4c](#4c-attention-letting-tokens-look-at-each-other)),
so 2,048 would cost about 16 times more per block in attention. For short poems and recipes, 512 is a good trade.

**The catch with packing.** A block can start in the middle of a sentence, or contain the end of one book and the
start of another. The model learns that `<|endoftext|>` means "new text starts here", which turns out to be fine.

---

## Step 4. The model: a neuron, a layer, a transformer

The model is a big mathematical function: 512 token IDs go in; for every position, a score for each of the 8,192
possible next tokens comes out. Its behaviour is set by **12,587,904 parameters** (also called *weights*): numbers
that start random and are adjusted by training. TinyChaucer uses the **Llama** design (Meta's open model family),
scaled down.

```mermaid
flowchart TD
    T["512 token IDs<br/>e.g. 6061 = ' Gamelyn'"] --> E["Embedding table<br/>each ID becomes 384 numbers"]
    E --> B1["Transformer block 1<br/>attention + MLP"]
    B1 --> B2["Transformer block 2"]
    B2 --> B3["... blocks 3, 4, 5 ..."]
    B3 --> B6["Transformer block 6"]
    B6 --> N["Final RMSNorm"]
    N --> O["Output layer<br/>(the embedding table, reused)<br/>384 numbers become 8,192 scores = logits"]
    O --> S["softmax<br/>scores become probabilities"]
```

Let's build it up from the smallest part.

### 4a. Embeddings: a token becomes 384 numbers

The first layer is a lookup table with 8,192 rows (one per token) and 384 columns. Token ` seyde` becomes its row: a
list of 384 numbers, called a **vector** or **embedding**. At the start the numbers are random. During training they
move so that tokens used in similar ways end up with similar vectors. Nobody tells the model which words are alike;
it finds out because it helps the guessing.

![TinyChaucer's learned word vectors](figures/03_embeddings.png)

*24 real token vectors from the trained model, squashed from 384 dimensions to 2 with PCA (a standard way to draw
high-dimensional points flat). Speech verbs, kitchen words and family words form three separate groups.*

The nearest neighbours of a few tokens (similarity of vectors, 1.0 = identical direction):

| token | most similar tokens in the trained model |
|---|---|
| ` seyde` (said) | ` sayde` 0.64, ` seide` 0.61, ` cryde` 0.60, ` spak` 0.59, ` seyden` 0.59, ` answerde` 0.57 |
| ` salt` | ` safroun` 0.71, ` sugur` 0.66, ` ayrenn` (eggs) 0.65, ` boile` 0.62, ` seeþ` (boil) 0.61 |
| ` fader` (father) | ` Sone` 0.62, ` suster` 0.49, ` maister` 0.48, ` moder` 0.47, ` doghter` 0.46 |
| ` knyght` | ` Jewes` 0.62, ` kyng` 0.62, ... (noisier: a 12M model's knowledge is rough) |

Notice ` seyde` sits next to its other spellings ` sayde` and ` seide`. The model worked out that these are the same
word, which word-level tokenization (step 2) could never have shared.

### 4b. Neurons and the MLP

**One artificial neuron** is a tiny calculation: multiply each input by a weight, add the results up, then pass the
sum through an **activation function** (a bend):

```
inputs:   x1 = 0.5    x2 = -1.0    x3 = 2.0
weights:  w1 = 0.8    w2 =  0.3    w3 = 0.5
sum = 0.5×0.8 + (-1.0)×0.3 + 2.0×0.5 = 0.4 - 0.3 + 1.0 = 1.1
output = SiLU(1.1) = 1.1 × sigmoid(1.1) = 1.1 × 0.75 = 0.82
```

```mermaid
flowchart LR
    x1["x1 = 0.5"] -- "× 0.8" --> S(("sum<br/>1.1"))
    x2["x2 = -1.0"] -- "× 0.3" --> S
    x3["x3 = 2.0"] -- "× 0.5" --> S
    S --> A["activation<br/>SiLU(1.1) = 0.82"]
    A --> out["output"]
```

Why the bend? Without it, stacking layers of weighted sums would just be one big weighted sum: a straight line, no
matter how many layers. The bend lets the network build curves, thresholds and "if this, then that" behaviour.

![Activation functions](figures/06_activations.png)

**Choice: SiLU (inside SwiGLU) instead of ReLU or GELU.** ReLU (the 2012 favourite) is just `max(0, x)`: simple, but
its sharp corner gives zero gradient for every negative input, so a neuron can "die" and stop learning. GELU (GPT-2)
and SiLU (Llama) are smooth versions. Llama-style models use SiLU in a *gated* layout, explained next.

**The MLP (multi-layer perceptron)** in each transformer block is 1,024 neurons side by side. TinyChaucer uses the
**SwiGLU** variant:

```
gate = SiLU(x · W_gate)      384 numbers → 1,024
up   =      x · W_up         384 numbers → 1,024
out  = (gate × up) · W_down  1,024 → back to 384
```

The `gate` decides how much of each of the 1,024 `up` values to let through. This gating trains better than a plain
MLP at the same size, which is why Llama, Gemma, Qwen and Mistral all use it. Because SwiGLU has three weight matrices
instead of two, its width is set to 1,024 rather than the classic 4 × 384 = 1,536, so the parameter count stays the
same (2/3 × 1,536 = 1,024).

**A real neuron.** Each of the 1,024 positions in the middle of an MLP is a neuron we can watch. `make_figures.py`
ran 153,600 tokens of the corpus through the model and searched all 6,144 MLP neurons for one that responds to speech
verbs. Neuron 609 in layer 4 stays almost silent (median activation 0.003; above 1.0 on only 1% of tokens) but fires
on these:

| activation | ...text before | **token** | text after... |
|---|---|---|---|
| 13.8 | `of his heed?” / “Gamelyn,”` | **` seyde`** | ` Adam “it` |
| 13.5 | `/ 'Shame, Shame,'` | **` seyde`** | ` Ielousy, /` |
| 12.4 | `til and fra.” / Aleyn` | **` answerde`** | `, “Io` |
| 11.5 | `your journey. And so` | **` departed`** | ` Sir Palomides from them` |
| 11.4 | `“It shal be doon,”` | **` quod`** | ` Simkin, “` |

(` / ` marks a line break.) Nobody programmed a "someone is speaking" detector. It appeared because knowing that a
speech verb just happened helps predict what comes next: a name, then an opening quotation mark. Most neurons are
not this tidy; this one was picked *because* it is easy to read.

### 4c. Attention: letting tokens look at each other

The MLP works on each token alone. But to guess the word after `"Sir," quod`, the model has to look back at earlier
tokens. **Attention** is the part that moves information between positions.

For every token, the model computes three vectors from its 384 numbers:

- a **Query** (Q): "what am I looking for?"
- a **Key** (K): "what do I contain?"
- a **Value** (V): "what do I hand over if someone attends to me?"

```mermaid
flowchart LR
    X["each token's<br/>384 numbers"] --> Q["Query<br/>what am I looking for?"]
    X --> K["Key<br/>what do I offer?"]
    X --> V["Value<br/>what I hand over"]
    Q --> SC["score = Q · K / √64<br/>for every earlier token"]
    K --> SC
    SC --> M["causal mask<br/>future tokens: score = -∞"]
    M --> SM["softmax<br/>scores become weights<br/>that sum to 1"]
    SM --> W["weighted average<br/>of the Values"]
    V --> W
    W --> O["output projection<br/>back to 384 numbers"]
```

The score between two tokens is the **dot product** of one's Query and the other's Key (multiply matching numbers,
add them up): a big score means "this is what I was looking for". Softmax ([4f](#4f-the-output-logits-and-softmax))
turns the scores into weights that add up to 1, and the token takes the weighted average of everyone's Values.
Dividing by √64 = 8 keeps the scores in a range where softmax doesn't saturate.

**The causal mask.** When predicting token 10, the model must not peek at token 11, or training would be cheating:
the answer would be visible. So every score for a *later* position is set to minus infinity, which softmax turns into
a weight of exactly 0. That is the grey triangle below.

![Two real attention heads](figures/04_attention.png)

*Two of TinyChaucer's 36 attention heads on the first lines of the Canterbury Tales. Each row is one token
"looking back"; dark cells are where it looks. Left: a head that mostly attends to the previous token (54% of its
attention, on average). Right: a head that parks attention on the very first token when it has nothing better to
do. Researchers call this an "attention sink"; it is a normal, learned behaviour.*

**Multi-head attention.** Each layer runs **6 heads** in parallel, each with its own 64-number Q, K and V, so one head
can track "the previous token" while another tracks "who is speaking". 6 heads × 64 = 384.

**Choice: Grouped-Query Attention (GQA), 6 query heads sharing 2 key/value heads.** Every 3 query heads share one Key
and Value. Compared to giving all 6 heads their own:

| | standard multi-head | **GQA, 2 KV heads** ✓ | multi-query (1 KV head) |
|---|---|---|---|
| attention parameters per layer | 589,824 | 393,216 | 344,064 |
| memory for K/V while generating | 3× | 1× | 0.5× |
| quality | best | almost the same | noticeably worse |

GQA saves 1.18M parameters across the 6 layers (9% of the model) and makes generation use less memory, at a small
cost. It is the standard in Llama 3, Gemma and Qwen, so TinyChaucer uses the same layout.

### 4d. Position: how does the model know word order?

Attention by itself has no idea of order: "the knyght slew the kyng" and "the kyng slew the knyght" contain the same
tokens. Position has to be added.

**Choice: RoPE (rotary position embeddings).** Before the Query·Key dot product, RoPE *rotates* each pair of numbers
in Q and K by an angle that grows with the token's position. Some pairs rotate fast (good for "the word right
before me"), some slowly (good for "about 200 tokens ago").

![RoPE rotation picture](figures/14_rope.png)

Because both Q and K are rotated, their dot product depends only on the **distance** between the two tokens, not
on where they sit in the block. That is exactly what language needs: "two words back" means the same thing at
position 10 and at position 400.

| Alternative | Why not |
|---|---|
| Learned position vectors (GPT-2) | 512 × 384 = 196,608 extra parameters, and they know absolute, not relative, position. |
| Sine-wave positions added to the input (original 2017 Transformer) | No parameters, but the position signal gets mixed into the token's meaning. |
| **RoPE** ✓ | No parameters, relative distance, used by nearly every modern LLM. |

### 4e. The residual stream and RMSNorm

Each transformer block does two things, each wrapped the same way:

```mermaid
flowchart TD
    X["x: 384 numbers per token"] --> N1["RMSNorm"]
    N1 --> A["Attention<br/>6 query heads, 2 KV heads,<br/>RoPE, causal mask"]
    A --> P1(("+"))
    X --> P1
    P1 --> N2["RMSNorm"]
    N2 --> M["MLP (SwiGLU)<br/>384 → 1,024 → 384"]
    M --> P2(("+"))
    P1 --> P2
    P2 --> Y["to the next block"]
```

**Residual connections** (the `+` circles). A block doesn't *replace* x; it *adds* its output to x. Think of x as a
shared notebook (the *residual stream*): each block reads it and writes a note into it. This matters for training:
gradients ([step 6](#step-6-backpropagation-and-gradient-descent)) can flow straight back through the `+` path, so
deep stacks still learn. Without residuals, networks deeper than a handful of layers barely train.

**Normalization.** Numbers in the stream can grow or shrink from layer to layer. **RMSNorm** rescales each token's 384
numbers so their typical size (root-mean-square) is 1, then multiplies by 384 learned scales. TinyChaucer applies it
*before* each sub-layer ("pre-norm").

| Alternative | Why not |
|---|---|
| LayerNorm (GPT-2, BERT) | Also subtracts the mean and adds a bias: a little more work, no measurable gain for LLMs. |
| Post-norm (normalize *after* adding, as in the 2017 Transformer) | Less stable early in training; needs a long, careful warmup. |
| **Pre-norm RMSNorm** ✓ | Simple, stable, used by Llama-family models. |

TinyChaucer also has **no bias terms** (the "+ b" in "w·x + b") in attention or the MLP: like Llama, it saves
parameters without hurting quality.

### 4f. The output: logits and softmax

After block 6 and a final RMSNorm, each position holds 384 numbers. The output layer turns them into **8,192 scores,
one per token in the vocabulary**. These raw scores are called **logits**. They can be any number: for the prompt
`And whan the knyght cam unto the`, the logits range from -8.27 to 8.10.

**Softmax** turns logits into probabilities (all positive, adding up to 1):

```
probability(token) = e^(its logit) / sum over all 8,192 tokens of e^(logit)
```

A worked example with the real top 3 logits for that prompt:

| token | logit | e^(logit - 8.10) | share among these 3 | real probability (all 8,192) |
|---|---|---|---|---|
| ` kyng` | 8.10 | 1.000 | 68% | 15.9% |
| ` frere` (friar) | 6.89 | 0.298 | 20% | 4.7% |
| ` Jewes` | 6.29 | 0.164 | 11% | 2.6% |

A logit 1.21 higher means e^1.21 = 3.35 times more likely, whatever the other tokens are. Subtracting the biggest
logit first (the `- 8.10`) doesn't change the result and keeps the computer from overflowing on huge exponentials.

**Choice: tied embeddings.** The output layer needs a 384 × 8,192 matrix: the same shape as the embedding table. TinyChaucer
**reuses the embedding table** for it (`tie_word_embeddings=True`): the vector that *means* ` seyde` on the way in
also *scores* ` seyde` on the way out. That saves 3.15M parameters. Untied, the model would have 15.7M parameters,
which is where the "15m" in its name comes from: the guide estimated ~15M. Big models usually untie (they can afford
it and gain a little); for a tiny model, a quarter of the budget is too much to spend twice.

### 4g. The whole model and where the parameters live

![Where the parameters live](figures/08_params.png)

Counting one transformer block by hand:

| part | shape | parameters |
|---|---|---|
| Query projection | 384 × 384 | 147,456 |
| Key projection (2 KV heads × 64) | 384 × 128 | 49,152 |
| Value projection | 384 × 128 | 49,152 |
| Attention output | 384 × 384 | 147,456 |
| MLP gate, up | 2 × 384 × 1,024 | 786,432 |
| MLP down | 1,024 × 384 | 393,216 |
| two RMSNorm scales | 2 × 384 | 768 |
| **one block** | | **1,573,632** |

6 blocks (9,441,792) + embeddings (3,145,728) + final norm (384) = **12,587,904**: exactly what PyTorch reports.

**Why 6 layers × 384 wide?** For a fixed budget, a model can be deep and narrow or shallow and wide. A handful of
layers a few hundred numbers wide is a common, balanced shape at ~10M parameters, and it is the guide's choice
(no other shapes were tried). More importantly, the size is matched to the data: a bigger model would only memorise 2.35M tokens
faster (see [step 8](#step-8-did-it-work-validation-perplexity-overfitting)).

**Initialisation.** Before training, every weight is drawn at random from a bell curve with standard deviation 0.02
(`initializer_range`). Random, so different neurons start different and can learn different things (if all started
equal, they would all stay identical). Small, so the first outputs are mild and the first gradients sane.

---

## Step 5. The loss: how wrong was the guess?

Training needs one number that says how bad the model's guesses are. That number is the **loss**.

TinyChaucer learns by **next-token prediction**: for every position in a 512-token block, predict the token at the
next position. One block therefore gives **511 guesses** to grade, and the "right answers" come free from the text
itself. No human labelling is needed: this is called *self-supervised* learning, and it is why LLMs can learn from
any pile of text.

**Choice: cross-entropy loss.** For each guess, take the probability the model gave to the token that actually came
next, and compute `-ln(probability)`:

| what the model said | real next token | loss for this guess |
|---|---|---|
| 15.9% for ` kyng` | ` kyng` | -ln 0.159 = **1.84** |
| 4.7% for ` frere` | ` frere` | -ln 0.047 = **3.05** |
| 0.94% for ` gate` | ` gate` | -ln 0.0094 = **4.67** |
| 100% (perfect) | | -ln 1 = **0** |
| 1/8,192 (random guessing) | | -ln(1/8,192) = **9.01** |

The training loss is the average over all 511 × 16 = 8,176 guesses in a batch.

Why this formula and not, say, "1 minus the probability"? Because `-ln` punishes confident mistakes very hard: giving
the right token 0.01% costs 9.2, giving it 1% costs 4.6. The model learns to never be *certainly* wrong. Cross-entropy
is also exactly the maths of "how many bits does it take to compress the text with this model", so a lower loss
literally means a model that understands the text's patterns better.

**Perplexity** is the same number in friendlier units: e^loss. TinyChaucer's final validation loss of 3.839 is a
perplexity of 46.5: on average, the model is as unsure as if it were choosing between 46.5 equally likely tokens,
down from 8,192 at the start.

---

## Step 6. Backpropagation and gradient descent

We have a loss. Now: which way should each of the 12.6 million numbers move to make it smaller?

### Gradient descent: walking downhill

Picture the loss as a landscape: each position is a setting of all the weights, and the height is the loss. The
**gradient** is the slope: for each weight, "if I increase this a tiny bit, how much does the loss change?" Gradient
descent takes a small step *downhill*:

```
new weight = old weight - learning_rate × gradient
```

The **learning rate** is the step size. It is the most important setting in training:

![Gradient descent with three learning rates](figures/13_gradient_descent.gif)

*Toy example with one weight. Too small: progress is painfully slow. About right: it settles at the bottom. Too
big: every step overshoots further and the loss explodes. Real training with 12.6M weights behaves the same way in
12.6M directions at once.*

### Backpropagation: computing 12.6 million slopes at once

Measuring each weight's slope one at a time (nudge it, rerun the model) would take 12.6 million runs per step.
**Backpropagation** gets all of them in one backward pass, using the *chain rule* from calculus: if A affects B and B
affects the loss, then (effect of A on loss) = (effect of A on B) × (effect of B on loss).

A tiny worked example. One weight w = 0.5, one input x = 2, and the right answer t = 3:

```mermaid
flowchart LR
    w["w = 0.5"] --> mul["y = w × x = 1.0"]
    x["x = 2"] --> mul
    mul --> L["loss = (y - 3)² = 4.0"]
    L -. "backward: d loss / d y = 2(y - 3) = -4" .-> mul
    mul -. "backward: d loss / d w = -4 × x = -8" .-> w
```

1. **Forward pass:** compute y = 1.0 and loss = 4.0, remembering every intermediate value.
2. **Backward pass:** start at the loss and walk the graph backwards. d loss/d y = 2(y - 3) = -4. Since y = w × x,
   d y/d w = x = 2. Chain rule: d loss/d w = -4 × 2 = **-8**.
3. **Update** with learning rate 0.05: w = 0.5 - 0.05 × (-8) = **0.9**. Now y = 1.8 and the loss is 1.44, down from 4.0.

TinyChaucer's forward pass is millions of such multiplications and additions. PyTorch records them all and, when the
code calls `loss.backward()`, runs the chain rule backwards through every one, producing one gradient per parameter.
The backward pass costs about twice as much as the forward pass, so a training step costs roughly 3 forward passes.

### Gradient clipping

Occasionally one weird batch produces a huge gradient, and a huge step can wreck what the model has learned. The
training loop measures the **length** of the whole gradient (all 12.6M slopes combined, the *gradient norm*) and, if
it exceeds **1.0**, shrinks it to length 1.0 while keeping its direction.

![Gradient norm during training](figures/12_grad_norm.png)

At the 28 moments it was logged, the gradient norm was between 0.55 and 0.86, below the limit: in this run the clip
was a seat belt that wasn't visibly needed (it may have acted on steps in between, which weren't logged). That's the
point of a seat belt.

---

## Step 7. The training loop

Put the pieces together and repeat:

```mermaid
flowchart TD
    A["Take a batch<br/>16 blocks × 512 tokens"] --> B["Forward pass<br/>logits for every position"]
    B --> C["Loss<br/>cross-entropy vs. the real next tokens"]
    C --> D["Backward pass<br/>a gradient for every parameter"]
    D --> E["Clip<br/>gradient length at most 1.0"]
    E --> F["AdamW step<br/>move every parameter"]
    F --> G["Scheduler<br/>set the next learning rate"]
    G --> H{"every 50 steps?"}
    H -- "yes" --> I["Measure validation loss<br/>log it"]
    H -- "no" --> A
    I --> A
```

### Batches, steps and epochs

- **Batch:** 16 blocks processed together = 8,192 tokens per step. The gradient is averaged over the batch: a
  less noisy direction than one block, and GPUs are fast at doing 16 at once.
- **Step:** one forward + backward + update. 4,357 training blocks ÷ 16 = **272 steps per epoch**.
- **Epoch:** one pass over all the training data. TinyChaucer trains **5 epochs = 1,360 steps**, seeing 11.1M tokens
  (each token about 5 times).

### The optimizer: AdamW

Plain gradient descent uses the same step size for every weight. **Adam** gives each weight its own, adaptive step:

- **Momentum** (`beta1 = 0.9`): instead of the raw gradient, use a running average of recent gradients. Like a
  heavy ball rolling downhill, it smooths out zig-zags from noisy batches.
- **Per-weight scale** (`beta2 = 0.95`): divide each weight's step by a running average of its recent gradient
  *size*. Weights with big, jumpy gradients take careful steps; weights with tiny gradients still move.

The **W** is **weight decay** (`0.1`): every step, shrink all weights by a tiny fraction (learning rate × 0.1). It
keeps weights from growing without limit and slightly discourages memorising. "Decoupled" (the W in AdamW) means the
shrinking is applied directly, not mixed into the gradient, which works better with Adam's per-weight scaling.

| Alternative | Why not |
|---|---|
| Plain SGD | One step size for all weights. Transformers train much worse with it. |
| Adam without decoupled weight decay | Weight decay gets distorted by the per-weight scaling. |
| `beta2 = 0.999` (the textbook default) | Reacts slowly when gradients suddenly grow; 0.95 is the usual LLM setting for stability. |
| Newer optimizers (Lion, Muon, ...) | Promising, but AdamW is the well-understood standard. |

A simplification to know about: this notebook applies weight decay to *every* parameter, including RMSNorm scales
and embeddings. Many larger training codes exclude those. At this scale it makes little difference.

### The learning-rate schedule: Warmup-Stable-Decay

The learning rate doesn't stay fixed. TinyChaucer uses **Warmup-Stable-Decay (WSD)** with a peak of 0.001:

![Learning-rate schedules](figures/09_lr_schedules.png)

1. **Warmup, first 10% (136 steps):** rise from 0 to 0.001. At the start the weights are random, the gradients are
   wild, and Adam's running averages are empty. Full-size steps right away can push the model into a bad region it
   never recovers from.
2. **Stable, 75% (1,020 steps):** hold 0.001. Big steps make fast progress, but the model "bounces around" the bottom
   of the valley instead of settling in.
3. **Decay, last 15% (204 steps):** fall linearly to 5% of the peak. Smaller steps let it settle. In this run the
   validation loss dropped from **4.04 to 3.84 during the decay alone**, its biggest late gain
   ([figure in step 8](#step-8-did-it-work-validation-perplexity-overfitting)).

| Alternative | Why not here |
|---|---|
| Constant learning rate | Never settles; ends with a higher loss. |
| Cosine decay (the most common choice) | Works well, but starts slowing down almost immediately, and you have to know the total number of steps in advance. |
| **WSD** ✓ | Spends most of the run at full speed; the decay can be started from any saved point, so you can train longer later without starting over. Popularised by MiniCPM (2024). |

**Why a peak of 0.001?** Small models tolerate larger learning rates than big ones (GPT-3's 175B model used 0.00006).
0.001 is a common, safe value for a ~10M model with warmup and clipping.

### Mixed precision: bf16

Every number in the model can be stored with more or fewer bits:

| format | bits | range | precision | in TinyChaucer |
|---|---|---|---|---|
| fp32 | 32 | huge | ~7 digits | the master copy of the weights |
| **bf16** | 16 | as huge as fp32 | ~3 digits | the forward and backward maths on the L4 |
| fp16 | 16 | small (max 65,504) | ~3-4 digits | the forward and backward maths on a T4 |

16-bit maths runs much faster on GPU *tensor cores* and halves memory traffic. Training doesn't need 7-digit
precision in every multiplication; it does need the range, because gradients can be tiny. **bf16** keeps fp32's range,
so nothing underflows. **fp16** has a small range, so tiny gradients round to zero; it needs a **GradScaler**, which
multiplies the loss by a large factor before the backward pass and divides it out afterwards.

The notebook picks bf16 when the GPU has real bf16 hardware (compute capability 8.0 or higher: L4, A100) and fp16 +
GradScaler otherwise. One trap it avoids: on a T4, PyTorch *reports* bf16 support, but emulates it several times
slower. Measured: the same 5-epoch run took **87 s on an L4 (bf16)** and **158 s on a T4 (fp16)**, with the same
final validation loss (3.839 vs 3.843).

**How busy was the GPU?** Training costs about 6 × parameters × tokens = 6 × 12.6M × 11.1M ≈ 8.4 × 10^14
floating-point operations. An L4 can do roughly 120 × 10^12 per second in bf16, so a perfectly busy L4 would need
about 7 seconds. The run took 87, including validation: a model this small is too small to keep a modern GPU busy.
Small models are limited by overhead, big ones by arithmetic.

---

## Step 8. Did it work? Validation, perplexity, overfitting

![The published training run](figures/10_loss_5ep.png)

- **Step 0:** random weights; the loss starts near 9.0 (random guessing over 8,192 tokens). The first logged
  value, the average over steps 1-50, is 7.8.
- **First 300 steps:** the loss collapses as the model learns the easy things: common tokens, spaces, line breaks,
  that `quod` is followed by a name.
- **Middle:** slower progress on spelling, grammar and rhyme.
- **Decay (grey):** a final drop from 4.04 to **3.84**, perplexity **46.5**.

**Why a validation set?** The train loss is measured on text the model is learning from; it can go down just because
the model memorises. The **validation loss** is measured on 230 blocks the model never trains on. If both fall
together, the model is learning patterns that generalise.

A caveat: the validation blocks are random 512-token slices of the same books. That measures "can it continue
*these* authors" well, but it is easier than text by an author it has never seen.

### Overfitting: what happens with 10 epochs

The same model was also trained for 10 epochs (`results/e10/`):

![Overfitting with 10 epochs](figures/11_overfitting.png)

The train loss keeps falling, to 2.32, and drops sharply at each epoch boundary: the model recognises blocks it has
already seen. The validation loss reaches its best (3.81) in epoch 7, then creeps back up to 3.91. That gap is
**overfitting**: memorising the training text instead of learning the language. So the published model is the
5-epoch run.

The root cause is data. A rough rule from the "Chinchilla" study (DeepMind, 2022) is that a model trains
compute-efficiently on about **20 tokens per parameter**: about 250M tokens for TinyChaucer. All surviving Middle
English text in these books is 2.35M, about 1% of that. So the model has to see the same text several times, and
after about 5-7 passes it starts memorising.

| Fix | Trade-off |
|---|---|
| Stop at the best validation point (early stopping) | Needs a saved checkpoint at that point; gains only 0.03 here. |
| A smaller model | Less able to memorise, but also less able to learn. |
| More dropout / weight decay | Slows memorising a bit; doesn't create new information. |
| **More text** | The real fix, but there is only so much Middle English. |
| **Start from a model that already knows English** | This is what **Path B** does: a 1.5B model pretrained on trillions of tokens, then taught Middle English. |

---

## Step 9. Generating text

Generation reuses the trained model in a loop: compute the probabilities for the next token, pick one, append it,
repeat (the animation at the top of this page). The interesting part is **how to pick**.

**Greedy decoding** always picks the most likely token. It sounds smart, but it quickly falls into loops ("of þe
grene chapel, & þe grene chapel...") and every run gives the same text.

**Sampling** rolls a weighted die: a token with 16% probability is picked 16% of the time. Three settings control
the die:

**Temperature** divides every logit by T before the softmax:

![Temperature changes the probabilities](figures/05_next_token.png)

*The same real logits at three temperatures. At 0.5 the favourite ` kyng` gets 82% (safe, repetitive). At 1.5 it
gets 3% and 91% of the chance spreads over thousands of unlikely tokens (creative, then nonsense).*

Real samples from the published model for the prompt `Take pork and seeþ it wel, and` (from `results/samples.json`):

| T | what TinyChaucer wrote |
|---|---|
| 0.5 | *cryge hem in gode broth. take a vessel of water and do þerto powdour fort and take it up with flour of gyngyn. cast þerinne powdour fort and salt...* |
| 0.8 | *drawe it in a clarlet. take þe blode of water and cast it forth; take an salt of hem. & powdour fort hool grece. grynde it...* |
| 1.1 | *drawe it in a litel folde it. drawe a prikke a quantite fortour of an aneys of brede on the sernde, bake hemselve yfilled...* |

All three "sound like" the 14th-century cookbook (`powdour fort` really is a medieval spice mix), but the recipes
make no sense. A 12.6M-parameter model learns style long before it learns meaning.

**Top-p (nucleus) sampling, 0.92:** sort tokens by probability and keep only the smallest set that adds up to 92%;
never pick from the long tail of junk. **Repetition penalty, 1.15:** make tokens already in the text a bit less
likely, against loops.

TinyChaucer's defaults (in the Ollama `Modelfile`) are **temperature 0.8, top-p 0.92, repetition penalty 1.15**: a
middle ground picked by reading samples, which is how these settings are usually chosen.

What the same prompt gives with ten different random seeds (temperature 0.8, no top-p, measured while making this
tutorial; each line starts after `Whan that Aprille with his shoures soote`):

| seed | continuation |
|---|---|
| 1 | *Of foules that the night by day or day, / Ne mighte nat swere in swich a tyde.* |
| 4 | *And that his flesh him calleth to his hond, / And seyde, 'lord, I abif thee so dere* |
| 5 | *This faire doghter, as welden in his ere, / And seyde, 'allas, allas, thou art noon leche* |
| 7 | *Clewirsed, beath his sone y-founde, / And he to mannes hond him kepte at his hond* |

Metre, rhyme-like line endings, `seyde` followed by a quotation: learned. Sense: not yet. Seed 7 even invents a word.
And note: the model does **not** recite Chaucer's real next line (*"The droghte of March hath perced to the
roote"*). Even one word earlier, after `...with his shoures`, the real next word ` soote` (whose first token is ` so`)
gets only 0.14%, the 105th most likely choice. With 2.35M tokens and 5 epochs, it learned the style rather than
memorising the text, which is what we wanted.

---

## Step 10. Shipping the model: safetensors, GGUF, Ollama

The trained model is 12.6M numbers plus the tokenizer. It's published in three forms:

| format | what it's for | why this one |
|---|---|---|
| **safetensors** (Hugging Face) | Python / PyTorch | Just the numbers. Older `.bin` files use Python's pickle, which can run code when loaded: a security risk. |
| **GGUF, f16** | llama.cpp, Ollama, LM Studio | One file with the weights, tokenizer and settings; runs on a laptop CPU. |
| **GGUF, q8_0** | the same, smaller | *Quantized*: each weight stored in 8 bits instead of 16. Half the size, nearly the same output. |

`scripts/check_gguf.py` compared Ollama's output to the original PyTorch model with **greedy** decoding
(`results/gguf_check.txt`). The tokenization matched on all 6 prompts. The generated text matched exactly on 4 of 6
in f16, and on 5 of 6 in q8_0. The differences appear many tokens in: tiny rounding differences between
implementations eventually flip a close call between two tokens, and from then on the text diverges. That is normal,
and it's why "the same model" can give slightly different text in different software.

Run it yourself:

```bash
ollama run zwfiles/tinychaucer "Whan that Aprille with his shoures soote"
```

TinyChaucer is a **base model**: it continues text; it does not chat or follow instructions. Turning a base model into
an assistant takes further training stages (continued pretraining, supervised fine-tuning, preference tuning), all
done in TinyChaucer's **Path B** ([tutorial](../tutorial_path_b/README.md), [guide](../guide_path_b.md), model
[zwfiles/tinychaucer-assistant-1.5b](https://huggingface.co/zwfiles/tinychaucer-assistant-1.5b)).

---

## Every choice at a glance

| step | TinyChaucer's choice | main alternative | why this choice |
|---|---|---|---|
| Data | 11 public-domain Middle English books, 7.9M chars | the guide's 6 books, or adding modern English | more real Middle English was the biggest win; modern text would dilute it |
| Cleaning | rule-based removal of line numbers and manuscript notes | raw text | keeps editors' notes out of the "language" |
| Tokenizer | byte-level BPE, 8,192 tokens, trained on the corpus | GPT-2's 50k tokenizer, characters, words | fits Middle English, never "unknown", small embedding table |
| Examples | packed 512-token blocks | one padded example per paragraph | 80% less wasted compute |
| Architecture | Llama-style decoder-only transformer | GPT-2-style | the modern standard; every part below is an improvement |
| Size | 6 layers × 384 wide, 12.6M params | bigger | data-limited: a bigger model would memorise faster |
| Position | RoPE | learned positions | no parameters, relative distance |
| Norm | pre-norm RMSNorm | post-norm LayerNorm | simpler and more stable |
| MLP | SwiGLU, 1,024 wide | GELU MLP, 1,536 wide | better quality at the same parameter count |
| Attention | 6 query heads, 2 KV heads (GQA) | 6 full heads | 9% fewer parameters, less memory, near-equal quality |
| Embeddings | tied input/output | separate | saves 3.15M parameters (25%) |
| Loss | next-token cross-entropy | | the standard; self-supervised, equals compression |
| Optimizer | AdamW, betas (0.9, 0.95), weight decay 0.1 | SGD, Adam | the standard for transformers |
| Gradient clipping | max norm 1.0 | none | insurance against rare huge steps |
| LR schedule | WSD: 10% warmup, 75% stable, 15% decay, peak 1e-3 | cosine | full speed most of the run; decay gave 4.04 to 3.84 |
| Batch | 16 × 512 = 8,192 tokens | | fits easily on any Colab GPU |
| Epochs | 5 (1,360 steps) | 10 | 10 overfits after epoch ~7 (measured) |
| Precision | bf16 (L4/A100), fp16 + GradScaler (T4) | fp32 | faster tensor-core maths, half the memory traffic; T4's bf16 is emulated |
| Sampling | temperature 0.8, top-p 0.92, repetition penalty 1.15 | greedy | greedy loops; these read best |
| Export | safetensors + GGUF (f16, q8_0) + Ollama | pickle `.bin` | safe loading; runs locally anywhere |

---

## Try it yourself

1. **Run the training.** Open [`tinychaucer.ipynb`](../../tinychaucer.ipynb) in Google Colab, choose a GPU runtime
   (*Runtime → Change runtime type*), and *Run all*. Training itself takes 1.5 minutes on an L4 and under 3 on a T4;
   installing packages and downloading the books add a few more.
2. **Experiments to try** (each takes minutes):
   - Set `EPOCHS = 10` and watch the validation loss turn around (step 8).
   - Set `MAX_LR = 1e-2`, then `1e-4`. Compare the loss curves with the gradient-descent animation (step 6).
   - Make the `wsd_lr_lambda` decay start immediately (cosine-like) and compare the final validation loss.
   - Change `vocab_size` to 2,048 or 32,000 and see how the parameter count and the loss change (step 2).
   - Remove the cleaning step and look for manuscript codes in the samples (step 1).
3. **Rebuild these figures** from the published model:
   ```bash
   pip install torch transformers matplotlib pillow
   python docs/tutorial/make_figures.py   # writes docs/tutorial/figures/ and figures/facts.json
   ```
   It downloads nothing: it reads `dist/tinychaucer-15m/` and `results/` from this repo, and the corpus from
   `path_b/data/` (the same books, cleaned the same way).

---

## Glossary

| term | meaning |
|---|---|
| **Activation function** | The bend after a neuron's weighted sum (ReLU, GELU, SiLU). Without it, layers collapse into one straight line. |
| **AdamW** | The optimizer: gradient descent with momentum, a per-weight step size, and decoupled weight decay. |
| **Attention** | The layer where each token gathers information from earlier tokens, via Query·Key scores and a weighted sum of Values. |
| **Attention head** | One independent attention computation; TinyChaucer has 6 per layer, 36 in total. |
| **Backpropagation** | Computing every parameter's gradient in one backward pass with the chain rule. |
| **Base model** | A model trained only to continue text (like TinyChaucer), not to chat. |
| **Batch** | The examples processed together in one step (16 blocks of 512 tokens). |
| **bf16 / fp16 / fp32** | Ways of storing numbers in 16 or 32 bits; mixed precision does the heavy maths in 16. |
| **Causal mask** | Hides future tokens so the model can't see the answer it is predicting. |
| **Context length** | How many tokens the model reads at once (512). |
| **Corpus** | The training text. |
| **Cross-entropy** | The loss: -ln(probability given to the right next token), averaged. |
| **Embedding** | The vector of numbers (384 here) that represents a token. |
| **Epoch** | One full pass over the training data. |
| **GGUF** | A single-file model format for llama.cpp and Ollama. |
| **Gradient** | For each weight, which direction and how strongly the loss changes when it changes. |
| **Gradient clipping** | Shrinking a gradient that is too long (over 1.0 here). |
| **GQA** | Grouped-Query Attention: several query heads share one key/value head. |
| **Learning rate** | The size of each update step. Too small crawls, too big explodes. |
| **Logit** | The raw score for one vocabulary token before softmax. |
| **Loss** | One number for how wrong the model's predictions are. Training minimises it. |
| **MLP / feed-forward** | The per-token neuron layer in each block (384 → 1,024 → 384 with SwiGLU). |
| **Neuron** | Weighted sum of inputs, then an activation function. |
| **Overfitting** | Memorising the training text: train loss falls while validation loss rises. |
| **Packing** | Joining all text into one stream and cutting fixed-length blocks, instead of padding. |
| **Parameter / weight** | One of the adjustable numbers in the model (12,587,904 here). |
| **Perplexity** | e^loss: "as unsure as choosing among this many equal options". |
| **Quantization** | Storing weights in fewer bits (q8_0 = 8 bits) to make the model smaller. |
| **Residual connection** | Adding a layer's output to its input, so information and gradients flow past it. |
| **RMSNorm** | Rescales each token's vector to a standard size before each sub-layer. |
| **RoPE** | Rotary position embedding: rotates Query and Key by position so attention knows token distance. |
| **Softmax** | Turns logits into probabilities: e^logit, divided by the total. |
| **Step** | One forward pass, backward pass and parameter update. |
| **SwiGLU** | A gated MLP: SiLU(gate) × up, then down. |
| **Temperature** | Divides logits before sampling: low = safe, high = adventurous. |
| **Tied embeddings** | Using the same table for input embeddings and output scores. |
| **Token / tokenizer** | A piece of text with an ID / the tool that cuts text into tokens. |
| **Top-p** | Sample only from the most likely tokens that together reach probability p. |
| **Transformer block** | Attention + MLP, each with RMSNorm and a residual connection. TinyChaucer stacks 6. |
| **Validation set** | Held-out data, never trained on, used to check that learning generalises. |
| **Warmup / WSD** | Ramping the learning rate up at the start / the Warmup-Stable-Decay schedule. |
| **Weight decay** | Shrinking all weights slightly every step, to keep them small. |
