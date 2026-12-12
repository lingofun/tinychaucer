"""Filter the Gemini-written items and split them into SFT, DPO and evaluation sets.

An item is kept only if its Middle English is Middle English by the corpus's own measure: most of its words must occur
in the cleaned Path A corpus (Chaucer, Gower, Langland, Gawain, Malory, The Forme of Cury), and none may be on the list
of modern words. Items are split by question so that no evaluation question is ever trained on.

Usage: python path_b/filter_data.py <me_qa_raw.jsonl> <out dir> [corpus.txt]
"""
import collections, json, random, re, sys, urllib.request
from pathlib import Path

RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2])
CORPUS = Path(sys.argv[3]) if len(sys.argv) > 3 else OUT / "middle_english_corpus.txt"
OUT.mkdir(parents=True, exist_ok=True)
SYSTEM = "Thou art a wise clerk of fourteenth-century Engelond. Answere alle questiouns in trewe Middel Englissh prose."

WORD = re.compile(r"[a-zþȝæð]+(?:-[a-zþȝæð]+)*", re.I)
# Things nobody in England knew about 1390; any of them in a "Middle English" answer means the item is dropped.
MODERN = set("""
computer phone smartphone internet email online website app apps electricity electric battery plastic car cars truck
tractor engine diesel petrol gasoline fridge refrigerator freezer microwave oven-mitt supermarket shop-online vitamin
vitamins calorie calories protein carbohydrate bacteria virus germs germ antibiotic antibiotics vaccine vaccination
celsius fahrenheit kilogram kilograms kilometre kilometres kilometer meter metre metres centimetre centimetres gram
grams litre litres liter percent minute-hand radio television tv camera photo photograph telephone train railway
airplane aeroplane plane bicycle potato potatoes tomato tomatoes tobacco coffee chocolate maize turkey america
american printer printing newspaper okay ok gps satellite usda thermometer weather-app hashtag
""".split())


def ensure_corpus():
    if CORPUS.exists():
        return CORPUS.read_text(encoding="utf-8")
    # Same books and cleaning as the Path A notebook.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from me_corpus import build_corpus
    text = build_corpus()
    CORPUS.write_text(text, encoding="utf-8")
    return text


def words(s):
    return [w.lower() for w in WORD.findall(s)]


corpus_counts = collections.Counter(words(ensure_corpus()))
ME_VOCAB = {w for w, c in corpus_counts.items() if c >= 2}
print(f"Middle English vocabulary from the corpus: {len(ME_VOCAB):,} word types")


def me_share(s):
    ws = words(s)
    return sum(w in ME_VOCAB for w in ws) / max(1, len(ws)), ws


def modern_hits(ws):
    return sorted({w for w in ws if w in MODERN})


items, reasons = [], collections.Counter()
seen = set()
for line in RAW.open(encoding="utf-8"):
    it = json.loads(line)
    key = re.sub(r"\W+", " ", it["question_modern"].lower()).strip()
    if key in seen:
        reasons["duplicate question"] += 1
        continue
    share_a, wa = me_share(it["answer_me"])
    share_q, wq = me_share(it["question_me"])
    share_mod, _ = me_share(it["answer_modern"])
    if not 15 <= len(wa) <= 140:
        reasons["answer length"] += 1; continue
    if modern_hits(wa) or modern_hits(wq):
        reasons["modern word in Middle English"] += 1; continue
    if share_a < 0.80:
        reasons["answer under 80% corpus words"] += 1; continue
    if share_q < 0.70:
        reasons["question under 70% corpus words"] += 1; continue
    if share_mod >= share_a:
        reasons["modern answer not more modern"] += 1; continue
    seen.add(key)
    it["me_share"] = round(share_a, 3)
    items.append(it)

print(f"kept {len(items)} of {len(items) + sum(reasons.values())}; dropped: {dict(reasons)}")
random.seed(7)
random.shuffle(items)
n = len(items)
n_eval, n_dpo = max(40, int(0.05 * n)), int(0.25 * n)
eval_items, dpo_items, sft_items = items[:n_eval], items[n_eval : n_eval + n_dpo], items[n_eval + n_dpo :]


def ask(it, i):
    # Half the questions in Middle English, half in modern English: the assistant must understand both.
    return it["question_me"] if i % 2 == 0 else it["question_modern"]


def msgs(q):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]


def dump(name, rows):
    with (OUT / name).open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name}: {len(rows)}")


dump("sft_train.jsonl", [{"prompt": msgs(ask(it, i)), "completion": [{"role": "assistant", "content": it["answer_me"]}],
                          "topic": it["topic"]} for i, it in enumerate(sft_items)])
dump("dpo_train.jsonl", [{"prompt": msgs(ask(it, i)), "chosen": [{"role": "assistant", "content": it["answer_me"]}],
                          "rejected": [{"role": "assistant", "content": it["answer_modern"] if i % 2 else it["answer_anachronistic"]}],
                          "rejected_kind": "modern" if i % 2 else "anachronistic", "topic": it["topic"]} for i, it in enumerate(dpo_items)])
dump("eval.jsonl", [{"question": ask(it, i), "question_lang": "me" if i % 2 == 0 else "modern", "reference": it["answer_me"],
                     "answer_modern": it["answer_modern"], "answer_anachronistic": it["answer_anachronistic"], "topic": it["topic"]}
                    for i, it in enumerate(eval_items)])
# Modern English as the same generator writes it: every word of the modern questions and answers. A word in the corpus
# but not in here (whan, nat, swich, eek, thou) is a Middle English marker.
modern_vocab = {w for it in items for k in ("question_modern", "answer_modern") for w in words(it[k])}
print(f"modern vocabulary from the modern answers: {len(modern_vocab):,} word types; "
      f"Middle English markers: {len(ME_VOCAB - modern_vocab):,}")
json.dump({"me_vocab": sorted(ME_VOCAB), "modern": sorted(MODERN), "modern_vocab": sorted(modern_vocab)}, (OUT / "vocab.json").open("w", encoding="utf-8"), ensure_ascii=False)
