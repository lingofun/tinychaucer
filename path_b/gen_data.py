"""Synthetic Middle English Q&A for Path B (SFT + DPO), written by Gemini through Colab's built-in `google.colab.ai`.

Runs in a Colab notebook opened in the browser (Colab only hands the model-proxy key to the UI). Each call asks for
10 items on one topic; every item carries a Middle English answer (SFT target, DPO "chosen") and two answers to reject
in DPO: one in plain modern English, and one in mock-archaic English full of anachronisms. Filtering for modern
words happens afterwards, in path_b/filter_data.py.
Writes /content/me_qa_raw.jsonl.
"""
import json, os, random, re, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from google.colab import ai

MODEL = os.environ.get("GEN_MODEL", "google/gemini-3.8-flash")
CALLS = int(os.environ.get("GEN_CALLS", 220))
OUT = "/content/me_qa_raw.jsonl"

TOPICS = [
    "ploughing, sowing and harvest", "keeping sheep, cattle and swine", "the kitchen: pottages, roasts and sauces",
    "baking and brewing ale", "preserving food for winter", "herbs, simples and remedies for common ailments",
    "the weather and the seasons", "travel by road, inns and robbers", "pilgrimage to Canterbury and to shrines",
    "sea voyages and merchants' ships", "the craft guilds and apprentices", "the market, coins and fair trading",
    "weaving, dyeing and the wool trade", "the smith, the carpenter and the mason", "horses: riding, buying and care",
    "hunting and hawking", "chivalry, tournaments and the duties of a knight", "the manor, the lord and the reeve",
    "rents, tithes and the law of the land", "the parish church, prayer and the sacraments",
    "the seven deadly sins and the virtues", "marriage, households and raising children", "courtesy and table manners",
    "learning: grammar, the clerks and the universities", "the stars, the astrolabe and telling the time",
    "the plague and keeping healthy", "clothing, cloth and fashion", "music, minstrels and dancing",
    "storytelling, romances and old tales of Arthur", "London: its bridge, streets and trades",
    "friendship, counsel and wise sayings", "money troubles, debts and lending",
    "gardens, orchards and bees", "fishing in rivers and ponds", "fire, candles and keeping warm",
    "games and pastimes", "letters, messengers and news", "war, archery and the defence of a town",
    "the monastery and the friars", "old age, death and the making of a will",
]

ANCHORS = """Real Middle English prose to imitate (Chaucer, about 1390; The Forme of Cury, about 1390):
1. "Upon a day bifel, that he for his desport is went in-to the feeldes him to pleye. His wyf and eek his doghter hath he left inwith his hous, of which the dores weren fast y-shette."
2. "Our swete lord god of hevene, that no man wole perisse, but wole that we comen alle to the knoweleche of him, and to the blisful lyf that is perdurable, amonesteth us by the prophete Ieremie."
3. "Take Pork and seeþ it wel. hewe it smale. cast it in a panne. breke ayrenn and do þerto and swyng it wel togyder. do þerto Cowe mylke and Safroun and boile it togyder. salt it & messe it forth."
4. "Take thyne apples whan they been drye and withoute blemish. Leye hem upon clene straw in a coold, drye cellar, so that noon toucheth another."
"""

PROMPT = """You write training data for a small language model that answers ONLY in authentic late-14th-century Middle English (London dialect, the English of Chaucer's prose and of The Forme of Cury).

{anchors}
Rules for every Middle English text:
- Real Middle English forms and spellings: whan, thanne, nat, nought, swich, ech, ech oon, hem, hir, hire, ye/yow, thou/thee/thy, the verb endings -eth/-en, y- past participles (y-ronne, y-bake), quod, eek, ful, ynogh, wol/wolde, sholde, mowe, ther, wher, thurgh, ageyns, been, hath, han.
- Only things a person in England about 1390 knew. No modern ideas, inventions, units, places, science or words.
- Practical and specific, 2 to 5 sentences, like a wise clerk advising a neighbour. Vary the openings; do not start every answer the same way.

Write {n} varied question-and-answer items about: {topic}.
For each item give:
- "question_me": the question as a 14th-century person would ask it, in Middle English.
- "question_modern": the same question in plain modern English, as a modern reader would type it.
- "answer_me": the answer in Middle English, following the rules above.
- "answer_modern": a correct, helpful answer in plain modern English with modern knowledge (it will be shown as the WRONG style).
- "answer_anachronistic": an answer in fake "olde" English ("ye olde", "thee" sprinkled on modern grammar) that slips in modern things (e.g. a fridge, a phone, kilograms, vitamins, a supermarket); also WRONG.

Return ONLY a JSON array of {n} objects with exactly those five keys. No commentary, no markdown fence."""


def parse(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start, end = text.find("["), text.rfind("]")
    items = json.loads(text[start : end + 1])
    keys = {"question_me", "question_modern", "answer_me", "answer_modern", "answer_anachronistic"}
    return [it for it in items if isinstance(it, dict) and keys <= set(it) and all(isinstance(it[k], str) and it[k].strip() for k in keys)]


def one_call(i):
    topic = TOPICS[i % len(TOPICS)]
    prompt = PROMPT.format(anchors=ANCHORS, n=10, topic=topic)
    for attempt in range(4):
        try:
            items = parse(ai.generate_text(prompt, model_name=MODEL))
            return [{"topic": topic, "call": i, **it} for it in items]
        except Exception as e:
            err = str(e)[:120]
            time.sleep(5 * (attempt + 1))
    print(f"call {i} failed: {err}", flush=True)
    return []


done = set()
if os.path.exists(OUT):
    for line in open(OUT, encoding="utf-8"):
        done.add(json.loads(line)["call"])
todo = [i for i in range(CALLS) if i not in done]
print(f"{len(done)} calls already done, {len(todo)} to go, model {MODEL}", flush=True)
t0, n_items = time.time(), 0
with ThreadPoolExecutor(max_workers=int(os.environ.get("GEN_WORKERS", 8))) as pool, open(OUT, "a", encoding="utf-8") as f:
    futures = [pool.submit(one_call, i) for i in todo]
    for k, fut in enumerate(as_completed(futures), 1):
        for it in fut.result():
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
            n_items += 1
        f.flush()
        if k % 10 == 0 or k == len(todo):
            print(f"GEN {k}/{len(todo)} calls, {n_items} items, {time.time() - t0:.0f}s", flush=True)
print("GEN DONE", n_items, "items", flush=True)
