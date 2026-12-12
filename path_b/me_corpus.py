"""The Path A corpus: the same 11 Gutenberg books and the same line-level cleaning as the Path A notebook."""
import os, re, urllib.request

BOOKS = {
    # The guide's six
    "canterbury_tales": 22120,   # Chaucer's Works vol 4 (Skeat)
    "morte_darthur_1": 1251,     # Malory, modern spelling
    "morte_darthur_2": 1252,
    "sir_gawain": 14568,
    "forme_of_cury": 8102,
    "piers_plowman_1": 43660,
    # Added: more real Middle English
    "chaucer_vol1_romaunt_minor_poems": 43089,
    "chaucer_vol2_boece_troilus": 44833,
    "chaucer_vol3_fame_legend_astrolabe": 45027,
    "gower_confessio_amantis": 266,
    "piers_plowman_2": 43661,
}

def strip_gutenberg_boilerplate(text: str) -> str:
    start = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text)
    end = re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text)
    return text[start.end() if start else 0 : end.start() if end else len(text)]

# Manuscript sigla and editorial abbreviations that mark a textual-variant note, e.g. "Cp. Ed. which that; Cm. om."
APPARATUS = re.compile(
    r"(?<![A-Za-z])(om|MSS?|Th|Cp|Cm|Cl|Hl|Hn|Ed|Ln|Pt|Gg|Ff|Tn|Bo|Sl|Ar|Harl|Corp|Petw|Lansd|Camb|Ellesm|Hengw|Addit|Fairf|Bodl|Tanner|Selden)\.\s"
)
TRAILING_LINE_NO = re.compile(r"\s{2,}\(?\d{1,5}\)?(\s+\(?\d{1,5}\)?)?\s*$")

def clean_lines(text: str) -> str:
    out = []
    for line in text.replace("\r", "").split("\n"):
        s = TRAILING_LINE_NO.sub("", line.rstrip())
        s = re.sub(r"\[\d+\]|\[[A-Z]\]", "", s).replace("_", "").strip()
        if s:
            digits = sum(c.isdigit() for c in s)
            if digits / len(s) > 0.05 or s.isdigit():
                continue  # collation notes, indexes, page refs
            if APPARATUS.search(s) or s.startswith(("[Footnote", "[Illustration", "[Transcriber")):
                continue
        out.append(s)
    cleaned = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def load_docs(raw_dir="data/raw"):
    """[(name, cleaned text)] for every book, downloading what is missing."""
    os.makedirs(raw_dir, exist_ok=True)
    docs = []
    for name, gid in BOOKS.items():
        path = os.path.join(raw_dir, f"{name}.txt")
        if not os.path.exists(path):
            urllib.request.urlretrieve(f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt", path)
        with open(path, encoding="utf-8", errors="ignore") as f:
            docs.append((name, clean_lines(strip_gutenberg_boilerplate(f.read()))))
    return docs


def build_corpus(raw_dir="data/raw"):
    return "\n\n".join(text for _, text in load_docs(raw_dir))
