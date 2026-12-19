"""Copies the tutorial into dist/hf/tutorial/ for the Hugging Face model repo (zwfiles/tinychaucer-15m).

The Hub may not render Mermaid, so each ```mermaid block becomes its pre-rendered image
(figures/diagram_N.png, rendered from the same blocks). Links to files that exist only in this
repository are pointed at their public equivalents.

    python docs/tutorial/build_hf.py
    hf upload zwfiles/tinychaucer-15m dist/hf/tutorial tutorial
"""
import re
import shutil
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "dist" / "hf" / "tutorial"

text = (HERE / "README.md").read_text(encoding="utf-8")
blocks = re.findall(r"```mermaid\n.*?```", text, re.S)
for i, block in enumerate(blocks, 1):
    # rendered at 2x for sharpness, so show at half the pixel width
    width = Image.open(HERE / "figures" / f"diagram_{i}.png").width // 2
    text = text.replace(block, f'<img src="figures/diagram_{i}.png" alt="diagram {i}" width="{width}">', 1)

LINKS = {
    "([tutorial](../tutorial_path_b/README.md), [guide](../guide_path_b.md), model\n":
        "([tutorial](https://github.com/lingofun/tinychaucer/blob/main/docs/tutorial_path_b/README.md), model\n",
    "](../../tinychaucer.ipynb)": "](../tinychaucer.ipynb)",
}
for a, b in LINKS.items():
    assert a in text, a
    text = text.replace(a, b)

rebuild = re.search(r"3\. \*\*Rebuild these figures\*\*.*?(?=\n---\n)", text, re.S)
text = text.replace(rebuild.group(0), (
    "3. **Rebuild these figures.** [`make_figures.py`](make_figures.py) recomputes every figure and number from the\n"
    "   checkpoint, the training logs and the cleaned corpus. It runs in the layout of the training repository,\n"
    "   [github.com/lingofun/tinychaucer](https://github.com/lingofun/tinychaucer) (`docs/tutorial/`).\n"))
assert "```mermaid" not in text

if OUT.exists():
    shutil.rmtree(OUT)
(OUT / "figures").mkdir(parents=True)
(OUT / "README.md").write_text(text, encoding="utf-8")
shutil.copy(HERE / "make_figures.py", OUT / "make_figures.py")
for f in (HERE / "figures").iterdir():
    shutil.copy(f, OUT / "figures" / f.name)
print(f"wrote {OUT} ({len(blocks)} diagrams as images)")
