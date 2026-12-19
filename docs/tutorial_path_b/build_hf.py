"""Copies the Path B tutorial into dist/hf_assistant/tutorial/ for zwfiles/tinychaucer-assistant-1.5b.

The Hub may not render Mermaid, so each ```mermaid block becomes its pre-rendered image (figures/diagram_N.png,
rendered at 2x from the same blocks). Links to other files of this repository point at GitHub.

    python docs/tutorial_path_b/build_hf.py
    hf upload zwfiles/tinychaucer-assistant-1.5b dist/hf_assistant/tutorial tutorial
"""
import re
import shutil
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "dist" / "hf_assistant" / "tutorial"
GH = "https://github.com/lingofun/tinychaucer/blob/main"

text = (HERE / "README.md").read_text(encoding="utf-8")
blocks = re.findall(r"```mermaid\n.*?```", text, re.S)
for i, block in enumerate(blocks, 1):
    width = Image.open(HERE / "figures" / f"diagram_{i}.png").width // 2  # rendered at 2x
    text = text.replace(block, f'<img src="figures/diagram_{i}.png" alt="diagram {i}" width="{width}">', 1)
text = text.replace("](../tutorial/README.md", f"]({GH}/docs/tutorial/README.md")
text = text.replace("](../../path_b/", f"]({GH}/path_b/")
assert "```mermaid" not in text and "](../" not in text

if OUT.exists():
    shutil.rmtree(OUT)
(OUT / "figures").mkdir(parents=True)
(OUT / "README.md").write_text(text, encoding="utf-8")
for f in ("make_figures.py", "thinking_test.py"):
    shutil.copy(HERE / f, OUT / f)
for f in (HERE / "figures").iterdir():
    shutil.copy(f, OUT / "figures" / f.name)
print(f"wrote {OUT} ({len(blocks)} diagrams as images)")
