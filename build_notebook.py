"""notebook_src.py (percent format) -> tinychaucer.ipynb; --script writes a plain .py for local runs (no ! lines)."""
import json, re, sys
src = open("notebook_src.py", encoding="utf-8").read()
cells = []
for chunk in re.split(r"^# %%", src, flags=re.M)[1:]:
    head, _, body = chunk.partition("\n")
    body = body.strip("\n")
    if head.strip() == "[markdown]":
        text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.split("\n"))
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})
    else:
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": body.splitlines(True)})
if "--script" in sys.argv:
    code = "\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    code = "\n".join(l for l in code.split("\n") if not l.startswith("!")).replace("plt.show()", "")
    open(sys.argv[-1], "w", encoding="utf-8").write(code)
else:
    nb = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
          "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}}
    json.dump(nb, open("tinychaucer.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(len(cells), "cells")
