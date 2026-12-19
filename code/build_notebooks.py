"""Build notebooks/chNN.ipynb from code/chNN.py (Chapters 1 to 9) and execute them.

Each notebook mirrors its script: the docstring becomes the first markdown cell, and every block that starts
with a '# ----' section marker becomes one code cell headed by a markdown cell with the section title.
Usage: python code/build_notebooks.py 1 2 3 4 5 6 7 8 9
"""
import os
import re
import sys
import time
import nbformat
from nbclient import NotebookClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT_LINE = 'ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))'
NB_ROOT = ("ROOT = os.path.abspath('..') if os.path.basename(os.getcwd()) == 'notebooks' else os.getcwd()")


def build(n):
    src = open(os.path.join(ROOT, "code", f"ch{n:02d}.py")).read()
    doc = re.match(r'"""(.*?)"""', src, re.S)
    body = src[doc.end():].lstrip("\n").replace(ROOT_LINE, NB_ROOT)
    nb = nbformat.v4.new_notebook()
    title, *rest = doc.group(1).strip().splitlines()
    nb.cells.append(nbformat.v4.new_markdown_cell(
        f"# {title}\n" + "\n".join(rest) + f"\n\nThis notebook runs `code/ch{n:02d}.py` section by section. "
        "Run `python code/get_data.py` once first (weather). CPU only."))
    blocks = re.split(r"\n(?=# -{10,})", body)
    for b in blocks:
        b = b.strip("\n")
        if not b:
            continue
        m = re.match(r"# -{10,}\s*(.*)", b)
        if m:
            nb.cells.append(nbformat.v4.new_markdown_cell(f"## {m.group(1).strip()}"))
            b = b[m.end():].lstrip("\n")
        if b.strip():
            nb.cells.append(nbformat.v4.new_code_cell(b))
    path = os.path.join(ROOT, "notebooks", f"ch{n:02d}.ipynb")
    t = time.time()
    NotebookClient(nb, timeout=1800, kernel_name="python3",
                   resources={"metadata": {"path": os.path.join(ROOT, "notebooks")}}).execute()
    nbformat.write(nb, path)
    # the printed numbers, as code/out/chNN_output.txt (the text cites these files)
    out = "".join("".join(o.get("text", "")) for c in nb.cells if c.cell_type == "code"
                  for o in c.get("outputs", []) if o.get("output_type") == "stream" and o.get("name") == "stdout")
    os.makedirs(os.path.join(ROOT, "code", "out"), exist_ok=True)
    open(os.path.join(ROOT, "code", "out", f"ch{n:02d}_output.txt"), "w").write(out)
    print(f"{path}: {len(nb.cells)} cells, executed in {time.time() - t:.0f} s")


if __name__ == "__main__":
    for a in sys.argv[1:]:
        build(int(a))
        sys.stdout.flush()
