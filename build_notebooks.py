"""Transformation des sources pédagogiques et exécution avec capture des figures."""
import argparse
import base64
import contextlib
import io
import os
from pathlib import Path
import traceback
import nbformat as nb

ROOT = Path(__file__).resolve().parent


def build(path):
    cells, lines, kind = [], [], "markdown"
    def flush():
        source = "\n".join(lines).strip()
        if not source:
            return
        if kind == "markdown":
            source = "\n".join(line[2:] if line.startswith("# ") else line[1:] if line.startswith("#") else line for line in lines).strip()
        cells.append(nb.v4.new_markdown_cell(source) if kind == "markdown" else nb.v4.new_code_cell(source))
    for line in path.read_text(encoding="utf8").splitlines():
        if line.startswith("# %%"):
            flush()
            lines = []
            kind = "markdown" if "[markdown]" in line else "code"
        else:
            lines.append(line)
    flush()
    return nb.v4.new_notebook(cells=cells, metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}})


def execute(book, dest):
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib.pyplot as plt
    context = {"__name__": "__main__"}
    count = 0
    for i, cell in enumerate(book.cells):
        if cell.cell_type != "code":
            continue
        count += 1
        outputs, stream = [], io.StringIO()
        def flush():
            text = stream.getvalue()
            if text:
                outputs.append(nb.v4.new_output("stream", name="stdout", text=text))
                stream.seek(0)
                stream.truncate(0)
        def show(*args, **kwargs):
            flush()
            for n in plt.get_fignums():
                fig = plt.figure(n)
                buf = io.BytesIO()
                fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
                outputs.append(nb.v4.new_output("display_data", data={"image/png":base64.b64encode(buf.getvalue()).decode()}, metadata={}))
                plt.close(fig)
        plt.show = show
        print(dest.name, count, cell.source.splitlines()[0], flush=True)
        try:
            with contextlib.redirect_stdout(stream):
                exec(compile(cell.source, str(dest), "exec"), context)
                show()
        except Exception:
            traceback.print_exc()
            raise
        flush()
        cell.outputs = outputs
        cell.execution_count = count
        nb.write(book, dest)
    nb.validate(book)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", nargs="+")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    for name in args.source:
        src = ROOT/name
        dest = ROOT/(src.stem+".ipynb")
        book = build(src)
        if args.execute:
            execute(book, dest)
        else:
            nb.write(book, dest)
