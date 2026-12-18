"""Small helpers shared by the scripts."""
from pathlib import Path


def write_block(report_path, name, markdown):
    """Put markdown between <!-- name:start --> and <!-- name:end --> in a report file.

    Only the text between the two markers is replaced, so anything you write
    around them stays. If the markers are not in the file yet, the block is
    added at the end (and the file is created if it does not exist).
    """
    start = f"<!-- {name}:start -->"
    end = f"<!-- {name}:end -->"
    block = start + "\n" + markdown + "\n" + end

    path = Path(report_path)
    if path.exists():
        text = path.read_text(encoding="utf-8")
    else:
        text = ""

    if start in text and end in text:
        before = text.split(start)[0]
        after = text.split(end)[1]
        text = before + block + after
    else:
        text = text + "\n\n" + block + "\n"

    path.write_text(text, encoding="utf-8", newline="\n")