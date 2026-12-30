"""Check the text in the notebooks for Markdown that the documentation cannot show.

JupyterLab shows all of these, but Sphinx leaves raw markup on the page and does not warn:

- code or math inside bold or italic text, like **use `x`** or *when $x=1$*
- code or math in the text of a link, like [`x`](https://example.com)
- bold text that is never closed
- math with a space inside a dollar sign, like $x $
- directives that only work in RST files, like ".. note::"

Only the standard library is used, so no environment is needed to run this.
This file is identical in every repo and comes from the repo-baseline skill.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# blocks that are shown as they are, and displayed equations
BLOCKS = re.compile(r"^ {0,3}(```|~~~).*?^ {0,3}\1[^\n]*$|\$\$.*?\$\$|\\begin\{(\w+\*?)\}.*?\\end\{\2\}", re.S | re.M)
# code, or math as pandoc defines it: no spaces inside the dollar signs and no digit afterward
INLINE = re.compile(r"(?<!`)(`+)(?!`).+?(?<!`)\1(?!`)|(?<!\\)\$(?=[^\s$])[^$]*?(?<=[^\s\\])\$(?!\d)", re.S)
LINK_TEXT = re.compile(r"(?<!!)\[[^\[\]]*\x01[^\[\]]*\]\(")
LINKS = re.compile(r"\]\([^)\s]*\)|<[^>\n]+>|https?://\S+")
BOLD = re.compile(
    r"(?<![*\\])\*\*(?=[^\s*])(.+?)(?<=[^\s*])\*\*(?!\*)|(?<![\w\\])__(?=[^\s_])(.+?)(?<=[^\s_])__(?!\w)", re.S
)
ITALIC = re.compile(
    r"(?<![*\\])\*(?=[^\s*])([^*]+?)(?<=[^\s*])\*(?!\*)|(?<![\w\\])_(?=[^\s_])([^_]+?)(?<=[^\s_])_(?!\w)", re.S
)
SPACED_MATH = re.compile(r"(?<!\\)\$(?=\S)([^$\n]*?)\s\$|(?<!\\)\$\s([^$\n]*?)\S\$")
DIRECTIVE = re.compile(r"^\.\. [\w-]+::", re.M)
HIDDEN = "\x01"


def blank(match: re.Match[str]) -> str:
    """Return spaces with the same length and lines, so that positions do not change."""
    return re.sub(r"[^\n]", " ", match[0])


def hide(match: re.Match[str]) -> str:
    """Return a mark for each character of some code or math."""
    return HIDDEN * len(match[0])


def is_math(text: str) -> bool:
    """Return True for text between dollar signs that is probably math, and not two prices."""
    return "\\" in text or len(text.split()) == 1


def find_problems(text: str) -> Iterator[tuple[str, str]]:
    """Yield the reason and the text for everything in a cell that would not be shown properly."""
    text = BLOCKS.sub(blank, text)
    for match in DIRECTIVE.finditer(text):
        yield "RST directive", match[0]

    # emphasis cannot continue in another paragraph, heading, or list item
    for part in re.split(r"(\n\s*\n|\n(?= *(?:[-*+]|\d+[.)]|#+) ))", text):
        masked = INLINE.sub(hide, part)
        for match in LINK_TEXT.finditer(masked):
            yield "code or math in a link", part[match.start() : match.end() - 1]
        masked = LINKS.sub(lambda link: "." * len(link[0]), masked)
        for match in SPACED_MATH.finditer(masked):
            if is_math(match[1] or match[2] or ""):
                yield "space inside $", part[match.start() : match.end()]
        for match in BOLD.finditer(masked):
            if HIDDEN in match[0]:
                yield "code or math in bold", part[match.start() : match.end()]
        masked = BOLD.sub(blank, masked)
        for match in ITALIC.finditer(masked):
            if HIDDEN in match[0]:
                yield "code or math in italics", part[match.start() : match.end()]
        for match in re.finditer(r"(?<![*\\\s])\*\*(?=\s|$)|(?<![*\\\w])\*\*(?=[^\s*])", masked):
            yield "** without a partner", part[max(0, match.start() - 30) : match.end() + 30]


def notebooks() -> list[Path]:
    """Return the notebooks that git knows about."""
    command = ["git", "ls-files", "-z", "*.ipynb"]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True)
    return [ROOT / name for name in result.stdout.split("\0") if name and (ROOT / name).exists()]


def main() -> int:
    """Print every problem and return the exit status."""
    count = 0
    for path in notebooks():
        for number, cell in enumerate(json.loads(path.read_text(encoding="utf-8"))["cells"], 1):
            if cell["cell_type"] != "markdown":
                continue
            for reason, text in find_problems("".join(cell["source"])):
                count += 1
                print(f"{path.relative_to(ROOT).as_posix()}, cell {number}: {reason}: {' '.join(text.split())[:100]}")
    if count:
        print(f"❌ {count} place(s) where the documentation would show raw markup")
        return 1
    print("✅ the text in the notebooks can be shown in the documentation")
    return 0


if __name__ == "__main__":
    sys.exit(main())
