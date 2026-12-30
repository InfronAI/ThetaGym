"""Catch untranslated text in tracked sources and a missing README diagram."""

from html import unescape
from pathlib import Path
import re
import subprocess
import sys
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
HAN = re.compile(r"[\U00003400-\U00009fff\U0000f900-\U0000faff\U00020000-\U000323af]")
ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")


def main():
    files = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    paths = set(files.decode("utf-8").split("\0")) - {""}
    errors = []
    for name in sorted(paths):
        data = (ROOT / name).read_bytes()
        if b"\0" in data:
            continue
        text = unescape(data.decode("utf-8"))
        text = ESCAPE.sub(lambda m: chr(int(m[1], 16)), text)
        match = HAN.search(text)
        if match:
            line = text.count("\n", 0, match.start()) + 1
            errors.append(f"{name}:{line} Translate the release text into English.")

    diagram = "docs/principle.svg"
    if diagram not in paths:
        errors.append("The concept diagram is missing.")
    else:
        ElementTree.parse(ROOT / diagram)

    # GitHub proxies external images. Relative image sources redirect to the raw host.
    image = re.compile(
        r"!\[[^\]]+\]\(https://cdn\.jsdelivr\.net/gh/InfronAI/ThetaGym"
        r"@v[0-9]+\.[0-9]+\.[0-9]+/docs/principle\.svg\)"
    )
    for name in ("README.md", "integrations/openenv/README.md", "integrations/prime/README.md"):
        if name not in paths or not image.search((ROOT / name).read_text(encoding="utf-8")):
            errors.append(f"{name} needs a versioned concept diagram with descriptive alt text.")
    if errors:
        sys.exit("\n".join(errors))
    print(f"Checked {len(paths)} tracked files and the README diagram.")


if __name__ == "__main__":
    main()
