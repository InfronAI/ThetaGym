"""Stage a self-contained Space using the exact source from this checkout."""

from pathlib import Path
import shutil
import sys

base = Path(__file__).resolve().parent
project = base.parents[1]
target = Path(sys.argv[1]).resolve()
target.mkdir(parents=True, exist_ok=False)
for pattern in (
    "*.py",
    "*.md",
    "*.toml",
    "*.yaml",
    "server/*.py",
    "server/Dockerfile",
    "validation/*.json",
):
    for src in base.glob(pattern):
        if src.name == "prepare.py":
            continue
        out = target / src.relative_to(base)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out)
for pattern in ("*.py", "diagnose/*.py", "data/*.json", "diagnose/data/*.json"):
    for src in (project / "src/thetagym").glob(pattern):
        out = target / src.relative_to(project / "src")
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out)
shutil.copyfile(target / "server/Dockerfile", target / "Dockerfile")
shutil.copyfile(project / "LICENSE", target / "LICENSE")
