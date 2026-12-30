"""Stage the self-contained Prime package from this release."""

import sys
from pathlib import Path
from shutil import copyfile

base = Path(__file__).resolve().parent
project = base.parents[1]
target = Path(sys.argv[1]).resolve()
target.mkdir(parents=True, exist_ok=False)
for name in ("README.md", "pyproject.toml", "check.py", "thetagym_diagnose/__init__.py"):
    (target / name).parent.mkdir(exist_ok=True, parents=True)
    copyfile(base / name, target / name)
copyfile(project / "LICENSE", target / "LICENSE")
src = project / "src/thetagym"
core = target / "thetagym_diagnose/core"
(core / "diagnose/data").mkdir(parents=True)
(core / "__init__.py").touch()
for pattern in ("spec.py", "live.py", "diagnose/*.py", "diagnose/data/*.json"):
    for f in src.glob(pattern):
        dst = core / f.relative_to(src)
        copyfile(f, dst)
(target / ".gitignore").write_text("build/\ndist/\n*.egg-info/\n__pycache__/\n.venv/\n")
