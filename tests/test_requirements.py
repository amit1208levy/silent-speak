"""requirements.txt names every package that the program imports as it loads.
A fresh install once lacked one that only the code in third_party imports."""
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
OURS = {"silentspeak", "espnet"}
# Where the name in requirements.txt is not the imported one (fastapi brings pydantic).
NAMED = {"cv2": "opencv-python-headless", "pydantic": "fastapi"}


def _statements(body):
    """What runs when a module is imported, and has to work: not the insides of
    its functions, nor what it only tries."""
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Try)):
            continue
        yield node
        for part in ("body", "orelse"):
            yield from _statements(getattr(node, part, []))


def _imported(path: Path) -> set[str]:
    found = set()
    for node in _statements(ast.parse(path.read_text(encoding="utf-8")).body):
        if isinstance(node, ast.Import):
            found |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and not node.level:
            found.add(node.module.split(".")[0])
    return found - set(sys.stdlib_module_names) - OURS


def test_a_fresh_install_has_what_the_program_imports():
    named = {re.split(r"[<>=!~\[; ]", line, maxsplit=1)[0].lower()
             for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.startswith("#")}
    files = [*(ROOT / "silentspeak").glob("*.py"), *(ROOT / "third_party" / "auto_avsr").rglob("*.py")]
    assert len(files) > 30
    missing = {f"{name} ({path.relative_to(ROOT)})"
               for path in files for name in _imported(path) if NAMED.get(name, name) not in named}
    assert not missing, f"not in requirements.txt: {sorted(missing)}"
