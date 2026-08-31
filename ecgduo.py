from __future__ import annotations
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "code" / "ecgduo_workflow.py"

def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    return subprocess.call([sys.executable, str(ENGINE), *arguments], cwd=ROOT)

if __name__ == "__main__":
    raise SystemExit(main())
