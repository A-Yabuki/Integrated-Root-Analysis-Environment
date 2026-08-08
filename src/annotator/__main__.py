import sys
from pathlib import Path

if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--self-check":
        from annotator.runtime_check import write_runtime_check

        write_runtime_check(Path(sys.argv[2]))
    else:
        from annotator.app import run_app

        run_app()
