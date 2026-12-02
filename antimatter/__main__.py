"""支持 `python -m antimatter` 方式调用 CLI。"""

from antimatter.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
