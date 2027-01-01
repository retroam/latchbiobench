"""Allow running the LatchBioBench review CLI via ``python -m latchbiobench``."""

from latchbiobench.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
