"""CLI entrypoint for GPU-Native OS v6.0 (`GNO-OMNI`)."""
import sys
from experiments.v60.experiment import run_experiment


def main(argv=None) -> int:
    _ = argv
    run_experiment()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
