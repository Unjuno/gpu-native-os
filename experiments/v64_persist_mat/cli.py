"""CLI entrypoint for GPU-Native OS v6.4 (`GNO-PERSIST-MAT`)."""
import sys
from experiments.v64_persist_mat.experiment import run_experiment


def main(argv=None) -> int:
    _ = argv
    run_experiment()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
