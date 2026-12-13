"""CLI entrypoint for GPU-Native OS v6.3 (`GNO-MAT-EVO`)."""
import sys
from experiments.v63_mat_evo.experiment import run_experiment


def main(argv=None) -> int:
    _ = argv
    run_experiment()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
