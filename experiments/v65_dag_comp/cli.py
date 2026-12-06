"""CLI entrypoint for GPU-Native OS v6.5 (`GNO-DAG-COMP`)."""
import sys
from experiments.v65_dag_comp.experiment import run_experiment


def main(argv=None) -> int:
    _ = argv
    run_experiment()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
