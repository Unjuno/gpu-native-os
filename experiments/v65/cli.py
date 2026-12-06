"""CLI entry point for GPU-Native OS v6.5 (`GNO-UNION16`)."""
from experiments.v65.experiment import run_v65_experiment


def main() -> None:
    run_v65_experiment()


if __name__ == "__main__":
    main()
