"""CLI entry point for GPU-Native OS v6.6 (`GNO-SPEC16`)."""
from experiments.v66.experiment import run_v66_experiment


def main() -> None:
    run_v66_experiment()


if __name__ == "__main__":
    main()
