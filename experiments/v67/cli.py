"""CLI entry point for GPU-Native OS v6.7 (`GNO-BATCH16`)."""
from experiments.v67.experiment import run_v67_experiment


def main() -> None:
    run_v67_experiment()


if __name__ == "__main__":
    main()
