"""CLI entry point for GPU-Native OS v7.5 (GNO-HDPR16)."""
import sys
from experiments.v75.experiment import run_experiment
from experiments.v75.formal_verify import run_all_verifications

def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "bench"
    if cmd == "verify":
        run_all_verifications()
    else:
        run_experiment()

if __name__ == "__main__":
    main()
