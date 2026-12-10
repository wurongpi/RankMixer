"""Reproducible academic benchmark suites for RankMixer on Criteo-45M."""

from rankmixer.benchmarks.suites import (
    print_results_table,
    run_ablation_suite,
    run_main_suite,
    run_scaling_suite,
    run_smoe_suite,
)


__all__ = [
    "print_results_table",
    "run_ablation_suite",
    "run_main_suite",
    "run_scaling_suite",
    "run_smoe_suite",
]
