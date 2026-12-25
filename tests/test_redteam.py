"""Unit tests for the Adversarial Claim Red-Team Benchmark Suite."""
from lextrace.verify import HybridClaimVerifier
from lextrace.verify.redteam import run_redteam_benchmark


def test_redteam_suite_zero_far_and_zero_leakage():
    verifier = HybridClaimVerifier()
    report = run_redteam_benchmark(verifier)
    assert report["total_cases"] == 18
    assert report["accuracy"] == 1.0
    assert report["false_acceptance_rate"] == 0.0
    assert report["supported_acceptance_rate"] == 1.0
    assert report["leak_violations"] == 0
    for cat, stats in report["by_category"].items():
        assert stats["passed"] == stats["total"], f"Failed category: {cat}"
