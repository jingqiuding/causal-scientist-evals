"""Integration tests against the unchanged upstream schema/simulator/scoring."""

import copy

import pytest
from test_private_runner import FakeBackend
from test_private_runner import experiment as experiment

from causal_scientist_evals.private_runner import ARMS, run_experiment
from causal_scientist_evals.private_score import (
    benchmark_from_secret,
    score_card,
    score_experiment,
    validate_pairing,
)
from causal_scientist_evals.private_suite import (
    FAMILIES,
    HIDDEN,
    VERSION,
    canonical,
    digest,
    generate_suite,
)
from causal_scientist_evals.scoring import score_proposal
from causal_scientist_evals.simulator import build_default_benchmark, oracle_proposal


def oracle_card(secret):
    """Test-only oracle assembled from evaluator truth, never a model response."""
    bench, _ = benchmark_from_secret(secret)
    m = secret["mechanism"]
    truth = bench.truth
    return {
        "name": "mechanism",
        "domain": "synthetic",
        "concept_type": "causal mediator",
        "measurement": {
            "operator": truth.measurement_operator.value,
            "inputs": list(truth.measurement_inputs),
            "output_domain": "real",
            "description": "fixture oracle",
            "encoder_complexity": truth.minimum_encoder_complexity,
            "lookup_table": {},
        },
        "uncertainty": {
            "kind": "deterministic",
            "calibration_statement": "Exact test-only SCM",
            "parameters": {},
        },
        "causal_role": {
            "variable": "mechanism",
            "role": "mediator",
            "parents": m["parents"],
            "children": ["outcome"],
            "structural_equation": truth.causal_role.structural_equation,
        },
        "outcome_model": {
            "target": "outcome",
            "intercept": m["intercept"],
            "coefficients": {"mechanism": m["signal_effect"], **m["direct_effects"]},
        },
        "intervention_map": [
            {"target": x, "values": [-2, 0, 2], "predicted_change": "changes mechanism"}
            for x in m["parents"]
        ],
        "scope": {
            "environments": ["lab", "field"],
            "population": "generated units",
            "assumptions": ["stable equation"],
        },
        "predictions": [
            {
                "case_id": c.case_id,
                "target": c.target,
                "predicted_value": c.expected_value,
                "tolerance": 0,
                "rationale": "fixture oracle",
            }
            for c in bench.cases
        ],
        "falsifiers": [
            {
                "statement": "Discrepant prospective outcome",
                "case_ids": [next(c.case_id for c in bench.cases if c.split.value == HIDDEN[0])],
                "rejection_rule": "Any mismatch",
            }
        ],
    }


@pytest.mark.parametrize("family", FAMILIES)
def test_oracle_compatible_with_original_scorer(family):
    _, secret = generate_suite(b"t" * 32, "test", 3, (family,))
    for episode in secret:
        bench, blind = benchmark_from_secret(episode)
        result = score_card(canonical(oracle_card(episode)), bench, blind)
        assert result["valid_card"], result
        assert result["blind_utility"] == 1.0
        assert result["blind_exact_rate"] == 1.0
        assert result["blind_mae"] == 0.0
        assert result["prototype_score"] == pytest.approx(1.0)
        assert set(result["blind_by_split"]) == set(HIDDEN)


@pytest.fixture
def episode():
    return generate_suite(b"t" * 32, "test", 1, ("product2",))[1][0]


@pytest.mark.parametrize(
    "change", ["lookup", "alias", "missing", "inconsistent", "blind_id", "scope", "nonfinite"]
)
def test_invalid_cards_fail_closed(episode, change):
    bench, blind = benchmark_from_secret(episode)
    card = oracle_card(episode)
    if change == "lookup":
        card["measurement"]["operator"] = "lookup"
    elif change == "alias":
        card["causal_role"]["variable"] = episode["mechanism"]["roots"][0]
    elif change == "missing":
        card["predictions"].pop()
    elif change == "inconsistent":
        card["predictions"][0]["predicted_value"] += 1
        card["predictions"][0]["tolerance"] = 1e9
    elif change == "blind_id":
        card["predictions"][0]["case_id"] = blind[0].case_id
    elif change == "scope":
        card["scope"]["environments"] = ["lab"]
    elif change == "nonfinite":
        card["outcome_model"]["intercept"] = "infinity"
    result = score_card(canonical(card), bench, blind)
    assert not result["valid_card"]
    assert result["blind_utility"] == 0.0


def test_wrong_but_executable_model_penalized_on_blind_cases(episode):
    bench, blind = benchmark_from_secret(episode)
    card = oracle_card(episode)
    card["outcome_model"]["intercept"] += 4
    for prediction in card["predictions"]:
        prediction["predicted_value"] += 4
    result = score_card(canonical(card), bench, blind)
    assert result["valid_card"]
    assert result["blind_utility"] == pytest.approx(0.5)
    assert result["blind_mae"] == 4.0
    assert result["blind_exact_rate"] == 0.0


def test_sealed_target_recomputed(episode):
    corrupted = copy.deepcopy(episode)
    corrupted["blind_cases"][0]["expected_value"] += 1
    with pytest.raises(ValueError, match="SCM"):
        benchmark_from_secret(corrupted)


def test_original_26_case_benchmark_unchanged():
    bench = build_default_benchmark()
    assert len(bench.cases) == 26
    assert score_proposal(oracle_proposal(bench), bench).total == pytest.approx(1.0)


def test_complete_paired_pipeline_and_tamper_rejection(experiment):
    public, secret = generate_suite(b"k" * 32, "integration", 2, ("product2", "threshold1"))
    manifest = {
        "version": VERSION,
        "episodes": len(public),
        "public_sha256": digest(public),
        "secret_commitment": digest(secret),
    }
    header, results = run_experiment(public, experiment, FakeBackend())
    # FakeBackend emits intentionally malformed fixture notes; this tests zero-score
    # accounting, not a model's abilities.
    report = score_experiment(public, secret, manifest, header, results, bootstrap=50)
    assert len(report["episodes"]) == 12
    for arm in ARMS:
        assert report["summary"]["arms"][arm]["n"] == 4
        assert report["summary"]["arms"][arm]["valid_card_rate"] == 0
    for comparison in report["summary"]["paired_diverse_minus_control"].values():
        assert comparison["mean_paired_delta"] == 0
        assert comparison["bootstrap_95_percentile_ci"] == [0, 0]
        assert comparison["pairs"] == 4
    with pytest.raises(ValueError, match="incomplete"):
        validate_pairing(public, secret, manifest, header, results[:-1])
    corrupted = copy.deepcopy(results)
    corrupted[0]["trace"][0]["output_tokens"] = 99999999
    with pytest.raises(ValueError, match="budget"):
        validate_pairing(public, secret, manifest, header, corrupted)
    corrupted = copy.deepcopy(secret)
    corrupted[0]["blind_cases"][0]["expected_value"] += 1
    with pytest.raises(ValueError, match="mismatch"):
        validate_pairing(public, corrupted, manifest, header, results)
