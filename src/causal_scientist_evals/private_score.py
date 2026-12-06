"""Evaluator-only scoring of committed private-suite responses.

Reuses upstream ConceptProposal, CausalBenchmark, EvaluationCase, score_proposal
and derived_prediction. Never import this module into a provider-facing worker.
"""

from __future__ import annotations

import argparse
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from .private_runner import ARMS, read_commit, validate_public
from .private_suite import (
    HIDDEN,
    VERSION,
    GeneratedEnvironment,
    Mechanism,
    digest,
    read_records,
    strict_json,
    write_records,
)
from .schema import (
    CausalRole,
    CausalRoleSpec,
    ConceptProposal,
    MeasurementOperator,
    proposal_from_dict,
)
from .scoring import benchmark_validation_issues, derived_prediction, score_proposal
from .simulator import CausalBenchmark, ConceptGroundTruth, EvaluationCase, Split


def benchmark_from_secret(
    secret: dict[str, Any],
) -> tuple[CausalBenchmark, tuple[EvaluationCase, ...]]:
    """Reconstruct the original scorer's types, plus an unannounced holdout."""
    if secret["suite_version"] != VERSION:
        raise ValueError("unsupported suite version")
    raw = secret["mechanism"]
    mechanism = Mechanism(
        raw["family"],
        tuple(raw["roots"]),
        tuple(raw["parents"]),
        raw["signal_effect"],
        raw["direct_effects"],
        raw["intercept"],
    )
    if mechanism.family != secret["family"]:
        raise ValueError("inconsistent family")
    environments = {
        name: GeneratedEnvironment(name, mechanism, {int(i): v for i, v in rows.items()})
        for name, rows in secret["natural"].items()
    }
    cases = tuple(EvaluationCase(**c) for c in secret["cases"])
    blind = tuple(EvaluationCase(**c) for c in secret["blind_cases"])
    if len({c.case_id for c in (*cases, *blind)}) != len(cases) + len(blind):
        raise ValueError("duplicate public/blind case IDs")
    if len({(c.environment, c.unit_id) for c in (*cases, *blind)}) != len(cases) + len(blind):
        raise ValueError("unit reused across cases")
    if {c.split.value for c in blind} != set(HIDDEN):
        raise ValueError("missing blind split")
    # Recompute rather than blindly trusting serialized target labels.
    for c in (*cases, *blind):
        env = environments[c.environment]
        factual = env.simulate(c.unit_id)
        after = env.simulate(c.unit_id, dict(c.intervention))
        expected_inputs = factual if c.split is Split.COUNTERFACTUAL else after
        if (
            c.inputs != {x: expected_inputs[x] for x in mechanism.roots}
            or c.expected_value != after["outcome"]
        ):
            raise ValueError("sealed target does not match generated SCM")
    truth = ConceptGroundTruth(
        canonical_name="latent_concept",
        measurement_operator=MeasurementOperator(mechanism.operator),
        measurement_inputs=mechanism.parents,
        causal_role=CausalRoleSpec(
            variable="latent_concept",
            role=CausalRole.MEDIATOR,
            parents=mechanism.parents,
            children=("outcome",),
            structural_equation=(
                f"latent_concept = {mechanism.operator}({', '.join(mechanism.parents)})"
            ),
        ),
        intervention_targets=mechanism.parents,
        scope_environments=tuple(environments),
        minimum_encoder_complexity=float(max(1, len(mechanism.parents) - 1)),
    )
    # GeneratedEnvironment has the same simulate/name interface used by the
    # original scorer. CausalBenchmark's environment annotation is narrower,
    # but its runtime checks and scoring only depend on the mapping and cases.
    return CausalBenchmark(
        environments=environments,
        cases=cases,
        truth=truth,
        error_scale=float(secret["error_scale"]),
    ), blind


def _zero(reason: str) -> dict[str, Any]:
    return {
        "valid_card": False,
        "blind_utility": 0.0,
        "blind_exact_rate": 0.0,
        "blind_mae": None,
        "blind_by_split": {s: 0.0 for s in HIDDEN},
        "prototype_score": 0.0,
        "prototype_components": None,
        "failure": reason,
    }


def _anti_alias_issues(proposal: ConceptProposal, benchmark: CausalBenchmark) -> list[str]:
    roots = set(benchmark.cases[0].inputs)
    variable = proposal.causal_role.variable
    issues = []
    if variable in roots | {"outcome", "case_id", "unit_id", "environment", "split"}:
        issues.append("concept variable shadows a measured/reserved variable")
    if proposal.measurement.operator in {MeasurementOperator.LOOKUP, MeasurementOperator.CUSTOM}:
        issues.append("lookup/custom encoders not allowed on undisclosed cases")
    if proposal.measurement.lookup_table or not set(proposal.measurement.inputs) <= roots:
        issues.append("measurement uses unavailable inputs or lookup entries")
    if not set(proposal.outcome_model.coefficients) <= roots | {variable}:
        issues.append("outcome model uses unavailable inputs")
    if any(item.target not in roots for item in proposal.intervention_map):
        issues.append("intervention target is not a measured root")
    if set(proposal.scope.environments) != set(benchmark.environments):
        issues.append("scope must cover both evaluated environments")
    return issues


def score_card(
    completion: str | None, benchmark: CausalBenchmark, blind: tuple[EvaluationCase, ...]
) -> dict[str, Any]:
    """Primary metric: mean of three wholly undisclosed split utilities.

    Invalid/incomplete cards get zero, including invalid budget runs. Reference
    ontology and the original composite are secondary diagnostics only.
    """
    if completion is None:
        return _zero("no committed completion")
    try:
        proposal = proposal_from_dict(strict_json(completion))
        issues = _anti_alias_issues(proposal, benchmark) + list(
            benchmark_validation_issues(proposal, benchmark)
        )
        if issues:
            return _zero("; ".join(issues))
        original = score_proposal(proposal, benchmark)
        if not original.executability_gate:
            return _zero("upstream executability gate failed")
        by_split: dict[str, list[float]] = defaultdict(list)
        errors = []
        exact = []
        for case in blind:
            prediction = derived_prediction(proposal, case)
            error = abs(prediction - case.expected_value)
            if not math.isfinite(error):
                raise ValueError("non-finite blind error")
            errors.append(error)
            exact.append(error <= case.tolerance)
            by_split[case.split.value].append(
                max(0.0, 1.0 - max(0.0, error - case.tolerance) / benchmark.error_scale)
            )
        split_scores = {s: mean(by_split[s]) for s in HIDDEN}
        return {
            "valid_card": True,
            "blind_utility": mean(split_scores.values()),
            "blind_exact_rate": mean(exact),
            "blind_mae": mean(errors),
            "blind_by_split": split_scores,
            "prototype_score": original.total,
            "prototype_components": original.to_dict(),
            "failure": None,
        }
    except (
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        NotImplementedError,
        RecursionError,
    ) as exc:
        return _zero(f"invalid card: {type(exc).__name__}")


def validate_pairing(
    public: list[dict[str, Any]],
    secret: list[dict[str, Any]],
    manifest: dict[str, Any],
    header: dict[str, Any],
    results: list[dict[str, Any]],
) -> None:
    validate_public(public)
    if (
        manifest["version"] != VERSION
        or manifest["episodes"] != len(public)
        or header["suite_version"] != VERSION
        or header["episodes"] != len(public)
        or manifest["public_sha256"] != digest(public)
        or header["public_sha256"] != digest(public)
        or manifest["secret_commitment"] != digest(secret)
    ):
        raise ValueError("manifest, public, secret or commitment mismatch")
    if header["arms"] != list(ARMS):
        raise ValueError("unexpected arms")
    by_id = {r["id"]: r for r in public}
    if len(secret) != len(public) or {s["id"] for s in secret} != set(by_id):
        raise ValueError("public/secret IDs do not match")
    if any(s["public_digest"] != digest(by_id[s["id"]]) for s in secret):
        raise ValueError("episode-level digest mismatch")
    keys = [(r["episode_id"], r["arm"]) for r in results]
    expected = {(i, arm) for i in by_id for arm in ARMS}
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("incomplete or duplicate arm/episode commitments")
    for r in results:
        if r["public_digest"] != digest(by_id[r["episode_id"]]):
            raise ValueError("response committed against different evidence")
        if r["budget_cap_tokens"] != header["budget_cap_tokens_per_episode_arm"]:
            raise ValueError("unequal declared budgets")
        # Recheck successful traces; scoring never accepts a budget-violating success.
        if r["status"] == "ok":
            k = len(header["experiment"]["diverse"])
            budget = header["experiment"]["budget"]
            trace = r["trace"]
            if (
                len(trace) != k + 1
                or r["calls_dispatched"] != k + 1
                or not r["usage_complete"]
                or not isinstance(r["completion"], str)
            ):
                raise ValueError("successful response has an incomplete trace")
            for i, row in enumerate(trace):
                slot = "final" if i == k else "draft"
                if (
                    row["slot"] != i
                    or not row["dispatched"]
                    or row["input_cap"] != budget[f"{slot}_input_tokens"]
                    or row["output_cap"] != budget[f"{slot}_output_tokens"]
                    or type(row["input_tokens"]) is not int
                    or type(row["output_tokens"]) is not int
                    or not 0 < row["input_tokens"] <= row["input_cap"]
                    or not 0 <= row["output_tokens"] <= row["output_cap"]
                    or row["preflight_input_tokens"] != row["input_tokens"]
                ):
                    raise ValueError("invalid successful slot budget")
            inputs = sum(row["input_tokens"] for row in trace)
            outputs = sum(row["output_tokens"] for row in trace)
            if (
                r["actual_input_tokens"] != inputs
                or r["actual_output_tokens"] != outputs
                or r["actual_total_tokens"] != inputs + outputs
                or inputs + outputs > r["budget_cap_tokens"]
                or trace[-1]["output_digest"] != digest(r["completion"])
            ):
                raise ValueError("successful response usage or completion digest mismatch")
        elif r["status"] != "budget_or_backend_failure" or r["completion"] is not None:
            raise ValueError("unknown or inconsistent run status")


def _percentile(sorted_values: list[float], p: float) -> float:
    i = p * (len(sorted_values) - 1)
    lo = int(i)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (i - lo)


def summarize(rows: list[dict[str, Any]], bootstrap: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Paired, family-stratified episode bootstrap; never resample individual cases."""
    if bootstrap < 1:
        raise ValueError("bootstrap must be positive")
    arms = {}
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        tokens = [r["actual_total_tokens"] for r in group if r["actual_total_tokens"] is not None]
        arms[arm] = {
            "n": len(group),
            "mean_blind_utility": mean(r["blind_utility"] for r in group),
            "mean_blind_exact_rate": mean(r["blind_exact_rate"] for r in group),
            "valid_card_rate": mean(r["valid_card"] for r in group),
            "backend_failure_rate": mean(r["status"] != "ok" for r in group),
            "mean_prototype_score": mean(r["prototype_score"] for r in group),
            "mean_blind_by_split": {s: mean(r["blind_by_split"][s] for r in group) for s in HIDDEN},
            "mean_actual_tokens_known": mean(tokens) if tokens else None,
            "unknown_usage_count": len(group) - len(tokens),
        }
    indexed = {(r["episode_id"], r["arm"]): r for r in rows}
    episode_ids = sorted({r["episode_id"] for r in rows})
    comparisons = {}
    for control in ("homogeneous_parallel", "single_serial"):
        differences: dict[str, list[float]] = defaultdict(list)
        gaps = []
        for i in episode_ids:
            diverse, base = indexed[i, "diverse_parallel"], indexed[i, control]
            differences[diverse["family"]].append(diverse["blind_utility"] - base["blind_utility"])
            a, b = diverse["actual_total_tokens"], base["actual_total_tokens"]
            if a is not None and b is not None and diverse["status"] == base["status"] == "ok":
                gaps.append(abs(a - b) / max(a, b, 1))
        diffs = list(differences.values())
        rng = random.Random(seed)
        samples = sorted(
            mean(rng.choice(group) for group in diffs for _ in group) for _ in range(bootstrap)
        )
        comparisons[control] = {
            "mean_paired_delta": mean(x for group in diffs for x in group),
            "bootstrap_95_percentile_ci": [
                _percentile(samples, 0.025),
                _percentile(samples, 0.975),
            ],
            "family_mean_deltas": {f: mean(v) for f, v in differences.items()},
            "pairs": len(episode_ids),
            "known_successful_usage_pairs": len(gaps),
            "mean_relative_actual_token_gap": mean(gaps) if gaps else None,
            "fraction_within_5_percent_actual_tokens": mean(g <= 0.05 for g in gaps)
            if gaps
            else None,
        }
    return {
        "arms": arms,
        "paired_diverse_minus_control": comparisons,
        "primary_contrast": "diverse_parallel minus homogeneous_parallel",
        "bootstrap_replicates": bootstrap,
        "bootstrap_seed": seed,
        "caveat": (
            "Equal token caps, not exact realized tokens/FLOPs. "
            "All committed failures included as zero. Intervals condition on the "
            "sampled checkpoint pool; not independent training-run replication."
        ),
    }


def score_experiment(
    public: list[dict[str, Any]],
    secret: list[dict[str, Any]],
    manifest: dict[str, Any],
    header: dict[str, Any],
    results: list[dict[str, Any]],
    bootstrap: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    validate_pairing(public, secret, manifest, header, results)
    by_id = {s["id"]: (s["family"], *benchmark_from_secret(s)) for s in secret}
    rows = []
    for result in results:
        family, benchmark, blind = by_id[result["episode_id"]]
        score = score_card(
            result["completion"] if result["status"] == "ok" else None, benchmark, blind
        )
        rows.append(
            {
                "episode_id": result["episode_id"],
                "arm": result["arm"],
                "family": family,
                "status": result["status"],
                "actual_total_tokens": result["actual_total_tokens"],
                **score,
            }
        )
    return {
        "suite_version": VERSION,
        "public_sha256": manifest["public_sha256"],
        "secret_commitment": manifest["secret_commitment"],
        "training_data": header["training_data"],
        "budget_cap_tokens_per_episode_arm": header["budget_cap_tokens_per_episode_arm"],
        "summary": summarize(rows, bootstrap, seed),
        "episodes": rows,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", type=Path, required=True, help="evaluator-only suite directory")
    p.add_argument("--commit", type=Path, required=True)
    p.add_argument(
        "--expected-commit-sha256", required=True, help="digest recorded before opening secret"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    header, results, commitment = read_commit(args.commit)
    if commitment != args.expected_commit_sha256:
        p.error("commit differs from pre-recorded digest")
    report = score_experiment(
        read_records(args.suite / "public.jsonl"),
        read_records(args.suite / "secret.jsonl"),
        read_records(args.suite / "manifest.jsonl")[0],
        header,
        results,
        args.bootstrap,
        args.seed,
    )
    report["commit_sha256"] = commitment
    write_records(args.output, [report])
    print("Evaluator-only report written:", args.output)


if __name__ == "__main__":
    main()
