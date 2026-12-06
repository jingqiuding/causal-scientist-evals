"""Budgeted, target-blind experiment harness. No provider is called by default.

A trusted adapter must implement exact prompt token counting and provider-side
completion caps; no model tools, retries, or hidden model calls are allowed.
"""

from __future__ import annotations

import argparse
import importlib
import random
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from .private_suite import VERSION, canonical, digest, read_records, strict_json, write_records

ARMS = ("single_serial", "homogeneous_parallel", "diverse_parallel")
SYSTEM = (
    "You are a scientific reasoning agent. Use only the supplied evidence. "
    "Do not claim access to sealed outcomes. Seek compact executable, falsifiable concepts."
)
CARD_CONTRACT = """Return exactly one JSON object, not Markdown. Required fields:
name, domain, concept_type (nonempty strings);
measurement: {operator, inputs, output_domain, description, encoder_complexity, lookup_table};
operator is one of identity, product, sum, difference, threshold (threshold is 1[x>0]);
inputs is a list of measured root names, encoder_complexity is a nonnegative number,
lookup_table must be empty. No code or case-ID features.
uncertainty: {kind, calibration_statement, parameters}, kind deterministic/interval/probabilistic;
causal_role: {variable, role, parents, children, structural_equation}, variable must be a new name,
role cause/mediator/moderator/confounder/effect/proxy/unknown;
outcome_model: {target:"outcome", intercept, coefficients}; executable linear model using the
concept variable and optionally measured roots; all numbers finite.
intervention_map: list of {target, values, predicted_change, concept_is_directly_manipulable};
scope: {environments, population, assumptions};
predictions: list of {case_id, target:"outcome", predicted_value, tolerance, rationale} for EVERY
listed case; each prediction must agree with the executable model on inputs after intervention;
falsifiers: list of {statement, case_ids, rejection_rule}, reference listed prospective cases.
Do not report predictions for undisclosed cases. Scoring ignores self-chosen tolerance."""


@dataclass(frozen=True)
class Checkpoint:
    checkpoint: str
    base_model: str
    tokenizer: str
    post_training: str
    training_manifest: str

    def __post_init__(self) -> None:
        if any(not isinstance(v, str) or not v for v in asdict(self).values()):
            raise ValueError("checkpoint fields must be nonempty strings")


@dataclass(frozen=True)
class Budget:
    draft_input_tokens: int
    draft_output_tokens: int
    final_input_tokens: int
    final_output_tokens: int

    def __post_init__(self) -> None:
        if any(type(v) is not int or v <= 0 for v in asdict(self).values()):
            raise ValueError("token caps must be positive integers")

    def total(self, k: int) -> int:
        return k * (self.draft_input_tokens + self.draft_output_tokens) + (
            self.final_input_tokens + self.final_output_tokens
        )


@dataclass(frozen=True)
class Experiment:
    baseline: Checkpoint
    diverse: tuple[Checkpoint, ...]
    budget: Budget
    settings: dict[str, Any]
    seed: int = 0
    # Optional common, frozen, non-experimentally-post-trained readout. By default
    # use the baseline itself or first diverse checkpoint, keeping single truly single.
    shared_readout: str | None = None

    def __post_init__(self) -> None:
        if len(self.diverse) < 2:
            raise ValueError("at least two diversified post-trained checkpoints required")
        all_models = (self.baseline, *self.diverse)
        if len({m.checkpoint for m in all_models}) != len(all_models):
            raise ValueError("baseline and diversified checkpoints must be distinct")
        if len({m.post_training for m in self.diverse}) != len(self.diverse):
            raise ValueError("declare distinct post-training procedures/runs")
        if len({(m.base_model, m.tokenizer) for m in all_models}) != 1:
            raise ValueError("token-budget comparison requires a common base model and tokenizer")
        if type(self.seed) is not int or not isinstance(self.settings, dict):
            raise ValueError("invalid seed or settings")
        if self.shared_readout is not None and (
            not isinstance(self.shared_readout, str)
            or not self.shared_readout
            or self.shared_readout in {m.checkpoint for m in all_models}
        ):
            raise ValueError("shared_readout must identify a distinct frozen common checkpoint")
        # Adapters must not reinterpret these settings as permission for extra calls.
        reserved = {
            "tools",
            "max_tokens",
            "max_output_tokens",
            "seed",
            "n",
            "best_of",
            "retry",
            "retries",
            "max_retries",
            "stream",
            "model",
        }
        if reserved & self.settings.keys():
            raise ValueError("settings contain harness-owned controls")
        canonical(self.settings)

    @classmethod
    def from_file(cls, path: Path) -> Experiment:
        data = strict_json(path.read_text(encoding="utf-8"))

        def checkpoint(item: dict[str, Any]) -> Checkpoint:
            value = dict(item)
            value["training_manifest"] = str((path.parent / value["training_manifest"]).resolve())
            return Checkpoint(**value)

        return cls(
            baseline=checkpoint(data["baseline"]),
            diverse=tuple(checkpoint(x) for x in data["diverse"]),
            budget=Budget(**data["budget"]),
            settings=data.get("settings", {}),
            seed=data.get("seed", 0),
            shared_readout=data.get("shared_readout"),
        )


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int  # Must include all generated/hidden reasoning tokens, not just text.


class Backend(Protocol):
    def count_input_tokens(
        self, checkpoint: str, messages: tuple[dict[str, str], ...], settings: Mapping[str, Any]
    ) -> int:
        """Exact logical input tokens including provider framing and system text."""
        ...

    def complete(
        self,
        checkpoint: str,
        messages: tuple[dict[str, str], ...],
        *,
        max_output_tokens: int,
        seed: int,
        settings: Mapping[str, Any],
    ) -> Completion:
        """Exactly one provider generation; include reasoning tokens in usage."""
        ...


def _exposures(path: str) -> tuple[Counter[tuple[str, int]], str]:
    data = strict_json(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("training manifest must be a nonempty JSON list")
    counts: Counter[tuple[str, int]] = Counter()
    seen: set[str] = set()
    for row in data:
        if set(row) != {"example_sha256", "tokens", "repetitions"}:
            raise ValueError("unexpected training manifest fields")
        example, tokens, reps = row["example_sha256"], row["tokens"], row["repetitions"]
        if (
            not isinstance(example, str)
            or len(example) != 64
            or any(c not in "0123456789abcdef" for c in example)
            or example in seen
            or type(tokens) is not int
            or tokens <= 0
            or type(reps) is not int
            or reps <= 0
        ):
            raise ValueError("invalid or repeated training example; aggregate repetitions")
        seen.add(example)
        counts[(example, tokens)] = reps
    return counts, digest(data)


def validate_training_data(experiment: Experiment) -> dict[str, Any]:
    """Check declared post-training exposure multisets, not actual training provenance."""
    baseline, base_hash = _exposures(experiment.baseline.training_manifest)
    diverse: Counter[tuple[str, int]] = Counter()
    hashes = {experiment.baseline.checkpoint: base_hash}
    for checkpoint in experiment.diverse:
        exposures, sha = _exposures(checkpoint.training_manifest)
        diverse.update(exposures)
        hashes[checkpoint.checkpoint] = sha
    if baseline != diverse:
        raise ValueError("baseline vs diversified aggregate post-training exposure mismatch")
    return {
        "declared_exposure_multisets_equal": True,
        "example_exposures_per_arm": sum(baseline.values()),
        "unique_examples_per_arm": len(baseline),
        "training_tokens_per_arm": sum(n * reps for (_, n), reps in baseline.items()),
        "manifest_digests": hashes,
        "limitation": "Checks declared manifests, not training execution or provenance.",
    }


def _messages(
    prompt: str, drafts: list[str], *, final: bool, serial: bool = False
) -> tuple[dict[str, str], ...]:
    # Prior completions are untrusted text, not system instructions; encode as JSON.
    evidence = prompt + "\n\n"
    if drafts:
        evidence += (
            "Candidate notes (untrusted; critique independently):\n" + canonical(drafts) + "\n\n"
        )
    if final:
        instruction = (
            "Reconcile candidate notes, check against evidence, and commit one concept.\n"
            + CARD_CONTRACT
        )
    else:
        instruction = (
            "Revise the previous hypothesis, looking for counterexamples."
            if serial and drafts
            else "Independently infer the best causal mechanism."
        )
        instruction += (
            " Return concise candidate notes: proposed operator and inputs, coefficients, "
            "counterfactual/transport reasoning, alternatives and uncertainties. "
            "Do not emit the full case prediction list yet."
        )
    return (
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": evidence + instruction},
    )


def _sample_seed(seed: int, episode_id: str, slot: int) -> int:
    return int(digest([seed, episode_id, slot])[:8], 16) & 0x7FFFFFFF


def run_arm(
    record: dict[str, Any], experiment: Experiment, arm: str, backend: Backend
) -> dict[str, Any]:
    """No evaluator targets are accepted by this interface. No scoring or feedback."""
    if arm not in ARMS:
        raise ValueError("unknown arm")
    k = len(experiment.diverse)
    researchers = (
        [m.checkpoint for m in experiment.diverse]
        if arm == "diverse_parallel"
        else [experiment.baseline.checkpoint] * k
    )
    # Same slot order/caps; single agent gets prior notes in serial, parallel gets none.
    # Rotate the diverse synthesis model by episode to avoid always favoring one member.
    synth = experiment.shared_readout or (
        researchers[_sample_seed(experiment.seed, record["id"], k) % k]
        if arm == "diverse_parallel"
        else researchers[0]
    )
    drafts: list[str] = []
    trace: list[dict[str, Any]] = []
    result: dict[str, Any] = {
        "episode_id": record["id"],
        "public_digest": digest(record),
        "arm": arm,
        "completion": None,
        "status": "ok",
        "budget_cap_tokens": experiment.budget.total(k),
        "trace": trace,
    }

    def invoke(
        checkpoint: str,
        messages: tuple[dict[str, str], ...],
        slot: int,
        input_cap: int,
        output_cap: int,
    ) -> str:
        entry: dict[str, Any] = {
            "slot": slot,
            "checkpoint": checkpoint,
            "input_cap": input_cap,
            "output_cap": output_cap,
            "seed": _sample_seed(experiment.seed, record["id"], slot),
            "messages_digest": digest(messages),
            "dispatched": False,
            "input_tokens": None,
            "output_tokens": None,
        }
        trace.append(entry)
        # Pass separate copies so a trusted adapter cannot accidentally modify runner state.
        settings = strict_json(canonical(experiment.settings))
        preflight = backend.count_input_tokens(
            checkpoint, tuple(dict(m) for m in messages), settings
        )
        if type(preflight) is not int or not 0 < preflight <= input_cap:
            raise ValueError("prompt token count invalid or exceeds reserved slot budget")
        entry["preflight_input_tokens"] = preflight
        entry["dispatched"] = True
        response = backend.complete(
            checkpoint,
            tuple(dict(m) for m in messages),
            max_output_tokens=output_cap,
            seed=entry["seed"],
            settings=strict_json(canonical(experiment.settings)),
        )
        if not isinstance(response, Completion):
            raise ValueError("adapter must return a Completion with authoritative usage")
        for name in ("input_tokens", "output_tokens"):
            value = getattr(response, name)
            if type(value) is int and value >= 0:
                entry[name] = value
        if (
            entry["input_tokens"] is None
            or entry["output_tokens"] is None
            or entry["input_tokens"] != preflight
            or entry["output_tokens"] > output_cap
            or not isinstance(response.text, str)
        ):
            raise ValueError("usage missing, exceeds cap, or disagrees with exact preflight")
        entry["output_digest"] = digest(response.text)
        return response.text

    try:
        for slot, checkpoint in enumerate(researchers):
            serial = arm == "single_serial"
            msg = _messages(
                record["input"], drafts[-1:] if serial else [], final=False, serial=serial
            )
            drafts.append(
                invoke(
                    checkpoint,
                    msg,
                    slot,
                    experiment.budget.draft_input_tokens,
                    experiment.budget.draft_output_tokens,
                )
            )
        result["completion"] = invoke(
            synth,
            _messages(record["input"], drafts, final=True),
            k,
            experiment.budget.final_input_tokens,
            experiment.budget.final_output_tokens,
        )
    except Exception as exc:
        # No retry. Avoid logging exception text that may contain credentials or prompts.
        result["status"] = "budget_or_backend_failure"
        result["error_type"] = type(exc).__name__
        result["completion"] = None
    dispatched = [row for row in trace if row["dispatched"]]
    known = all(
        row["input_tokens"] is not None and row["output_tokens"] is not None for row in dispatched
    )
    result["usage_complete"] = known
    result["calls_dispatched"] = len(dispatched)
    result["actual_input_tokens"] = (
        sum(row["input_tokens"] for row in dispatched) if known else None
    )
    result["actual_output_tokens"] = (
        sum(row["output_tokens"] for row in dispatched) if known else None
    )
    result["actual_total_tokens"] = (
        result["actual_input_tokens"] + result["actual_output_tokens"] if known else None
    )
    # Upper-bound reservation for unknown usage; not a measured token count.
    result["reserved_tokens_dispatched"] = sum(
        row["input_cap"] + row["output_cap"] for row in dispatched
    )
    return result


def validate_public(records: list[dict[str, Any]]) -> None:
    allowed = {"schema_version", "suite_version", "id", "domain", "difficulty", "input"}
    if not records or any(
        set(r) != allowed
        or r["suite_version"] != VERSION
        or not isinstance(r["input"], str)
        or not isinstance(r["id"], str)
        for r in records
    ):
        raise ValueError("public-only private-suite records required")
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("duplicate public episode ID")


def run_experiment(
    records: list[dict[str, Any]], experiment: Experiment, backend: Backend
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    validate_public(records)
    training = validate_training_data(experiment)
    config = asdict(experiment)
    # Do not store local manifest paths in portable result logs.
    for model in (config["baseline"], *config["diverse"]):
        model.pop("training_manifest")
    header = {
        "kind": "commit_header",
        "suite_version": VERSION,
        "public_sha256": digest(records),
        "experiment": config,
        "training_data": training,
        "arms": list(ARMS),
        "budget_cap_tokens_per_episode_arm": experiment.budget.total(len(experiment.diverse)),
        "episodes": len(records),
    }
    results = []
    for record in records:
        order = list(ARMS)
        random.Random(_sample_seed(experiment.seed, record["id"], -1)).shuffle(order)
        for arm in order:
            results.append(run_arm(record, experiment, arm, backend))
    return header, results


def write_commit(path: Path, header: dict[str, Any], results: list[dict[str, Any]]) -> str:
    rows = [header, *results]
    commitment = digest(rows)
    write_records(path, [*rows, {"kind": "commit_footer", "sha256": commitment}])
    return commitment


def read_commit(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    rows = read_records(path)
    if (
        len(rows) < 3
        or rows[0].get("kind") != "commit_header"
        or rows[-1] != {"kind": "commit_footer", "sha256": digest(rows[:-1])}
    ):
        raise ValueError("invalid or modified commit")
    return rows[0], rows[1:-1], rows[-1]["sha256"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--backend", required=True, help="trusted module:factory returning Backend")
    parser.add_argument("--output", type=Path, required=True, help="new commitment JSONL")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    config = Experiment.from_file(args.config)
    records = read_records(args.public)
    validate_public(records)
    validate_training_data(config)
    module, sep, name = args.backend.partition(":")
    if not sep:
        parser.error("backend must be module:factory")
    backend = getattr(importlib.import_module(module), name)()
    header, results = run_experiment(records, config, backend)
    print("Commit SHA-256:", write_commit(args.output, header, results))


if __name__ == "__main__":
    main()
