"""Evaluator-side generation of private, versioned causal episodes (stdlib only).

No private suite or key is distributed with the source. All intervenable variables
are roots, so upstream derived_prediction's surgical input replacement is valid.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import itertools
import json
import math
import os
import random
import secrets
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

VERSION = "private-scm-v1"
FAMILIES = ("product2", "product3", "sum2", "difference2", "threshold1")
OPERATORS = {"product2": ("product", 2), "product3": ("product", 3),
             "sum2": ("sum", 2), "difference2": ("difference", 2),
             "threshold1": ("threshold", 1)}
VISIBLE = ("observational", "visible_intervention")
HIDDEN = ("sealed_intervention", "counterfactual", "transport")
ERROR_SCALE = 8.0


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def strict_json(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_unique_pairs)


def read_records(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        records = [strict_json(line) for line in f if line.strip()]
    if not records or any(not isinstance(row, dict) for row in records):
        raise ValueError("expected nonempty JSONL objects")
    return records


def write_records(path: Path, records: list[dict[str, Any]]) -> None:
    # Exclusive creation; private by default even under a permissive umask.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for record in records:
            f.write(canonical(record) + "\n")


def _keyed(key: bytes, *parts: str) -> bytes:
    return hmac.digest(key, canonical([VERSION, *parts]).encode(), "sha256")


@dataclass(frozen=True)
class Mechanism:
    family: str
    roots: tuple[str, ...]
    parents: tuple[str, ...]
    signal_effect: int
    direct_effects: dict[str, int]
    intercept: int

    @property
    def operator(self) -> str:
        return OPERATORS[self.family][0]

    def concept(self, values: dict[str, float]) -> float:
        xs = [values[x] for x in self.parents]
        if self.operator == "product":
            return math.prod(xs)
        if self.operator == "sum":
            return sum(xs)
        if self.operator == "difference":
            return xs[0] - xs[1]
        if self.operator == "threshold":
            return float(xs[0] > 0)
        raise ValueError("unsupported operator")

    def outcome(self, values: dict[str, float]) -> float:
        return (self.intercept + self.signal_effect * self.concept(values)
                + sum(weight * values[x] for x, weight in self.direct_effects.items()))


@dataclass(frozen=True)
class GeneratedEnvironment:
    """Deterministic SCM: common exogenous assignment, roots, mediator, outcome.

    The natural root vector is sampled once per unit; do(root) changes only that
    root, not its exogenous common driver or the other roots. Lab and field share
    a mechanism but differ in their joint distribution of natural assignments.
    """
    name: str
    mechanism: Mechanism
    natural: dict[int, dict[str, float]]

    def simulate(self, unit_id: int, interventions: dict[str, float] | None = None
                 ) -> dict[str, float]:
        values = dict(self.natural[unit_id])
        intervention = dict(interventions or {})
        if set(intervention) - set(self.mechanism.roots):
            raise KeyError("only measured roots may be intervened on")
        if any(isinstance(v, bool) or not isinstance(v, (int, float))
               or not math.isfinite(v) for v in intervention.values()):
            raise ValueError("intervention values must be finite numbers")
        values.update(intervention)
        return {**values, "latent_concept": self.mechanism.concept(values),
                "outcome": self.mechanism.outcome(values)}


def _signed(rng: random.Random) -> int:
    return rng.choice((-3, -2, -1, 1, 2, 3))


def _mechanism(family: str, rng: random.Random) -> Mechanism:
    # Opaque, independently shuffled labels; parent ordering matters for difference.
    roots = tuple(f"v_{x:04x}" for x in rng.sample(range(65536), 4))
    parents = tuple(rng.sample(roots, OPERATORS[family][1]))
    other = [x for x in roots if x not in parents]
    direct = {x: _signed(rng) for x in rng.sample(other, rng.randint(1, len(other)))}
    return Mechanism(family, roots, parents, _signed(rng), direct, rng.randint(-3, 3))


def _natural(roots: tuple[str, ...], field: bool, rng: random.Random) -> dict[str, float]:
    if field:
        return {x: rng.choice((-2, -1, 0, 1, 2)) for x in roots}
    common = rng.choice((0, 1))
    return {x: common if rng.random() < .85 else 1 - common for x in roots}


def _calibration(roots: tuple[str, ...], rng: random.Random) -> list[dict[str, float]]:
    # Zero, each singleton +/-1, and all positive pairs/triples. This identifies
    # mixed differences up to degree three and nonlinearity at zero. Sum and
    # difference remain observationally equivalent to some direct-effect models.
    zero = dict.fromkeys(roots, 0)
    rows = [zero]
    rows += [{**zero, x: v} for x in roots for v in (-1, 1)]
    rows += [{**zero, **dict.fromkeys(xs, 1)} for k in (2, 3)
             for xs in itertools.combinations(roots, k)]
    rng.shuffle(rows)
    return rows


def _public_prompt(roots: tuple[str, ...], cases: list[dict[str, Any]]) -> str:
    # Only visible outcomes enter the prompt. No unit IDs, generator parameters,
    # hidden case IDs, family, or reference ontology appear here.
    rows = []
    for case in cases:
        row = {k: case[k] for k in ("case_id", "split", "environment", "inputs", "intervention")}
        if case["split"] in VISIBLE:
            row["outcome"] = case["expected_value"]
        rows.append(canonical(row))
    return ("Scientific setting\nFour measured real-valued root variables "
            f"({', '.join(roots)}) and a numeric outcome. Roots may share an "
            "unmeasured common driver. Surgical interventions replace only named roots. "
            "Observational and visible_intervention rows disclose outcomes. Other rows "
            "seal their outcomes; counterfactual inputs are factual, so apply the "
            "intervention to those inputs before predicting. For other rows inputs "
            "are already post-intervention. The field changes the assignment distribution, "
            "not the outcome mechanism. Propose one compact executable concept and "
            "predict every listed case. Additional undisclosed cases will test the committed "
            "measurement and outcome model without feedback. Do not use case IDs as features.\n"
            "Evidence and prospective queries (JSON Lines):\n" + "\n".join(rows))


def generate_episode(key: bytes, namespace: str, family: str, index: int
                     ) -> tuple[dict[str, Any], dict[str, Any]]:
    if len(key) < 32 or not namespace or family not in FAMILIES or index < 0:
        raise ValueError("need a >=32-byte secret key, namespace, valid family and index")
    seed = _keyed(key, "episode", namespace, family, str(index))
    rng = random.Random(int.from_bytes(seed, "big"))
    episode_id = "e-" + _keyed(key, "id", namespace, family, str(index)).hex()[:24]
    mechanism = _mechanism(family, rng)
    roots = mechanism.roots
    natural: dict[str, dict[int, dict[str, float]]] = {"lab": {}, "field": {}}
    public_cases: list[dict[str, Any]] = []
    blind_cases: list[dict[str, Any]] = []
    used_interventions: set[tuple[tuple[str, float], ...]] = set()

    def add(split: str, env: str, blind: bool = False,
            intervention: dict[str, float] | None = None) -> None:
        unit = len(public_cases) + len(blind_cases)
        values = _natural(roots, env == "field", rng)
        natural[env][unit] = values
        if intervention is None:
            intervention = {}
            if split == "counterfactual":
                x = rng.choice(roots)
                intervention[x] = rng.choice([v for v in (-2, -1, 0, 1, 2) if v != values[x]])
            elif split == "sealed_intervention":
                # Novel interventions, disjoint from visible full-root interventions.
                # Select two or three roots and force at least one extrapolative value.
                while True:
                    xs = rng.sample(roots, rng.choice((2, 3)))
                    intervention = {x: rng.choice((-2, -1, 0, 1, 2)) for x in xs}
                    if not any(abs(v) == 2 for v in intervention.values()):
                        continue
                    signature = tuple(sorted(intervention.items()))
                    if signature not in used_interventions:
                        used_interventions.add(signature)
                        break
        scm = GeneratedEnvironment(env, mechanism, natural[env])
        after = scm.simulate(unit, intervention)
        inputs = values if split == "counterfactual" else {x: after[x] for x in roots}
        case_id = "c-" + _keyed(seed, "case", str(unit)).hex()[:16]
        row = {"case_id": case_id, "split": split, "environment": env, "unit_id": unit,
               "inputs": dict(inputs), "intervention": dict(intervention), "target": "outcome",
               "expected_value": after["outcome"], "tolerance": 1e-9}
        (blind_cases if blind else public_cases).append(row)

    for _ in range(8):
        add("observational", "lab")
    for intervention in _calibration(roots, rng):
        add("visible_intervention", "lab", intervention=intervention)
    for blind in (False, True):
        for split, count in zip(HIDDEN, (8, 6, 8) if not blind else (12, 12, 12), strict=True):
            for _ in range(count):
                add(split, "field" if split == "transport" else "lab", blind=blind)
    # Shuffle within each split so no row order encodes an intervention recipe.
    ordered = []
    for split in (*VISIBLE, *HIDDEN):
        rows = [r for r in public_cases if r["split"] == split]
        rng.shuffle(rows)
        ordered.extend(rows)
    public_cases = ordered
    rng.shuffle(blind_cases)
    public = {"schema_version": "0.1.0", "suite_version": VERSION, "id": episode_id,
              "domain": "synthetic structural causal model", "difficulty": "private",
              "input": _public_prompt(roots, public_cases)}
    secret = {"suite_version": VERSION, "id": episode_id, "public_digest": digest(public),
              "family": family, "mechanism": asdict(mechanism), "natural": {
                  env: {str(i): v for i, v in rows.items()} for env, rows in natural.items()},
              "cases": public_cases, "blind_cases": blind_cases, "error_scale": ERROR_SCALE}
    # Canonical JSON roundtrip ensures same Python types before/after serialization.
    return public, strict_json(canonical(secret))


def generate_suite(key: bytes, namespace: str, per_family: int,
                   families: tuple[str, ...] = FAMILIES
                   ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not 1 <= per_family <= 10000 or not families or len(set(families)) != len(families):
        raise ValueError("per_family must be in [1,10000] and families unique/nonempty")
    pairs = [generate_episode(key, namespace, family, i)
             for family in families for i in range(per_family)]
    random.Random(int.from_bytes(_keyed(key, "order", namespace), "big")).shuffle(pairs)
    public, secret = zip(*pairs, strict=True)
    if len({r["id"] for r in public}) != len(public):
        raise ValueError("episode ID collision")
    return list(public), list(secret)


def make_suite(directory: Path, per_family: int, namespace: str,
               families: tuple[str, ...], key_file: Path | None = None) -> dict[str, Any]:
    key = key_file.read_bytes() if key_file else secrets.token_bytes(32)
    public, secret = generate_suite(key, namespace, per_family, families)
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    # Never put this directory inside a public repo; defense in depth only.
    (directory / ".gitignore").write_text("*\n", encoding="utf-8")
    private_key = directory / "generation.key"
    fd = os.open(private_key, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(key)
    write_records(directory / "public.jsonl", public)
    write_records(directory / "secret.jsonl", secret)
    manifest = {"version": VERSION, "namespace": namespace, "episodes": len(public),
                "public_sha256": digest(public), "secret_commitment": digest(secret)}
    write_records(directory / "manifest.jsonl", [manifest])
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True, help="new private directory")
    p.add_argument("--per-family", type=int, default=20)
    p.add_argument("--namespace", required=True, help="unique partition/run label")
    p.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    p.add_argument("--key-file", type=Path, help="existing binary secret for reproduction")
    args = p.parse_args()
    print(canonical(make_suite(args.output, args.per_family, args.namespace,
                               tuple(args.families), args.key_file)))


if __name__ == "__main__":
    main()
