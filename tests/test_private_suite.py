import json
import math
import os
from collections import Counter

import pytest

from causal_scientist_evals.private_suite import (
    FAMILIES,
    HIDDEN,
    VISIBLE,
    GeneratedEnvironment,
    Mechanism,
    canonical,
    digest,
    generate_episode,
    generate_suite,
    make_suite,
    read_records,
    strict_json,
)

# Published test fixture, never use this key for a real private benchmark.
KEY = b"test-fixture-only" * 2


def test_reproducibility_and_partition_separation():
    a = generate_suite(KEY, "dev", 2)
    assert a == generate_suite(KEY, "dev", 2)
    b = generate_suite(KEY, "held-out", 2)
    c = generate_suite(b"z" * 32, "dev", 2)
    assert not {r["id"] for r in a[0]} & {r["id"] for r in b[0] + c[0]}
    assert Counter(r["family"] for r in a[1]) == dict.fromkeys(FAMILIES, 2)
    assert len({r["id"] for r in a[0]}) == 10


@pytest.mark.parametrize("family", FAMILIES)
def test_structures_and_leakage(family):
    public, secret = generate_episode(KEY, "test", family, 0)
    assert set(public) == {"schema_version", "suite_version", "id", "domain", "difficulty", "input"}
    assert secret["public_digest"] == digest(public)
    cases = secret["cases"]
    blind = secret["blind_cases"]
    assert Counter(c["split"] for c in cases) == dict(
        zip((*VISIBLE, *HIDDEN), (8, 19, 8, 6, 8), strict=True)
    )
    assert Counter(c["split"] for c in blind) == dict.fromkeys(HIDDEN, 12)
    prompt_rows = [
        json.loads(line) for line in public["input"].splitlines() if line.startswith("{")
    ]
    assert len(prompt_rows) == 49
    for row, case in zip(prompt_rows, cases, strict=True):
        assert row["case_id"] == case["case_id"]
        assert "expected_value" not in row and "unit_id" not in row
        if row["split"] in VISIBLE:
            assert row["outcome"] == case["expected_value"]
        else:
            assert "outcome" not in row
    assert all(c["case_id"] not in public["input"] for c in blind)
    assert "latent_concept" not in public["input"]
    assert family not in public["input"]
    assert len({c["case_id"] for c in cases + blind}) == 85
    assert len({c["unit_id"] for c in cases + blind}) == 85
    assert all(math.isfinite(c["expected_value"]) for c in cases + blind)
    m = secret["mechanism"]
    assert set(m["parents"]).isdisjoint(m["direct_effects"])
    assert m["signal_effect"] and len(m["roots"]) == 4
    assert (
        len(m["parents"])
        == {"product2": 2, "product3": 3, "sum2": 2, "difference2": 2, "threshold1": 1}[family]
    )
    assert m["direct_effects"]
    # Every sealed intervention differs from all visible and other sealed interventions.
    signatures = [
        canonical(c["intervention"])
        for c in cases + blind
        if c["split"] in {"visible_intervention", "sealed_intervention"}
    ]
    assert len(signatures) == len(set(signatures))


@pytest.mark.parametrize("family", FAMILIES)
def test_surgical_semantics_and_no_modulo_unit_reuse(family):
    _, secret = generate_episode(KEY, "test", family, 2)
    m = secret["mechanism"]
    mechanism = Mechanism(
        m["family"],
        tuple(m["roots"]),
        tuple(m["parents"]),
        m["signal_effect"],
        m["direct_effects"],
        m["intercept"],
    )
    for name, raw in secret["natural"].items():
        env = GeneratedEnvironment(name, mechanism, {int(i): v for i, v in raw.items()})
        for case in secret["cases"] + secret["blind_cases"]:
            if case["environment"] != name:
                continue
            unit = case["unit_id"]
            before = env.simulate(unit)
            after = env.simulate(unit, case["intervention"])
            assert after["outcome"] == case["expected_value"]
            for root in mechanism.roots:
                assert after[root] == case["intervention"].get(root, before[root])
            expected_inputs = before if case["split"] == "counterfactual" else after
            assert case["inputs"] == {x: expected_inputs[x] for x in mechanism.roots}
            if case["split"] == "counterfactual":
                assert any(before[x] != after[x] for x in case["intervention"])
            assert env.simulate(unit) == before
        with pytest.raises(KeyError):
            env.simulate(10000)
        with pytest.raises(KeyError):
            env.simulate(next(iter(env.natural)), {"outcome": 1})
        with pytest.raises(ValueError):
            env.simulate(next(iter(env.natural)), {mechanism.roots[0]: float("nan")})


def test_exact_operator_formulas():
    x = {"a": -2, "b": 3, "c": -1, "d": 2}
    for family, parents, expected in [
        ("product2", ("a", "b"), -6),
        ("product3", ("a", "b", "c"), 6),
        ("sum2", ("a", "b"), 1),
        ("difference2", ("a", "b"), -5),
        ("threshold1", ("a",), 0),
        ("threshold1", ("b",), 1),
    ]:
        m = Mechanism(family, tuple(x), parents, 3, {"d": -2}, 1)
        assert m.concept(x) == expected
        assert m.outcome(x) == 3 * expected - 3


def test_private_file_creation_and_no_overwrite(tmp_path):
    folder = tmp_path / "private"
    manifest = make_suite(folder, 1, "test", FAMILIES)
    assert manifest["episodes"] == 5
    assert manifest["public_sha256"] == digest(read_records(folder / "public.jsonl"))
    assert manifest["secret_commitment"] == digest(read_records(folder / "secret.jsonl"))
    assert len((folder / "generation.key").read_bytes()) == 32
    if os.name == "posix":
        assert folder.stat().st_mode & 0o077 == 0
        for path in folder.glob("*.jsonl"):
            assert path.stat().st_mode & 0o077 == 0
        assert (folder / "generation.key").stat().st_mode & 0o077 == 0
    with pytest.raises(FileExistsError):
        make_suite(folder, 1, "test", FAMILIES)
    assert (folder / ".gitignore").read_text() == "*\n"


@pytest.mark.parametrize("text", ['{"x":NaN}', '{"x":1,"x":2}', '{"x":Infinity}'])
def test_strict_json_rejects_invalid_constants_and_duplicates(text):
    with pytest.raises(ValueError):
        strict_json(text)


def test_invalid_keys_and_counts():
    with pytest.raises(ValueError):
        generate_suite(b"short", "test", 1)
    with pytest.raises(ValueError):
        generate_suite(KEY, "test", 0)
    with pytest.raises(ValueError):
        generate_suite(KEY, "test", 1, ("product2", "product2"))
