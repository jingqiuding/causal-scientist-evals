import copy
from dataclasses import replace

import pytest

from causal_scientist_evals.private_runner import (
    ARMS,
    Budget,
    Checkpoint,
    Completion,
    Experiment,
    read_commit,
    run_arm,
    run_experiment,
    validate_public,
    validate_training_data,
    write_commit,
)
from causal_scientist_evals.private_suite import canonical, generate_suite


@pytest.fixture
def experiment(tmp_path):
    def model(name, examples):
        path = tmp_path / f"{name}.json"
        path.write_text(
            canonical(
                [{"example_sha256": x * 64, "tokens": 25, "repetitions": 2} for x in examples]
            )
        )
        return Checkpoint(name, "base-v1", "tok-v1", f"post-train-{name}", str(path))

    return Experiment(
        model("single", "ab"),
        (model("diverse-a", "a"), model("diverse-b", "b")),
        Budget(20000, 2000, 24000, 6000),
        {"temperature": 0.7},
        7,
    )


@pytest.fixture
def public():
    return generate_suite(b"x" * 32, "fixture", 1, ("product2",))[0]


class FakeBackend:
    """Test double only: no model inference or empirical model result."""

    def __init__(self, *, overspend=False, fail=False, mismatch=False):
        self.calls = []
        self.overspend = overspend
        self.fail = fail
        self.mismatch = mismatch

    def count_input_tokens(self, checkpoint, messages, settings):
        return sum(len(m["content"].split()) for m in messages) + 5

    def complete(self, checkpoint, messages, *, max_output_tokens, seed, settings):
        self.calls.append((checkpoint, messages, max_output_tokens, seed, settings))
        if self.fail:
            raise RuntimeError("test-only failure")
        input_tokens = self.count_input_tokens(checkpoint, messages, settings)
        return Completion(
            "fixture note",
            input_tokens + int(self.mismatch),
            max_output_tokens + 1 if self.overspend else 3,
        )


def test_matched_exposure_multiset(experiment):
    result = validate_training_data(experiment)
    assert result["declared_exposure_multisets_equal"]
    assert result["training_tokens_per_arm"] == 100
    assert result["example_exposures_per_arm"] == 4
    assert result["unique_examples_per_arm"] == 2
    bad = replace(
        experiment,
        diverse=(
            replace(experiment.diverse[0], training_manifest=experiment.baseline.training_manifest),
            experiment.diverse[1],
        ),
    )
    with pytest.raises(ValueError, match="exposure mismatch"):
        validate_training_data(bad)


def test_model_architecture_and_posttraining_validation(experiment):
    with pytest.raises(ValueError, match="common base"):
        replace(
            experiment,
            diverse=(replace(experiment.diverse[0], tokenizer="other"), experiment.diverse[1]),
        )
    with pytest.raises(ValueError, match="distinct"):
        replace(experiment, diverse=(experiment.diverse[0], experiment.diverse[0]))
    with pytest.raises(ValueError, match="distinct post-training"):
        replace(
            experiment,
            diverse=(
                replace(experiment.diverse[0], post_training=experiment.diverse[1].post_training),
                experiment.diverse[1],
            ),
        )
    with pytest.raises(ValueError, match="harness-owned"):
        replace(experiment, settings={"max_tokens": 1000})


def test_equal_caps_and_correct_topology(experiment, public):
    all_results = []
    calls_by_arm = {}
    for arm in ARMS:
        backend = FakeBackend()
        result = run_arm(public[0], experiment, arm, backend)
        all_results.append(result)
        calls_by_arm[arm] = backend.calls
        assert result["status"] == "ok" and result["usage_complete"]
        assert result["calls_dispatched"] == 3
        assert result["actual_total_tokens"] == sum(
            t["input_tokens"] + t["output_tokens"] for t in result["trace"]
        )
        assert result["actual_total_tokens"] <= result["budget_cap_tokens"]
        assert all(public[0]["input"] in call[1][1]["content"] for call in backend.calls)
        assert [c[2] for c in backend.calls] == [2000, 2000, 6000]
        assert "fixture note" in backend.calls[-1][1][1]["content"]
        assert all(c[-1] == experiment.settings for c in backend.calls)
    assert len({r["budget_cap_tokens"] for r in all_results}) == 1
    assert len({tuple(t["seed"] for t in r["trace"]) for r in all_results}) == 1
    assert [c[0] for c in calls_by_arm["single_serial"]] == ["single"] * 3
    assert [c[0] for c in calls_by_arm["homogeneous_parallel"]] == ["single"] * 3
    assert [c[0] for c in calls_by_arm["diverse_parallel"][:2]] == ["diverse-a", "diverse-b"]
    assert calls_by_arm["diverse_parallel"][-1][0] in {"diverse-a", "diverse-b"}
    assert "fixture note" in calls_by_arm["single_serial"][1][1][1]["content"]
    assert "fixture note" not in calls_by_arm["homogeneous_parallel"][1][1][1]["content"]
    assert "fixture note" not in calls_by_arm["diverse_parallel"][1][1][1]["content"]
    # Parallel arms use identical per-slot prompts before any outputs differ.
    assert [c[1] for c in calls_by_arm["homogeneous_parallel"]] == [
        c[1] for c in calls_by_arm["diverse_parallel"]
    ]


def test_shared_frozen_readout(experiment, public):
    experiment = replace(experiment, shared_readout="frozen-base")
    for arm in ARMS:
        backend = FakeBackend()
        run_arm(public[0], experiment, arm, backend)
        assert backend.calls[-1][0] == "frozen-base"


def test_prompt_overflow_never_dispatches(experiment, public):
    backend = FakeBackend()
    result = run_arm(public[0], replace(experiment, budget=Budget(1, 5, 1, 5)), ARMS[0], backend)
    assert result["status"] != "ok" and result["completion"] is None
    assert result["calls_dispatched"] == 0 and not backend.calls


@pytest.mark.parametrize("kwargs", [{"overspend": True}, {"mismatch": True}, {"fail": True}])
def test_budget_or_backend_failure_is_fail_closed_no_retry(experiment, public, kwargs):
    backend = FakeBackend(**kwargs)
    result = run_arm(public[0], experiment, ARMS[0], backend)
    assert result["status"] == "budget_or_backend_failure" and result["completion"] is None
    assert len(backend.calls) == 1
    if kwargs.get("fail"):
        assert not result["usage_complete"] and result["actual_total_tokens"] is None
        assert result["reserved_tokens_dispatched"] == 22000


def test_commit_roundtrip_and_tamper(experiment, public, tmp_path):
    header, results = run_experiment(public, experiment, FakeBackend())
    assert len(results) == 3 and {r["arm"] for r in results} == set(ARMS)
    assert all(r["episode_id"] == public[0]["id"] for r in results)
    assert "training_manifest" not in canonical(header)
    path = tmp_path / "commit.jsonl"
    sha = write_commit(path, header, results)
    loaded_header, loaded_results, loaded_sha = read_commit(path)
    assert canonical(loaded_header) == canonical(header)
    assert loaded_results == results and loaded_sha == sha
    with pytest.raises(FileExistsError):
        write_commit(path, header, results)
    path.write_text(path.read_text().replace("fixture note", "other note", 1))
    with pytest.raises(ValueError, match="modified"):
        read_commit(path)


def test_public_only_validation(public):
    bad = copy.deepcopy(public)
    bad[0]["sealed_target"] = {"label": 3}
    with pytest.raises(ValueError, match="public-only"):
        validate_public(bad)
    with pytest.raises(ValueError, match="duplicate"):
        validate_public(public + public)
