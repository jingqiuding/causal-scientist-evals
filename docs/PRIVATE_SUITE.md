# Private causal-scientist evaluation suite (v1)

The private suite generates fresh causal environments on the evaluator's machine. It uses the
public benchmark's executable concept cards and scorer. This guide covers generation, matched
inference runs, and evaluation of the committed responses.

## 1. Research question and experimental design

Does diversified post-training improve the causal utility of a collective research system,
relative to one post-trained checkpoint, when both the evidence and total inference-token
allowance are held fixed? Distinguish checkpoint diversity from merely taking more samples.

Let `k >= 2` be the number of diverse checkpoints. Evaluate three arms on **the same episode**:

| Arm | k draft slots | Final slot |
|---|---|---|
| `single_serial` | Same baseline checkpoint, sequential self-revision | Baseline synthesizes all drafts |
| `homogeneous_parallel` | Independent calls to the baseline checkpoint | Baseline synthesizes all drafts |
| `diverse_parallel` | One independent call per distinct post-trained checkpoint | One diverse checkpoint, assigned by episode seed, synthesizes all drafts |

“Parallel” denotes information independence, not simultaneous execution. The runner executes
calls serially for simplicity. All arms get exactly the same prompt rows and final-card
contract. Drafts have the same slot-level input and output caps; the final call also has an
identical cap across arms. A serial draft sees the preceding draft, while independent drafts
see no other draft. The final slot sees all draft notes and the original evidence. Each slot
gets a matched random seed across arms; arm execution order is randomized by episode.
No tool calls, external evidence, scoring feedback, retries, or additional sampling are allowed.

The requested contrast is `diverse_parallel - single_serial`. The pre-specified primary
contrast in the report is `diverse_parallel - homogeneous_parallel`, because it controls for
independent sampling and synthesis; the serial contrast is also reported. For a cleaner test
of draft diversity separate from the final checkpoint's ability, optionally configure the
**same distinct frozen readout checkpoint** in all three arms via `shared_readout`. It must
have the common architecture/tokenizer and must not have received experiment-specific
post-training. This is an operator attestation; the code cannot inspect its weights. With
that option, the serial baseline is a single research checkpoint plus a common frozen readout.
Run both readout designs on independent private evaluation suites if resources allow.

### Matching data and compute

* **Evaluation data:** exactly 27 disclosed outcomes and 22 prospective input/intervention
  rows per episode per arm. Every model slot receives the same evidence; repeated exposure
  is charged as input tokens. The additional blind rows never appear in any model prompt.
* **Post-training data:** declare actual training-example exposures (including repetitions)
  in per-checkpoint manifests. The baseline exposure multiset must exactly equal the sum of
  the diverse checkpoints' exposure multisets, keyed by content digest and token count.
  Matching total tokens alone would not ensure matching examples. This validation checks
  declared manifests, not actual training provenance, optimizer work, or weight lineage.
  Use a common initialization, architecture, tokenizer, preprocessing and training-token
  convention; additionally log optimization FLOPs and independently verify the manifests.
  To isolate diversity, pre-register how post-training differs (e.g. independently shuffled
  partitions or objectives), and repeat over independently trained checkpoint pools.
* **Inference compute proxy:** with draft input/output caps `I_d, O_d`, final caps `I_f, O_f`,
  each arm gets `B = k*(I_d + O_d) + I_f + O_f` logical tokens, exactly `k+1` scheduled calls.
  All prompt and completion tokens (including hidden reasoning tokens) count. Before dispatch
  the adapter must count exact formatted input tokens; generation is capped at the provider.
  Missing/mismatched usage, overflow, and backend exceptions fail closed, with no retries.
  Actual usage, unknown usage, and budget failures are logged. Equal caps are **not** equal
  realized token use or equal FLOPs: prefill, decode, caching and attention lengths differ.
  The report includes paired relative token gaps and fraction within 5% actual usage. Use
  a calibrated FLOP/latency measure and additional budget sweeps for stricter compute claims.

## 2. Generated environments

Each episode samples four opaque measured root names, a set of concept parents, nonzero
signed mechanism weights, one or more direct root-to-outcome effects, and an intercept.
The structural equations are

```
X = natural_exogenous_assignment(U)  # or surgical replacements of specified roots
Z = f(X_parents)
Y = intercept + signal_effect * Z + sum(direct_effect[x] * X[x])
```

The function families stay inside the original executable measurement vocabulary:

| Family | Concept f | Structural variation |
|---|---|---|
| `product2` | x1*x2 | two-way interaction |
| `product3` | x1*x2*x3 | three-way interaction |
| `sum2` | x1+x2 | additive combination |
| `difference2` | x1-x2 | ordered signed contrast |
| `threshold1` | 1[x1 > 0] | discontinuous single-root mechanism |

Parent subsets/order, direct paths, coefficients and opaque labels vary across episodes.
Lab roots share a binary common exogenous driver with independent flips; field roots are
independently sampled on {-2,-1,0,1,2}. The causal outcome mechanism is invariant across
these two environments. A unit's natural assignment is sampled once; interventions replace
only specified roots. Counterfactuals hold all other roots fixed. Each unit gets its own ID;
there is no modulo reuse. As the original scorer implements root substitution rather than
arbitrary graph propagation, all manipulable inputs are roots. This is a constrained SCM
family, not a general DAG generator or a benchmark for stochastic/latent outcome models.

| Split | Disclosed labeled rows | Prospective rows (inputs only) | Completely undisclosed rows |
|---|---:|---:|---:|
| Observational | 8 | 0 | 0 |
| Calibration interventions | 19 | 0 | 0 |
| Sealed interventions | 0 | 8 | 12 |
| Counterfactual | 0 | 6 | 12 |
| Transport | 0 | 8 | 12 |
| **Total** | **27** | **22** | **36** |

Calibration uses zero, signed singleton, and positive pair/triple interventions. Sealed
interventions force at least one extrapolative value and use non-repeating partial-intervention
signatures. Blind cases use fresh unit IDs; some discrete input vectors can recur naturally.
In particular, additive mechanisms are not uniquely identifiable as a latent mediator
rather than direct effects. Do not interpret exact prediction as proof of the latent ontology.
Reference-ontology agreement is reported separately as a generator-specific diagnostic.
The calibration design is intentionally identifiable in the small operator class; assess
ceiling effects on development suites before deciding whether to expand the class. The
benchmark is a controlled causal-reasoning proxy, not an end-to-end measure of AI alignment.

## 3. Local setup and usage

From the repository root, install the package and its test dependencies with Python 3.11 or later.

```bash
python -m pip install -e ".[dev]"
python -m pytest tests/test_private_suite.py tests/test_private_runner.py tests/test_private_score.py
```

### A. Generate the evaluator's private suite

From a trusted evaluator host/account, choose a **new directory outside the repository**:

```bash
python -m causal_scientist_evals.private_suite \
  --output "$HOME/causal-private-eval-v1" \
  --namespace eval-v1 --per-family 20
```

This creates 100 episodes (20 per family), 8,500 total SCM cases (4,900 prompt rows and
3,600 wholly blind rows). No model is invoked. The files are:

* `public.jsonl`: agent-visible prompts only; the name means safe to provide to the
  experiment worker, **not** safe to publish the held-out evidence publicly.
* `secret.jsonl`: generator mechanisms, unit assignments, targets, blind cases; evaluator only.
* `generation.key`: 256-bit random key generated using the OS; evaluator only.
* `manifest.jsonl`: counts and canonical SHA-256 commitments for both record lists.

The generator derives per-episode seeds and IDs using HMAC-SHA256 over the private key,
namespace, family, and index. The generated directory is owner-only on POSIX; generated
files use exclusive creation and mode 0600. The directory has a defensive `.gitignore`.
File modes and a gitignore are **not a security boundary**: use a separate evaluator
account/container and copy **only** `public.jsonl` to the worker. Store the key securely.
Do not expose the evaluator filesystem, generator key, target files or scorer to the model or
provider-facing process. Do not repeatedly tune on the final suite. Use a separate key and
namespace for development. Reproduction requires the same key, version, namespace, family
order, per-family count and compatible Python PRNG implementation; `--key-file` accepts an
existing raw binary key. `--families` selects a subset. Publish the commitments to a trusted
internal log before evaluation (do not publish the suite itself). The hash is an integrity
commitment, not a proof of evaluator isolation or unbiased selection.

### B. Prepare checkpoints, manifests and backend

Copy `examples/private_experiment.example.json` to a private configuration path and replace
all placeholders. Manifests are paths relative to the config file and contain JSON arrays:

```json
[
  {"example_sha256": "<64 lowercase hex characters>", "tokens": 125, "repetitions": 2}
]
```

The example above is a **format illustration**, not an actual training record. Hash a
canonical representation of the actual tokenized training example, including any supervision
or template that constitutes the example. Count repeated exposures. If checkpoints A and B
see disjoint partitions, the baseline manifest must equal their union including repetitions.
If both see the same example, the baseline must see it the combined number of times. Ensure
all post-training data is independent of the private evaluation key and instances. The
extension does not train checkpoints or verify their training history.

Implement the `Backend` protocol in `private_runner.py` for your chosen inference runtime:

```python
from causal_scientist_evals.private_runner import Backend, Completion

# Your trusted adapter provides:
# count_input_tokens(checkpoint, messages, settings) -> int
# complete(checkpoint, messages, *, max_output_tokens, seed, settings) -> Completion
# Completion(text, input_tokens, output_tokens)
# make_backend() -> Backend
```

The adapter is intentionally not tied to a provider. Exact token preflight must use the
actual chat template, including role markers, special tokens and generation prefix. Set
provider generation caps, disable retries/tools/implicit best-of and charge all generated
reasoning and output tokens. Return authoritative usage; do not estimate it from text. For
local inference, use actual input and generated sequence lengths (including special tokens).
The adapter must have no hidden calls or out-of-band memory of other episodes/arms. This
protocol is a trusted contract: a malicious adapter can lie. The fake backend in tests is
solely a test double and must never be used as an inference backend. No real provider adapter
or checkpoint was supplied or run here.

### C. Run only on the evidence, then freeze responses

On the isolated worker, with only public prompts and the private experiment configuration:

```bash
python -m causal_scientist_evals.private_runner \
  --public /worker/evidence/public.jsonl \
  --config /worker/config/experiment.json \
  --backend your_backend:make_backend \
  --output /worker/results/commit.jsonl
```

Record the printed commitment SHA-256 externally before permitting the evaluator to score.
The run produces one response or recorded failure per episode per arm, plus slot traces,
checkpoint IDs, matched-training manifest digests and usage counters. It writes once, without
overwrite. No model scores are returned by the runner. For long experiments, protect the
worker from interruption; the current runner accumulates the entire experiment in memory
and does not yet implement crash-resume or per-episode durable checkpoints.

### D. Score on the isolated evaluator

```bash
python -m causal_scientist_evals.private_score \
  --suite "$HOME/causal-private-eval-v1" \
  --commit /evaluator/incoming/commit.jsonl \
  --expected-commit-sha256 "$RECORDED_COMMIT_SHA256" \
  --output /evaluator/results/report.jsonl
```

Verify the original manifest externally too. The scorer checks public/secret/response
alignment, complete pairing, content hashes and successful slot budgets. It reconstructs
original `EvaluationCase`, `CausalBenchmark`, `ConceptGroundTruth`, and concept-proposal
classes and uses the original `score_proposal`/`derived_prediction` implementation. It
recomputes all targets from the saved structural mechanism. Cards must provide an executable
measurement, model and consistent predictions for all 49 announced cases. The primary
metric executes the **committed** concept and outcome model on the unseen 36 cases, not
on extra predictions supplied by the agent. Custom code, lookups, case-ID features and
variable shadowing are rejected. Non-executable cards and recorded budget/backend failures
score zero. The original prototype composite remains a secondary metric.

For each hidden split, mean the per-case utility
`max(0, 1 - max(0, abs(prediction - outcome) - tolerance) / 8)`.
The episode's blind utility is the unweighted mean of the three split utilities. Also report
exact-match rate, MAE for valid cards, original score components, valid-card rate and backend
failures. Compare arm utility with **paired episode differences** and family-stratified
bootstrap percentile intervals; never treat individual rows as independent replicates.
The intervals condition on the checkpoint pool, not independent post-training runs. A
positive paired difference is evidence for the particular intervention and sampled models,
not a general claim about diversity. Keep the report evaluator-private until the study is
frozen, and do not feed blind outcomes or reports into a repeated run on the same suite.

## 4. What the tests check

Tests exercise all five mechanisms, private-key and namespace separation, visibility of outcomes,
and same-unit counterfactuals. The runner tests check declared training exposures, the three
drafting schedules, and accounting for failed calls. Scorer tests execute oracle cards and altered
cards against the blind cases, verify paired aggregation, and cover the original 26-case oracle.

For the full test suite, including the Inspect adapter, run:

```bash
python -m pip install -e ".[dev,inspect]"
python -m pytest
```
