# Retraining Policy

## Purpose

Automated retraining should respond to meaningful evidence without
creating an uncontrolled training loop.

The system separates four concerns:

1. refresh monitoring evidence;
2. collect normalized retraining signals;
3. decide whether a candidate may be trained;
4. independently evaluate whether the candidate may replace the champion.

Retraining does not imply promotion, and promotion does not bypass
serving-release validation.

## Policy Actions

The policy returns one of three actions:

| Action | Meaning |
|---|---|
| `block` | Training is prevented because a safety or resource condition failed |
| `skip` | Training is currently unnecessary or temporarily suppressed |
| `train_candidate` | A new challenger may be trained and evaluated |

The immutable `RetrainingDecision` records the selected action,
a stable decision ID, reasons, trigger types and normalized evidence.

## Evidence Model

The policy consumes `RetrainingSignals` instead of accessing files
or external services directly.

The collected evidence includes:

- dataset version and validated ground-truth batch identifiers;
- new training-row count and configured data requirements;
- data-quality result;
- persistent performance degradation;
- persistent feature drift;
- cooldown and retraining-budget availability;
- scheduled-refresh status;
- elapsed time since the latest completed training;
- latest performance and drift window timestamps;
- detailed evaluation reasons.

Separating evidence collection from policy evaluation makes
decisions deterministic and directly testable.

See [Monitoring and SLOs](monitoring-and-slos.md) for the monitoring
metrics and signal thresholds.

## Decision Order

```mermaid
flowchart TD
    A[Collected signals] --> B{Data quality valid?}
    B -->|no| C[Block]
    B -->|yes| D{Budget available?}
    D -->|no| C
    D -->|yes| E{Cooldown active?}
    E -->|yes| F[Skip]
    E -->|no| G{Enough new rows?}
    G -->|no| F
    G -->|yes| H{Any valid trigger?}
    H -->|no| F
    H -->|yes| I[Train candidate]

    class A infrastructure
    class B,D,E,G,H pending
    class C terracotta
    class F infrastructure
    class I success

    classDef infrastructure fill:#E8F0ED,stroke:#8BA99E,color:#123B35
    classDef success fill:#00866E,stroke:#006B58,color:#FFFFFF
    classDef terracotta fill:#F3E2DC,stroke:#BF735F,color:#633C32
    classDef pending fill:#FFF2D6,stroke:#C9A04A,color:#70591E
    linkStyle default stroke:#8BA99E,stroke-width:1.5px
```

The policy evaluates conditions in the following order:

1. block when ground-truth data quality fails;
2. block when the retraining budget is unavailable;
3. skip while the cooldown is active;
4. skip when insufficient new training rows are available;
5. authorize training when a scheduled refresh is due;
6. authorize training when forecast degradation is persistent;
7. authorize training when feature drift is persistent;
8. otherwise skip.

Multiple trigger types can be recorded for the same candidate run.

## Ground-Truth Validation and Deduplication

The signal collector reads batches matching:

```text
data/raw/new_batches/ground_truth_*.csv
```

The configured storage abstraction resolves the corresponding local
or cloud-storage location.

Every batch is validated using the normal training-data validation rules.

A content-based batch identifier is derived from the raw file bytes:

```text
gt-<first-20-characters-of-sha256>
```

Previously processed batch identifiers are stored in the retraining state.

Rows count as new training data only when their batch was not recorded
by a previous successful retraining lifecycle.

The dataset version is derived from the sorted set of available
batch identifiers.

Renaming an unchanged file therefore does not create a new training batch.

If any batch fails validation, the policy blocks retraining.

## Stable Decision Identity

Each retraining decision receives an identifier derived from:

- dataset version;
- performance and drift window timestamps;
- new training-row count;
- performance-degradation and feature-drift status;
- ground-truth batch identifiers;
- scheduled-refresh status.

The normalized values are serialized deterministically and hashed
using SHA-256.

The first 16 hexadecimal characters form an identifier such as:

```text
retrain-0123456789abcdef
```

Wall-clock timestamps and free-text reasons are excluded.

The same defining evidence therefore produces the same decision ID.

Before starting training, the service checks whether the decision
was already completed successfully.

A repeated completed decision returns `duplicate` rather than
launching the same training lifecycle again.

## Retraining Guardrails

The development configuration uses the following limits:

| Guardrail | Configured value |
|---|---:|
| Minimum new training rows | 500 |
| Maximum new training rows | 1,000,000 |
| Cooldown | 168 hours |
| Scheduled refresh interval | 168 hours |

### Training Data Limits

Insufficient new data returns `skip`, even when performance
degradation or feature drift is present.

Exceeding the configured maximum training volume returns `block`.

The upper limit acts as a row-count-based resource guard rather
than a monetary spending limit.

### Cooldown

The cooldown starts after a successfully completed candidate-training
lifecycle.

It applies even when the candidate was evaluated but not promoted.

This prevents repeated expensive training solely because the active
champion remained unchanged.

### Scheduled Refresh

A scheduled refresh becomes due when the configured interval since
the latest completed training has elapsed.

During bootstrap, the signal collector can fall back to the creation
time of the active serving release.

Missing, invalid or future-dated timestamps do not force retraining.

Scheduled refresh remains subject to data-quality, budget, cooldown
and minimum-data requirements.

## Persisted Retraining State

Successful candidate training persists lifecycle state in:

```text
data/monitoring/retraining_state.json
```

The state records:

- schema version and last decision ID;
- latest retraining timestamp;
- selected action, trigger types and reasons;
- dataset version and monitoring-window timestamps;
- candidate MLflow run ID;
- promotion result;
- processed ground-truth batch identifiers.

State is written after successful completion of the training lifecycle.

Blocked, skipped, duplicate or failed runs do not incorrectly mark
batches as successfully processed.

For the AWS lifecycle, successful completion also includes the
required serving-refresh hook when applicable.

## Automated Execution

The same retraining policy is used across local execution,
Prefect orchestration and the AWS lifecycle.

### Prefect Deployment

The declarative deployment is defined in `prefect.yaml`.

| Setting | Value |
|---|---|
| Deployment | `mlops-sales-forecasting-auto-retraining/auto-retraining` |
| Schedule | `0 3 * * *` |
| Time zone | `Europe/Berlin` |
| Work pool | `local-process-pool` |
| Work queue | `default` |

The deployment evaluates the policy daily at 03:00 local time.

A scheduled invocation does not imply that a model will be trained.

Each cycle refreshes monitoring evidence, collects normalized signals,
evaluates the policy and checks for duplicate decisions before
starting an authorized training lifecycle.

![Completed Prefect model lifecycle runs](images/prefect-lifecycle-runs.png)

### AWS Execution

The AWS lifecycle exposes the `auto-retrain` operation through
[`lifecycle-aws.yml`](../.github/workflows/lifecycle-aws.yml).

The provided schedule is opt-in and evaluates the development
environment daily at 05:00 UTC when enabled.

The Fargate task reuses the shared monitoring, retraining and
promotion services with S3-backed application storage.

Manual monitoring refresh and cooldown behavior have been verified
on AWS. Daily scheduled cloud execution has not yet been verified.

See [AWS architecture](aws-architecture.md) for infrastructure
and execution details.

### Lifecycle Status

| Status | Meaning |
|---|---|
| `blocked` | A safety or resource condition prevents training |
| `skipped` | No eligible training decision |
| `duplicate` | The same decision was already completed |
| `retrained` | Candidate-training lifecycle completed |

A `retrained` status does not imply successful champion promotion.

## Independent Promotion Policy

`train_candidate` authorizes candidate training, not champion replacement.

When an existing champion is available, both models are evaluated
on the same validation dataset.

The development promotion configuration uses the following guardrails:

| Guardrail | Requirement |
|---|---:|
| Minimum validation rows | 1,000 |
| Minimum rows per required segment | 100 |
| Minimum relative RMSE improvement | 0.5% |
| Maximum RMSE regression per required segment | 2% |
| Maximum increase in absolute bias | 100 |

The required evaluation segments are promotion and non-promotion rows.

An approved candidate must additionally produce a complete validated
serving release before serving activation.

Candidates that do not satisfy the promotion requirements remain
recorded in MLflow without replacing the active serving release.

![MLflow registry with champion and candidate model versions](images/mlflow-model-registry.png)

The registry retains candidate history and model lineage.

The champion alias identifies the approved model version, while
the active serving release identifies the complete inference bundle.

See [Serving releases](serving-releases.md) for release publication
and activation behavior.

See [Testing and evaluation](evaluation.md) for the controlled
lifecycle experiment and observed promotion outcomes.

## Operational Boundaries

The retraining and promotion thresholds are reference configuration
values rather than universally applicable forecasting standards.

The policy depends on sufficient representative ground truth and
reliable monitoring evidence.

Missing labels cannot establish forecast-quality degradation.

The row-count budget does not enforce actual cloud spending limits.

Scheduled execution does not bypass the retraining guardrails.

Automatic live serving refresh following a quality-driven promotion
requires separate cloud verification.

Customer-specific implementations require calibrated thresholds,
appropriate validation datasets and operational resource limits.

See [Operational reliability](operational-reliability.md) for
failure isolation, recovery behavior and lifecycle safeguards.

## Related Documentation

- [System architecture](architecture.md)
- [Local development](local-development.md)
- [Monitoring and SLOs](monitoring-and-slos.md)
- [Serving releases](serving-releases.md)
- [Testing and evaluation](evaluation.md)
- [Operational reliability](operational-reliability.md)
- [AWS architecture](aws-architecture.md)