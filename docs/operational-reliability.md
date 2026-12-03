# Operational Reliability

## Purpose

This document describes the mechanisms that protect forecasting
availability, model consistency and controlled lifecycle execution.

The system separates operational failures from forecast-quality
degradation. An application failure does not automatically justify
model retraining, and a newly trained model does not automatically
replace a working serving release.

## Reliability Mechanisms

| Risk | Implemented protection |
|---|---|
| Invalid prediction input | Request and forecasting schema validation |
| Missing serving artifacts | Manifest and bundle validation |
| Corrupted release artifacts | Checksum verification |
| Incomplete release publication | Active-pointer update after successful publication |
| Failed serving reload | Retention of the previous working bundle |
| Unsuitable model candidate | Independent promotion guardrails |
| Repeated retraining | Cooldown and deterministic decision identity |
| Invalid training data | Ground-truth validation and retraining block |
| Unexpected training volume | Configured row-count safety limit |
| Monitoring persistence failure | Configurable failure policy |
| Concurrent AWS workflow mutations | Environment-specific concurrency groups |
| Broken application deployment | Independent application rollback |

These mechanisms reduce specific failure risks. They do not establish
uninterrupted availability or eliminate the need for operational review.

## Serving Failure Isolation

Application liveness and serving readiness are evaluated independently.

The API can remain live while forecasting is unavailable because
a complete serving bundle could not be loaded.

```mermaid
flowchart TD
    A[Running forecasting API] --> B[Load candidate serving bundle]
    B --> C{Bundle valid?}

    C -->|yes| D[Atomically replace active bundle]
    D --> E[Continue serving]

    C -->|no| F[Record reload error]
    F --> G{Previous valid bundle available?}
    G -->|yes| H[Retain previous bundle]
    H --> E
    G -->|no| I[Report not ready]

    class A infrastructure
    class B,D,F automation
    class C,G pending
    class H,I terracotta
    class E success

    classDef infrastructure fill:#E8F0ED,stroke:#8BA99E,color:#123B35
    classDef automation fill:#D8F3E8,stroke:#00866E,color:#123B35
    classDef success fill:#00866E,stroke:#006B58,color:#FFFFFF
    classDef terracotta fill:#F3E2DC,stroke:#BF735F,color:#633C32
    classDef pending fill:#FFF2D6,stroke:#C9A04A,color:#70591E
    linkStyle default stroke:#8BA99E,stroke-width:1.5px
```

The model manager validates a replacement bundle before swapping
the active in-memory reference.

A failed reload preserves an existing valid bundle and records
the latest reload error.

If no valid bundle is available, readiness and prediction requests
return HTTP `503`.

See [Serving releases](serving-releases.md) and
[Forecasting API](api.md) for the corresponding contracts.

## Release Consistency and Recovery

The model, forecasting state, store metadata and known calendar
are published together as an immutable serving release.

Release publication validates the artifact manifest and copied
checksums before updating the active pointer.

A failed publication leaves the previous active pointer unchanged
and attempts to clean up incomplete release artifacts.

Published releases must not be modified in place.

Recovery depends on preserving the complete previous release,
including its model and associated forecasting artifacts.

A registry model version alone is insufficient to reconstruct
the complete serving state.

### Registry and Release Alignment

Model registration, champion assignment and serving activation
are distinct operations.

The AWS registry-backed lifecycle includes compensating operations
to restore the previous champion alias when release activation fails.

MLflow and object storage are independent systems. Compensation
does not provide a distributed transaction.

If an operation fails between registry updates, pointer activation
and serving refresh, the actual state must be inspected before
retrying or rolling back.

A failed ECS refresh can leave the intended model release and
champion alias correctly activated while the running API still
requires recovery.

## Independent Application and Model Rollback

Application-image rollback and model-release rollback address
different failure modes.

| Failure | Appropriate recovery |
|---|---|
| Broken application image | Restore a compatible known-good application version |
| Invalid or unavailable model release | Restore a previous validated serving release |
| Failed in-memory reload | Retain the previous bundle and investigate the error |
| Registry and pointer inconsistency | Inspect and restore consistent desired state |
| ECS refresh failure | Verify the active pointer and retry serving refresh where appropriate |

Google Cloud supports application rollback through Cloud Run
revision traffic reassignment.

AWS supports application-image rollback through a previously
published ECR image digest.

Model rollback operates on immutable serving releases independently
of the application image.

A previous application version must remain compatible with
the active serving-release contract.

### Verified Recovery Behavior

| Recovery mechanism | Verification evidence |
|---|---|
| Cloud Run application-revision rollback | Live deployment, traffic restoration, readiness and inference |
| AWS model-release switch and rollback | Live registry alignment, ECS refresh, readiness and inference |
| MLflow task replacement | Registry metadata and model artifacts remained accessible |
| Failed in-process serving reload | Automated integration coverage |

Detailed cloud verification evidence is documented in
[Google Cloud architecture](gcp-architecture.md) and
[AWS architecture](aws-architecture.md).

The AWS application-image rollback workflow and automatic live API
refresh following quality-driven promotion have not yet been
verified end to end against the deployed environment.

## Controlled Retraining

Automated retraining uses validated evidence rather than reacting
directly to individual monitoring alerts.

Safety controls include:

- validation of delayed ground-truth batches;
- minimum and maximum training-data limits;
- cooldown after completed candidate training;
- persistent degradation and drift evidence;
- deterministic decision identity;
- processed-batch tracking;
- independent candidate promotion checks.

The configured row-count ceiling limits unexpected training
volume. It is not a monetary spending limit.

Blocked, skipped, duplicate or failed lifecycle runs do not
incorrectly mark new batches as successfully processed.

A completed candidate evaluation does not require promotion.

The current champion remains active when a candidate fails the
configured quality guardrails.

See [Retraining policy](retraining-policy.md) for the decision
order, thresholds and persisted lifecycle state.

## Monitoring Failure Behavior

Operational event logging, metrics and inference monitoring
serve different purposes and have separate failure boundaries.

Prediction event logging and metric recording are protected
against exceptions that would otherwise invalidate a successful
prediction response.

Inference monitoring persistence has a configurable
`fail_on_error` policy.

Depending on that policy, a storage failure is either logged
without failing the prediction or propagated to the caller.

Missing monitoring evidence must not be interpreted as zero
forecast error or successful model performance.

Performance-based retraining requires representative delayed
ground truth.

Stale evidence, missing labels and invalid monitoring artifacts
must be investigated rather than replaced with fabricated values.

See [Monitoring and SLOs](monitoring-and-slos.md) for the
monitoring contract and alert configuration.

## Lifecycle Notifications

Optional webhook notifications communicate lifecycle events to
external systems.

Notification delivery failures are logged.

The notification failure policy determines whether delivery
errors interrupt the underlying lifecycle.

Automatic notification retries are not implemented.

A failed notification does not by itself establish that training,
registration or promotion failed.

Operators should inspect the actual lifecycle result before
repeating a model operation.

## Infrastructure and Deployment Safety

The cloud implementations use versioned Terraform configuration,
immutable application images and keyless GitHub authentication.

Deployment planning is separated from infrastructure application.

Application and model changes are managed independently.

Deployment safety also depends on operational safeguards:

- selecting the intended cloud account and environment;
- reviewing infrastructure changes before applying them;
- preserving Terraform state and required recovery artifacts;
- avoiding concurrent deployment and lifecycle mutations;
- inspecting actual infrastructure state after a failed apply.

Terraform state must not be deleted to resolve deployment failures.

Active state locks must not be forcibly removed while another
operation is still running.

See the cloud architecture documents for provider-specific
deployment and teardown boundaries.

## Operational Verification

After a deployment, model activation or recovery operation,
the following checks provide a consistent acceptance baseline.

| Check | Expected evidence |
|---|---|
| Application liveness | Successful `/livez` response |
| Serving readiness | Successful `/readyz` response |
| Active release | Expected release identifier |
| Forecasting inference | Successful authenticated representative prediction |
| Application version | Expected revision or container image |
| Registry alignment | Expected champion model where applicable |
| Monitoring persistence | New inference records where enabled |
| Lifecycle evidence | Expected training and promotion status |

For monitoring or retraining incidents, also inspect ground-truth
availability, monitoring timestamps and persisted retraining state.

The exact verification sequence depends on the affected component
and deployment environment.

## Observed Operational Findings

The AWS MLflow reference deployment initially experienced an
out-of-memory termination during interactive UI access with
2 GiB of task memory.

The task memory allocation was increased to 4 GiB.

The subsequent deployment completed successfully and registry
access was verified.

This demonstrates the importance of validating runtime resource
requirements against actual component behavior.

It does not establish a sustained-load capacity limit or prove
that 4 GiB is sufficient for every workload.

## Operational Boundaries

The reference implementation includes recovery mechanisms and
automated safeguards, but is not a complete high-availability
production platform.

Important boundaries include:

- single-instance reference serving configurations;
- possible interruptions during cloud service replacement;
- no managed cloud monitoring stack;
- no persistent managed Prefect infrastructure;
- configuration-based rather than billing-based retraining budgets;
- no distributed transaction across MLflow and object storage;
- no verified disaster-recovery or backup-restoration benchmark;
- environment-specific security and capacity requirements.

Production workloads require appropriate resource sizing,
backup and restoration testing, access controls, monitoring
integration and workload-specific acceptance criteria.

## Related Documentation

- [Forecasting API](api.md)
- [Serving releases](serving-releases.md)
- [Retraining policy](retraining-policy.md)
- [Monitoring and SLOs](monitoring-and-slos.md)
- [Testing and evaluation](evaluation.md)
- [Google Cloud architecture](gcp-architecture.md)
- [AWS architecture](aws-architecture.md)