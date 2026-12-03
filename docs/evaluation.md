# Testing and Evaluation

## Purpose

This document describes how forecasting quality, model adaptation and
operational correctness are evaluated.

The evaluation separates three concerns:

- forecast accuracy on chronological validation data;
- controlled model adaptation under changing data conditions;
- technical correctness of training, serving and lifecycle operations.

The objective is not only to train an accurate model, but also to
demonstrate when retraining is beneficial and prevent unsuitable
candidates from replacing the active champion.

## Dataset and Forecasting Task

The reference implementation uses the Rossmann Store Sales dataset,
which contains daily retail sales, store characteristics, promotions,
holidays and store availability.

The forecasting task estimates daily sales for individual stores.

The XGBoost model uses:

- calendar and temporal features;
- historical sales lags;
- rolling sales statistics;
- store characteristics;
- promotion information;
- competition-related features;
- holiday information.

The model is trained using a `log1p` target transformation.
Predictions are transformed back to the original sales scale before
evaluation.

Raw dataset files are excluded from version control.

## Validation Strategy

### Chronological Evaluation

Training and validation data are separated chronologically rather
than through random row sampling.

This reflects the temporal nature of forecasting and prevents future
observations from becoming ordinary training samples for earlier
validation dates.

The feature pipeline constructs historical forecasting features from
available historical observations.

During lifecycle simulation, predictions are generated before their
corresponding delayed ground truth is modified and persisted.

### Evaluation Metrics

| Metric | Purpose |
|---|---|
| RMSE | Primary forecast-quality metric, sensitive to larger errors |
| MAE | Average absolute forecast error |
| Bias | Detects systematic overprediction or underprediction |
| Segment RMSE | Evaluates forecast quality across business-relevant groups |
| Evaluated rows | Provides context for metric reliability |

Metrics are calculated on the original sales scale.

Promotion and non-promotion observations are evaluated separately.

This prevents an overall improvement from hiding substantial
performance degradation within an important business segment.

## Candidate Evaluation and Promotion

A newly trained candidate does not automatically replace the active
champion.

When an existing champion is available, both models are evaluated
against the same candidate validation dataset.

The configured promotion policy evaluates:

- overall forecast-quality improvement;
- sufficient validation coverage;
- performance within required business segments;
- changes in systematic forecast bias.

An approved candidate must additionally produce a complete validated
serving release before it can become active in the serving system.

Candidates that do not satisfy the configured policy remain recorded
in MLflow without replacing the active serving release.

See [Retraining policy](retraining-policy.md) for the concrete
thresholds and decision rules.

## Controlled Lifecycle Experiment

### Objective

The lifecycle experiment evaluates whether monitoring-driven
retraining and gated model promotion can improve forecasting quality
when the relationship between input features and sales changes.

Two matched scenarios are compared:

| Scenario | Behavior |
|---|---|
| Static champion | Retains the initial model without retraining |
| Managed lifecycle | Evaluates retraining evidence and promotes eligible candidates |

Both scenarios restore the same initial baseline and use isolated
simulation workspaces.

The comparison uses the same simulated dates and ground-truth
modification rules.

### Concept Drift Scenario

The experiment introduces a gradual reduction in promotional
effectiveness.

Beginning on simulation day 20, promotional ground-truth sales are
reduced linearly over 14 days until they reach 75% of their original
value.

Non-promotional ground-truth sales remain unchanged.

The promotion calendar is not modified.

This represents controlled concept drift: the relationship between
promotion-related input features and observed sales changes without
directly changing the promotion feature itself.

The scenario does not represent an observed change in the real
Rossmann business.

### Delayed Ground Truth

Each simulated day follows a controlled observation and evaluation
sequence.

```mermaid
flowchart TD
    A[Current active model] --> B[Generate forecasts]
    B --> C[Record predictions]
    C --> D[Apply controlled ground-truth scenario]
    D --> E[Persist delayed ground truth]
    E --> F[Refresh performance and drift evidence]
    F --> G{Managed lifecycle enabled?}
    G -->|no| H[Retain static champion]
    G -->|yes| I[Evaluate retraining policy]
    I --> J{Training authorized?}
    J -->|no| K[Retain champion]
    J -->|yes| L[Train and evaluate candidate]
    L --> M{Promotion approved?}
    M -->|no| K
    M -->|yes| N[Activate new champion]
    H --> O[Next simulation day]
    K --> O
    N --> O
    O --> A

    class A,C,E infrastructure
    class B,D,F,I,L,O automation
    class G,J,M pending
    class H,K terracotta
    class N success

    classDef infrastructure fill:#E8F0ED,stroke:#8BA99E,color:#123B35
    classDef automation fill:#D8F3E8,stroke:#00866E,color:#123B35
    classDef success fill:#00866E,stroke:#006B58,color:#FFFFFF
    classDef terracotta fill:#F3E2DC,stroke:#BF735F,color:#633C32
    classDef pending fill:#FFF2D6,stroke:#C9A04A,color:#70591E
    linkStyle default stroke:#8BA99E,stroke-width:1.5px
```

The corresponding ground truth is not available to the model when
the prediction is generated.

The simulation uses logical time for lifecycle decisions, including
cooldown evaluation. Accelerated execution therefore does not remove
the configured temporal restrictions on retraining.

## Reference Lifecycle Results

The versioned reference comparison covers 95 simulated days.

![Static champion versus managed forecasting lifecycle](images/lifecycle-simulation.png)

The experiment demonstrates that retraining and promotion are
independent decisions.

Three candidate training events occurred:

| Simulation day | Candidate outcome |
|---|---|
| 30 | Trained but not promoted |
| 38 | Trained but not promoted |
| 68 | Trained and promoted |

The first two candidates did not satisfy the configured promotion
requirements.

The third candidate passed the configured checks and became the
active champion.

### Final-Window Forecast Performance

Both scenarios were evaluated on the same 6,710 open-store
observations from July 25 to July 31, 2015.

| Metric | Static champion | Managed lifecycle |
|---|---:|---:|
| Final-window RMSE | 930.79 | 850.07 |
| Relative RMSE improvement | — | 8.67% |
| Candidate retrainings | 0 | 3 |
| Champion promotions after initialization | 0 | 1 |

The managed lifecycle reduced final-window RMSE by **8.67%** compared
with the static champion.

The relative improvement is calculated as:

```text
(static RMSE - managed RMSE) / static RMSE * 100
```

This result describes the final seven-day evaluation window, not
an average improvement across all 95 simulated days.

### Segment Performance

The experiment also evaluates promotion and non-promotion observations
separately.

![Forecast performance by promotion segment](images/lifecycle-segment-performance.png)

| Segment | Static RMSE | Managed RMSE | Improvement |
|---|---:|---:|---:|
| All evaluated observations | 930.79 | 850.07 | 8.67% |
| Promotion | 965.08 | 873.67 | 9.47% |
| Non-promotion | 741.92 | 724.53 | 2.34% |

Forecast quality improved in both evaluated segments during the final
evaluation window.

The larger improvement within the promotion segment is consistent
with the controlled drift scenario, which directly modifies
promotional effectiveness.

The result does not imply that the same improvement will occur
under every drift scenario.

## Interpretation

The reference experiment demonstrates three important lifecycle
properties:

1. Monitoring evidence can authorize candidate training when
   configured conditions are satisfied.
2. Candidate training does not automatically result in promotion.
3. An approved replacement can improve forecast quality relative
   to an unchanged baseline.

Only one of the three trained candidates became champion.

This demonstrates the value of independent promotion checks rather
than automatically deploying every retrained model.

For a retail forecasting application, lower forecast errors may
support better inventory, staffing and promotional planning.

These potential business benefits are not directly measured by
the experiment.

The project does not quantify inventory savings, revenue improvements
or other realized financial outcomes.

## AWS Reproduction

The same 95-day lifecycle comparison was executed on AWS ECS/Fargate
on November 18, 2026.

The cloud execution used:

- the shared forecasting and simulation implementation;
- training and simulation inputs stored in S3;
- the persistent AWS MLflow tracking and registry service;
- isolated task-local simulation workspaces;
- the same logical-time lifecycle behavior.

Both comparison arms restored the same initial baseline.

### Reproduced Results

| Measure | Local reference | AWS execution |
|---|---:|---:|
| Simulation duration | 95 days | 95 days |
| Static final-window RMSE | 930.79 | 930.79 |
| Managed final-window RMSE | 850.07 | 850.07 |
| Relative improvement | 8.67% | 8.67% |
| Candidate retrainings | 3 | 3 |
| Champion promotions | 1 | 1 |

![AWS reproduction of the lifecycle comparison](images/aws-95-day-simulation-results.png)

The AWS execution reproduced the documented reference results to the
displayed precision.

### Registry Evidence

The managed simulation registered four model versions, including the
initial baseline.

Version 4 became the simulation champion.

The challenger alias also remained on version 4 because it identifies
the latest registered candidate. Champion and challenger are independent
registry aliases rather than mutually exclusive model states.

![AWS simulation model registry](images/aws-simulation-model-registry.png)

### Persistent Evaluation Artifacts

The completed AWS execution uploaded lifecycle CSV reports, final
evaluation Parquet artifacts and a comparison summary to S3.

![Persistent AWS lifecycle evaluation artifacts](images/aws-s3-simulation-results.png)

The successful cloud execution demonstrates that the forecasting
experiment can be reproduced outside the local development environment.

The simulation does not modify the live forecasting API, its active
serving pointer or its registered champion.

Live serving-release activation and rollback are verified separately.

See [AWS architecture](aws-architecture.md) for the cloud infrastructure
and live serving verification.

## Reproducing the Local Experiment

Versioned reference results and reproduction instructions are available
in [`examples/lifecycle_simulation/`](../examples/lifecycle_simulation/).

The simulation requires the appropriate Rossmann source data and the
configured local tracking environment.

Generated simulation results are stored under:

```text
examples/lifecycle_simulation/generated/
```

The simulation uses isolated workspaces and does not modify the
normal development serving-release pointer.

The versioned reference results can also be inspected through the
Lifecycle Simulation view of the Streamlit dashboard.

See [Local development](local-development.md) for the required local
services and configuration.

## Automated Testing

The repository includes unit and integration tests covering the
forecasting application and its operational lifecycle.

| Area | Validation scope |
|---|---|
| Configuration | Environment resolution and configuration contracts |
| Data processing | Input validation, feature engineering and chronological splitting |
| Forecasting | Model training, evaluation and prediction behavior |
| Tracking | MLflow runs, registration and model aliases |
| Promotion | Champion comparison and configured quality guardrails |
| Serving releases | Artifact validation, publication, activation and rollback |
| API | Authentication, input validation, health and prediction behavior |
| Monitoring | Delayed-label evaluation, performance and feature drift |
| Retraining | Decision rules, cooldown and duplicate-decision protection |
| Lifecycle simulation | Baseline restoration, logical time and model adaptation |
| Cloud storage | Storage routing and release-pointer behavior |
| AWS training | Isolated training configuration and lifecycle integration |

Integration coverage includes real XGBoost training and MLflow-backed
model lifecycle operations.

Some infrastructure interfaces are substituted during local tests.

Local integration tests therefore do not replace verification against
actual cloud infrastructure.

### Recorded Test Result

The complete local test suite was executed on December 3, 2026,
with both optional AWS and MLflow-server dependencies installed.

| Measure | Result |
|---|---:|
| Passed tests | 1,084 |
| Failed tests | 0 |
| Warnings | 11 |
| Python version | 3.12.9 |

The recorded warnings concern MLflow and SQLAlchemy compatibility
and MLflow model-signature inference for integer columns.

They did not prevent successful execution of the recorded test suite.

The result represents a dated validation snapshot. The current test
count can change as the repository evolves.

### Local Quality Checks

Install the complete locked development environment:

```bash
uv sync --locked --dev --all-extras
```

Run the linting and test checks:

```bash
uv run --locked --all-extras ruff check .
uv run --locked --all-extras pytest -q
docker compose config --quiet
```

See [Local development](local-development.md) for the complete
development workflow.

### Clean-Start Dashboard Verification

On December 3, 2026, the dashboard quick start was verified
in an isolated repository snapshot without raw training data,
trained models or existing serving artifacts.

All three services started successfully.

| Check | Result |
|---|---|
| API liveness | HTTP 200 |
| Serving readiness without a model | Expected HTTP 503 |
| Streamlit health | HTTP 200 |
| MLflow health | HTTP 200 |
| Reference simulation results | Successfully displayed |
| Lifecycle and segment charts | Successfully rendered |

The dashboard can display the versioned lifecycle comparison
without training a model or provisioning cloud infrastructure.

This verification covers the reference dashboard entry point,
not model training or prediction execution from a clean environment.

## CI and Security Validation

GitHub Actions provides automated validation of application code,
dependencies, containers and infrastructure configuration.

| Validation | Mechanism |
|---|---|
| Python linting | Ruff |
| Unit and integration tests | pytest |
| Dependency resolution | Locked uv environment |
| Python dependency auditing | pip-audit |
| Repository security scanning | Trivy |
| API container scanning | Trivy, with and without AWS dependencies |
| Training container scanning | Trivy |
| MLflow server container scanning | Trivy |
| Training entry-point checks | Non-root container execution |
| Infrastructure validation | Terraform workflows |

The validation workflows are defined in:

- [`ci.yml`](../.github/workflows/ci.yml)
- [`security.yml`](../.github/workflows/security.yml)
- [`terraform.yml`](../.github/workflows/terraform.yml)

Automated security and infrastructure checks provide evidence of
the configured validation procedures.

They do not constitute a complete security audit or production
infrastructure certification.

## Evaluation Scope and Limitations

The documented results demonstrate controlled forecasting and
model-lifecycle behavior.

They must be interpreted within the following boundaries:

- The experiment uses one reference retail dataset.
- Promotional concept drift is introduced synthetically.
- The reported improvement describes the final seven-day window.
- The comparison does not establish statistical significance across
  independent datasets or experimental repetitions.
- Forecasts are point estimates rather than prediction intervals.
- Business outcomes such as revenue or inventory savings are not measured.
- Retraining depends on sufficient representative ground truth.
- Promotion and monitoring thresholds require task-specific calibration.
- Cloud reproduction establishes functional portability, not a
  performance, scalability or cost benchmark.
- Local tests do not establish high availability or production
  service-level guarantees.

Additional validation is required before applying the system to
customer-specific forecasting workloads.

This includes representative business data, suitable forecasting
horizons, task-specific evaluation criteria and operational
acceptance requirements.

## Related Documentation

- [System architecture](architecture.md)
- [Local development](local-development.md)
- [Retraining policy](retraining-policy.md)
- [Monitoring and SLOs](monitoring-and-slos.md)
- [Serving releases](serving-releases.md)
- [Google Cloud architecture](gcp-architecture.md)
- [AWS architecture](aws-architecture.md)
- [Operational reliability](operational-reliability.md)