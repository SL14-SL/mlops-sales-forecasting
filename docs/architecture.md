# System Architecture

## Purpose

This document describes the architecture of the Sales Forecasting MLOps
system, the responsibilities of its major components and the boundaries
between reusable MLOps infrastructure and domain-specific forecasting logic.

The system covers the complete model lifecycle:

- data ingestion, validation and versioning;
- time-aware feature engineering and dataset splitting;
- XGBoost training and evaluation;
- MLflow experiment tracking and model registration;
- controlled champion/challenger promotion;
- immutable serving-release publication;
- online forecasting through FastAPI;
- operational and model-quality monitoring;
- scheduled, policy-controlled retraining;
- reproducible lifecycle simulation.

The shared application supports local Docker Compose execution and
cloud-specific deployment on Google Cloud and AWS.

## High-Level Architecture

```mermaid
flowchart TD
    A[Raw data] --> B[Validation and versioning]
    B --> C[Feature engineering]
    C --> D[Chronological dataset splits]
    D --> E[XGBoost training]
    E --> F[Evaluation and MLflow tracking]
    F --> G{Promotion policy}
    G -->|approved| H[Serving release]
    G -->|not approved| I[Retain champion]
    H --> J[Active release pointer]
    J --> K[FastAPI prediction service]
    K --> L[Inference history]

    M[Delayed ground truth] --> N[Monitoring refresh]
    L --> N
    N --> O[Performance and drift signals]
    O --> P{Retraining policy}
    P -->|train candidate| C
    P -->|skip or block| Q[Persist decision]

    class A,L,M infrastructure
    class B,C,D,E,F,N,O,Q automation
    class G,P pending
    class I terracotta
    class H,J,K success

    classDef infrastructure fill:#E8F0ED,stroke:#8BA99E,color:#123B35
    classDef automation fill:#D8F3E8,stroke:#00866E,color:#123B35
    classDef success fill:#00866E,stroke:#006B58,color:#FFFFFF
    classDef terracotta fill:#F3E2DC,stroke:#BF735F,color:#633C32
    classDef pending fill:#FFF2D6,stroke:#C9A04A,color:#70591E
    linkStyle default stroke:#8BA99E,stroke-width:1.5px
```

Training, serving and monitoring share configuration and storage contracts
but remain separate runtime concerns.

Training or monitoring failures do not automatically replace the
currently active serving bundle.

## Component Responsibilities

The application modules are located under `src/mlops_sales_forecasting/`.

| Module | Responsibility |
|---|---|
| `configs/` | Environment configuration and path resolution |
| `data/raw/` | Source-data ingestion and integration |
| `data/validation/` | Training and inference schema validation |
| `data/features/` | Temporal, lag, rolling and store-level features |
| `data/splits/` | Chronological training and validation datasets |
| `training/` | Forecasting model training and evaluation |
| `pipeline/` | Pipeline execution contracts and run persistence |
| `tracking/` | MLflow tracking, registration and promotion |
| `inference/releases/` | Immutable release publication, activation and rollback |
| `inference/` | Bundle loading, feature construction and prediction |
| `api/` | HTTP endpoints, authentication and request handling |
| `monitoring/` | Operational metrics, inference history and model-quality monitoring |
| `orchestration/` | Prefect training and retraining workflows |
| `notifications/` | Lifecycle event delivery |
| `simulation/` | Controlled lifecycle experiments |
| `storage/` | Local and cloud filesystem abstractions |
| `aws/` | AWS-specific training, lifecycle and serving integration |

## Internal Boundaries

The codebase separates lifecycle orchestration from domain implementation.

The pipeline layer defines reusable execution contracts. Project-specific
adapters connect these contracts to Rossmann ingestion, feature engineering
and forecasting.

| Component | Responsibility |
|---|---|
| `pipeline/service.py` | Training-pipeline collaboration |
| `pipeline/runner.py` | Pipeline-stage execution and validation |
| `pipeline/project_adapters.py` | Rossmann dataset and feature persistence |
| `pipeline/project_factory.py` | Forecasting implementation assembly |
| `pipeline/repository.py` | Pipeline-run state persistence |

Prefect flows call the shared application layer rather than reimplementing
training logic.

The AWS lifecycle also reuses these application services.

This allows forecasting behavior to be exercised directly in automated
tests, through local execution or through cloud-hosted orchestration.

## Training and Promotion

The training lifecycle validates source data, constructs forecasting
features and creates chronological training and validation datasets.

An XGBoost candidate is trained and evaluated using the configured target
transformation.

MLflow records model parameters, metrics, signatures, artifacts and
registered model versions.

When a champion exists, the candidate and champion are evaluated on
the same validation dataset.

Independent promotion guardrails determine whether the candidate is
eligible to replace the champion.

An accepted candidate must also produce a valid serving release
before it becomes available for inference.

The primary lifecycle components include:

- `orchestration/training_flow.py`;
- `orchestration/lifecycle_adapter.py`;
- `tracking/promotion_service.py`;
- `inference/releases/publisher.py`.

See [Testing and evaluation](evaluation.md) and
[Retraining policy](retraining-policy.md) for evaluation methodology
and promotion criteria.

## Serving Architecture

A serving release groups the registered model with its compatible
forecasting artifacts.

These artifacts include store metadata, forecasting state, known
calendar data, target transformation and release metadata.

```mermaid
flowchart TD
    A[Registered model version] --> B[Release builder]
    C[Store metadata] --> B
    D[Known calendar] --> B
    E[Forecasting state] --> B

    B --> F[Immutable release directory]
    F --> G[Validated manifest]
    G --> H[Active release pointer]
    H --> I[ModelManager]
    I --> J[PredictionService]
    J --> K[FastAPI response]

    class A,C,D,E infrastructure
    class B,G,I,J automation
    class F,H,K success

    classDef infrastructure fill:#E8F0ED,stroke:#8BA99E,color:#123B35
    classDef automation fill:#D8F3E8,stroke:#00866E,color:#123B35
    classDef success fill:#00866E,stroke:#006B58,color:#FFFFFF
    linkStyle default stroke:#8BA99E,stroke-width:1.5px
```

The bundle loader validates and assembles the model and associated
forecasting artifacts.

The model manager owns the active in-process serving bundle and
replaces it only after successful validation of the replacement.

Prediction requests are enriched using the release-specific metadata,
calendar and forecasting state.

Generated features are aligned with the loaded model's input contract
before prediction.

Cloud deployments use portable serving releases containing the
materialized model, allowing inference without access to the original
training environment.

See [Serving releases](serving-releases.md) and
[Forecasting API](api.md) for the corresponding contracts.

## Monitoring Architecture

Operational monitoring and model-quality monitoring use different
types of evidence.

| Layer | Responsibility |
|---|---|
| Prometheus | Request metrics, latency, errors and serving readiness |
| Grafana | Operational dashboards |
| Alertmanager | Configured alert routing |
| Inference history | Persistent prediction records and allowlisted features |
| Performance monitoring | Forecast errors after delayed ground truth arrives |
| Feature-drift monitoring | Comparison of inference and reference features |
| Streamlit | Forecasting, monitoring and lifecycle visualization |

Monitoring refresh joins persisted predictions with delayed ground
truth to calculate rolling RMSE, MAE and forecast bias.

Feature-drift evaluation compares recent inference features with
the configured reference dataset.

The resulting evidence is persisted and made available to the
retraining policy.

Raw request payloads are not written to technical application logs.

See [Monitoring and SLOs](monitoring-and-slos.md).

## Automated Retraining

Scheduled lifecycle execution evaluates normalized monitoring evidence
rather than automatically training a model on every invocation.

The policy considers data quality, new training data, persistent
performance degradation, feature drift, cooldown and scheduled refresh.

| Decision | Behavior |
|---|---|
| `block` | Prevent training because a safety condition failed |
| `skip` | Retain the current champion without training |
| `train_candidate` | Authorize candidate training and evaluation |

Persisted lifecycle state and deterministic decision identifiers
protect against repeated processing of identical evidence.

A training decision does not bypass the independent promotion policy.

See [Retraining policy](retraining-policy.md) for the complete
decision logic.

## Execution Environments

The application shares configuration, storage and lifecycle contracts
across local and cloud environments.

Provider-specific infrastructure and adapters handle differences in
deployment, object storage, credentials and runtime execution.

| Component | Local | Google Cloud | AWS |
|---|---|---|---|
| Storage | Local filesystem | GCS | S3 |
| API runtime | Docker Compose | Cloud Run | ECS/Fargate |
| Training execution | Local process | External worker | ECS/Fargate task |
| MLflow | Local service | External service | Optional managed service |
| Prefect | Local service and worker | External service | Task-local or external service |
| Serving model | Registered model reference | Portable release | Portable release |
| Deployment | Docker Compose | Terraform and GitHub Actions | Terraform and GitHub Actions |

The Google Cloud reference infrastructure focuses on authenticated
forecasting serving.

The AWS infrastructure additionally provides cloud-hosted lifecycle
execution and optional persistent MLflow infrastructure.

The underlying forecasting, evaluation, monitoring and promotion
logic remains shared.

Cloud-specific architecture and verified capabilities are documented
in [Google Cloud architecture](gcp-architecture.md) and
[AWS architecture](aws-architecture.md).

## Trust Boundaries

The architecture uses explicit controls at application and
infrastructure boundaries:

- API-key authentication for prediction and administrative operations;
- schema validation for training and inference data;
- environment-specific secret injection;
- immutable serving releases and artifact checksums;
- validated release identifiers and relative artifact paths;
- independent promotion and activation decisions;
- separate liveness and serving-readiness checks;
- keyless cloud deployment authentication;
- automated dependency, repository and container security scanning.

Provider-specific authentication and network restrictions are
documented in the respective cloud architecture documents.

See [Operational reliability](operational-reliability.md) for
failure isolation and recovery mechanisms.

## Reusable and Domain-Specific Layers

The project originates from the reusable
[MLOps Project Template](https://github.com/SL14-SL/mlops-project-template).

Reusable infrastructure patterns are separated from the forecasting
implementation.

| Reusable MLOps layer | Domain-specific forecasting layer |
|---|---|
| Configuration and storage contracts | Source-data normalization |
| Pipeline execution and run persistence | Sales-specific data validation |
| MLflow tracking and model registration | Temporal and store-level features |
| Promotion policy execution | Forecasting evaluation criteria |
| Serving-release lifecycle | Forecasting state and known calendar |
| FastAPI application structure | Forecast request enrichment |
| Prefect orchestration | Forecasting business rules |
| Monitoring and lifecycle notifications | Delayed sales-label evaluation |
| Cloud deployment patterns | Controlled forecasting drift scenarios |

This separation enables the infrastructure patterns to be adapted
to other forecasting and classification workloads.

Dataset schemas, feature engineering, prediction semantics and
evaluation criteria remain task-specific.

## Related Documentation

- [Local development](local-development.md)
- [Forecasting API](api.md)
- [Serving releases](serving-releases.md)
- [Retraining policy](retraining-policy.md)
- [Monitoring and SLOs](monitoring-and-slos.md)
- [Testing and evaluation](evaluation.md)
- [Google Cloud architecture](gcp-architecture.md)
- [AWS architecture](aws-architecture.md)
- [Operational reliability](operational-reliability.md)