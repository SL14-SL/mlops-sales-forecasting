# Production-Oriented MLOps Blueprint for Time Series Forecasting

An end-to-end forecasting system demonstrating how machine learning
models can be trained, evaluated, deployed, monitored and adapted
through a controlled operational lifecycle.

The reusable MLOps architecture separates forecasting logic from
training orchestration, model governance, serving infrastructure
and operational monitoring.

Retail sales forecasting with the Rossmann Store Sales dataset
serves as the reference implementation.

[![CI](https://github.com/SL14-SL/mlops-sales-forecasting/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/SL14-SL/mlops-sales-forecasting/actions/workflows/ci.yml)
[![Security](https://github.com/SL14-SL/mlops-sales-forecasting/actions/workflows/security.yml/badge.svg?branch=main)](https://github.com/SL14-SL/mlops-sales-forecasting/actions/workflows/security.yml)
[![Terraform](https://github.com/SL14-SL/mlops-sales-forecasting/actions/workflows/terraform.yml/badge.svg?branch=main)](https://github.com/SL14-SL/mlops-sales-forecasting/actions/workflows/terraform.yml)
[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/)
[![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED)](https://docs.docker.com/compose/)

## Business Value

Forecasting models can become less reliable as customer behavior,
promotional effectiveness and operating conditions change.

A reliable forecasting system therefore needs more than an
accurate initial model.

This blueprint addresses three practical business requirements:

| Business requirement | System capability |
|---|---|
| Reliable planning | Forecasting with validated inputs and consistent model state |
| Adaptation to changing conditions | Performance monitoring and evidence-driven retraining |
| Controlled operational risk | Independent candidate evaluation, versioned releases and rollback |

Potential applications include demand forecasting, inventory planning,
staffing, capacity planning and promotional analysis.

The reference implementation demonstrates the engineering lifecycle.
Customer-specific forecasting objectives, features and decision
requirements remain configurable or require domain-specific adaptation.

## Application Preview

### Forecasting Lifecycle

The dashboard compares a static forecasting model with a managed
model lifecycle under changing data conditions.

<p align="center">
  <img
    src="docs/images/lifecycle-simulation.png"
    alt="Forecasting lifecycle comparison with controlled concept drift, retraining and model promotion"
    width="900"
  >
</p>

The managed lifecycle authorizes candidate training when configured
conditions are satisfied and replaces the champion only after
successful evaluation.

### Operational Monitoring

<p align="center">
  <img
    src="docs/images/grafana-slo-overview.png"
    alt="Grafana dashboard showing service availability, error budget and request latency"
    width="900"
  >
</p>

Operational dashboards provide visibility into API reliability,
prediction behavior and serving readiness.

Model-quality monitoring separately evaluates forecasting performance
after delayed ground truth becomes available.

### Project Case Studies

- [English Case Study (PDF)](docs/sales-forecasting-case-study-en.pdf)
- [Deutsche Case Study (PDF)](docs/sales-forecasting-case-study-de.pdf)

## Features

### Forecasting and Data Processing

- Validated and versioned source data.
- Chronological training and validation splits.
- Temporal, lag, rolling and store-level feature engineering.
- XGBoost forecasting with target transformation.
- Overall and segment-level forecast evaluation.

### Model Lifecycle and Governance

- MLflow experiment tracking and model registration.
- Champion/challenger model comparison.
- Independent performance, segment and bias guardrails.
- Immutable serving releases with artifact checksums.
- Controlled activation, reload and rollback.

### Monitoring and Adaptation

- API and model-serving metrics.
- Delayed-ground-truth performance monitoring.
- Statistical feature-drift detection.
- Policy-controlled retraining with cooldown and duplicate protection.
- Controlled lifecycle simulation with isolated workspaces.
- Optional lifecycle webhook notifications.

### Serving and Infrastructure

- Authenticated FastAPI batch predictions.
- Separate liveness and serving-readiness endpoints.
- Docker Compose reference environment.
- Terraform infrastructure for Google Cloud and AWS.
- Keyless GitHub Actions cloud authentication.
- Portable cloud serving releases.
- AWS-hosted training, managed MLflow and lifecycle execution.

## Architecture

```mermaid
flowchart TD
    A[Raw data] --> B[Validation and feature engineering]
    B --> C[Chronological dataset split]
    C --> D[Forecasting candidate]
    D --> E[MLflow tracking and evaluation]
    E --> F{Promotion policy}

    F -->|approved| G[Immutable serving release]
    F -->|not approved| H[Retain champion]

    G --> I[Active release pointer]
    I --> J[FastAPI prediction service]
    J --> K[Inference history]

    L[Delayed ground truth] --> M[Performance and drift monitoring]
    K --> M
    M --> N{Retraining policy}

    N -->|train candidate| B
    N -->|skip or block| O[Retain active model]

    class A,K,L infrastructure
    class B,C,D,E,M automation
    class F,N pending
    class H terracotta
    class O infrastructure
    class G,I,J success

    classDef infrastructure fill:#E8F0ED,stroke:#8BA99E,color:#123B35
    classDef automation fill:#D8F3E8,stroke:#00866E,color:#123B35
    classDef success fill:#00866E,stroke:#006B58,color:#FFFFFF
    classDef terracotta fill:#F3E2DC,stroke:#BF735F,color:#633C32
    classDef pending fill:#FFF2D6,stroke:#C9A04A,color:#70591E
    linkStyle default stroke:#8BA99E,stroke-width:1.5px
```

The architecture deliberately separates model training, promotion,
release activation and application deployment.

A registered model version alone is not sufficient for forecasting.
The serving release also contains its compatible forecasting state,
store metadata, known calendar and target transformation.

See [System architecture](docs/architecture.md) and
[Serving releases](docs/serving-releases.md).

## Forecasting API

The FastAPI application accepts store-level forecasting records
without requiring clients to construct the complete model feature
vector.

The serving layer resolves the model-specific forecasting artifacts
from the active release.

| Endpoint | Purpose |
|---|---|
| `GET /livez` | Application liveness |
| `GET /readyz` | Serving readiness |
| `POST /predict` | Authenticated batch forecasting |
| `POST /admin/reload` | Authenticated serving-bundle reload |
| `GET /metrics` | Prometheus metrics |
| `GET /monitoring/summary` | Aggregated monitoring state |

Example prediction request:

```json
{
  "inputs": [
    {
      "Store": 1,
      "Date": "2015-04-28",
      "Open": 1,
      "Promo": 1,
      "StateHoliday": "0",
      "SchoolHoliday": 0
    }
  ]
}
```

Illustrative response:

```json
{
  "status": "success",
  "release_id": "release-example",
  "predictions": [
    {
      "row_index": 0,
      "horizon_step": 1,
      "prediction": 4967.65
    }
  ]
}
```

The actual prediction depends on the active release. Requested
forecast dates must be covered by its known calendar.

The reference endpoint returns one forecast per input record,
with `horizon_step=1`.

See [Forecasting API](docs/api.md) for authentication, validation,
request semantics and error handling.

## Controlled Model Lifecycle

Automated retraining evaluates monitoring evidence rather than
automatically replacing the model on a fixed schedule.

The lifecycle separates three decisions:

| Decision | Responsibility |
|---|---|
| Retraining authorization | Determine whether training is justified and permitted |
| Candidate promotion | Determine whether the challenger satisfies the quality requirements |
| Serving activation | Validate and load the complete approved release |

Candidate training is subject to data-quality requirements,
minimum and maximum training-data limits, cooldown and
duplicate-decision protection.

A trained candidate does not automatically become the champion.

Failed serving reloads preserve an existing valid bundle.

See [Retraining policy](docs/retraining-policy.md) and
[Operational reliability](docs/operational-reliability.md).

## Validation Results

### Controlled Concept Drift

The reference experiment compares two matched forecasting
lifecycles over 95 simulated days:

- a static champion without retraining;
- a managed lifecycle with policy-controlled retraining and promotion.

The experiment gradually reduces promotional effectiveness
while preserving non-promotional ground truth.

Both scenarios restore the same initial baseline and are
evaluated on identical observations.

### Forecasting Performance

| Metric | Static champion | Managed lifecycle |
|---|---:|---:|
| Final-window RMSE | 930.79 | 850.07 |
| Relative RMSE improvement | — | **8.67%** |
| Promotion-segment improvement | — | **9.47%** |
| Non-promotion-segment improvement | — | **2.34%** |
| Candidate retrainings | 0 | 3 |
| Champion promotions | 0 | 1 |

<p align="center">
  <img
    src="docs/images/lifecycle-segment-performance.png"
    alt="Forecast RMSE comparison for all open stores, promotion and non-promotion segments"
    width="900"
  >
</p>

Three challengers were trained, but only one passed the configured
promotion checks and replaced the champion.

The results describe the final seven-day evaluation window
containing 6,710 open-store observations.

They demonstrate controlled model adaptation, not guaranteed
forecasting improvements or measured production business impact.

The complete methodology, evaluation limitations and reproduction
instructions are available in:

- [Testing and evaluation](docs/evaluation.md)
- [Lifecycle simulation reference results](examples/lifecycle_simulation/)

## Cloud Deployment and Verification

The shared forecasting application supports local execution and
provider-specific infrastructure on Google Cloud and AWS.

| Capability | Google Cloud | AWS |
|---|---|---|
| API serving | Cloud Run | ECS/Fargate |
| Application storage | GCS | S3 |
| Container registry | Artifact Registry | ECR |
| GitHub authentication | Workload Identity Federation | OIDC |
| Infrastructure | Terraform | Terraform |
| Cloud-hosted training | External execution | ECS/Fargate |
| Managed MLflow infrastructure | External service | ECS/Fargate, RDS and S3 |
| Portable serving releases | Supported | Supported |

### Google Cloud

The reference API was deployed to a real private Cloud Run
service using Terraform and keyless GitHub Actions authentication.

Verification included:

- successful deployment and portable model loading from GCS;
- authenticated readiness and prediction requests;
- deployment of a second application revision;
- restoration of traffic to the previous Cloud Run revision;
- successful inference after rollback.

<p align="center">
  <img
    src="docs/images/cloud-run-rollback.png"
    alt="Verified Google Cloud Run application revision rollback"
    width="900"
  >
</p>

The GCP reference infrastructure focuses on serving. Cloud-hosted
training orchestration and managed MLflow require external services.

See [Google Cloud architecture](docs/gcp-architecture.md).

### AWS

The reference development environment was verified on AWS
in `eu-north-1` on November 18, 2026.

Verification included:

- authenticated FastAPI serving through the AWS gateway;
- persistent MLflow tracking and registry infrastructure;
- portable serving releases stored in S3;
- cloud-hosted training and lifecycle execution;
- reproduction of the complete 95-day lifecycle comparison;
- live serving-release switching and rollback.

The Fargate simulation reproduced the reference final-window
RMSE improvement of 8.67%.

A separate live serving test verified release switching and rollback
between model versions using identical model weights.

<p align="center">
  <img
    src="docs/images/aws-api-release-switch-and-rollback.png"
    alt="Verified AWS serving-release switch, readiness and rollback"
    width="900"
  >
</p>

Simulation promotion occurred in an isolated workspace and did not
replace the live API model.

The repository also includes a SageMaker-compatible isolated
training option. Local execution is verified, while SageMaker
cloud execution remains unverified because the required
training-instance quota was unavailable.

See [AWS architecture](docs/aws-architecture.md) for the cloud
implementation, verification evidence and operational boundaries.

## Technology Stack

| Area | Technology |
|---|---|
| Language | Python 3.12 |
| Forecasting | XGBoost, pandas, NumPy |
| Data validation | Pandera, Pydantic |
| Data artifacts | Parquet, JSON |
| API | FastAPI, Uvicorn |
| Tracking and registry | MLflow |
| Orchestration | Prefect |
| Storage | fsspec, gcsfs, s3fs |
| Operational monitoring | Prometheus, Grafana |
| Alerting | Alertmanager |
| Application dashboard | Streamlit, Plotly |
| Containers | Docker, Docker Compose |
| Infrastructure | Terraform |
| Cloud platforms | Google Cloud, AWS |
| CI/CD | GitHub Actions |
| Testing and quality | pytest, Ruff |
| Security scanning | pip-audit, Trivy |
| Dependency management | uv |

## Quick Start

### Prerequisites

- Python 3.12
- uv
- Docker with Docker Compose
- Git
- make

Cloud credentials are not required for local execution.

### 1. Install and configure

```bash
git clone https://github.com/SL14-SL/mlops-sales-forecasting.git
cd mlops-sales-forecasting

cp .env.example .env
uv sync --locked --dev
```

Configure the local development API key in `.env`.

### 2. Explore the reference results

```bash
make dashboard-up
```

Open [http://localhost:8501](http://localhost:8501) and select
**Lifecycle Simulation** to inspect the versioned forecasting
comparison.

A trained development champion is not required to inspect the
checked-in simulation results.

### 3. Prepare the forecasting dataset

Obtain the
[Rossmann Store Sales dataset](https://www.kaggle.com/competitions/rossmann-store-sales/data)
according to its applicable access and usage conditions.

Place the required files under:

```text
data/raw/train.csv
data/raw/store.csv
```

The original `test.csv` is optional.

Raw datasets are excluded from Git.

### 4. Train and serve a model

Start MLflow and Prefect:

```bash
make mlflow-up
make prefect-up

export APP_ENV=dev
export MLFLOW_TRACKING_URI=http://localhost:5000
export PREFECT_API_URL=http://127.0.0.1:4200/api

make prefect-pool
make prefect-deploy
```

Start the worker in a separate terminal:

```bash
export PREFECT_API_URL=http://127.0.0.1:4200/api
make prefect-worker
```

Trigger the initial training deployment:

```bash
uv run prefect deployment run \
  'mlops-sales-forecasting-training/local-training'
```

After successful training and release publication, start the API
and monitoring services:

```bash
make api-rebuild
make monitoring-up
```

Verify serving readiness:

```bash
curl --fail-with-body http://localhost:8000/readyz
```

### Local Interfaces

| Service | Address |
|---|---|
| Swagger UI | [localhost:8000/docs](http://localhost:8000/docs) |
| Streamlit dashboard | [localhost:8501](http://localhost:8501) |
| MLflow | [localhost:5000](http://localhost:5000) |
| Prefect | [localhost:4200](http://localhost:4200) |
| Grafana | [localhost:3000](http://localhost:3000) |
| Prometheus | [localhost:9090](http://localhost:9090) |
| Alertmanager | [localhost:9093](http://localhost:9093) |

See [Local development](docs/local-development.md) for the complete
setup, training, monitoring and shutdown workflow.

## Testing and Security

The repository includes automated unit and integration tests
covering forecasting, tracking, promotion, serving, monitoring
and lifecycle execution.

The recorded local validation on December 3, 2026 completed with
**1,084 passing tests**.

GitHub Actions provides:

- automated linting and testing;
- dependency and repository security scanning;
- container build and security validation;
- non-root execution checks;
- Terraform validation;
- cloud deployment and rollback workflows.

Run the local quality checks:

```bash
make check
docker compose config --quiet
```

See [Testing and evaluation](docs/evaluation.md) for the recorded
test results, complete validation scope and limitations.

## Documentation

| Document | Content |
|---|---|
| [System architecture](docs/architecture.md) | Component boundaries and reusable application layers |
| [Forecasting API](docs/api.md) | Request contracts, authentication and prediction behavior |
| [Serving releases](docs/serving-releases.md) | Publication, activation, validation and rollback |
| [Retraining policy](docs/retraining-policy.md) | Training authorization and promotion guardrails |
| [Monitoring and SLOs](docs/monitoring-and-slos.md) | Metrics, alerting, drift and delayed-label evaluation |
| [Testing and evaluation](docs/evaluation.md) | Experimental methodology and validation results |
| [Local development](docs/local-development.md) | Reproducible local setup and execution |
| [Google Cloud architecture](docs/gcp-architecture.md) | GCP infrastructure and deployment verification |
| [AWS architecture](docs/aws-architecture.md) | AWS infrastructure, managed MLflow and lifecycle execution |
| [Operational reliability](docs/operational-reliability.md) | Failure isolation and recovery mechanisms |

## Demo Scope

This repository is a production-oriented portfolio implementation,
not a fully managed enterprise forecasting platform.

The reference implementation demonstrates:

- point forecasts using one retail dataset;
- controlled adaptation under synthetic concept drift;
- policy-controlled model governance;
- authenticated serving and validated model releases;
- local observability and verified cloud capabilities.

Important boundaries include:

- the current API does not expose recursive multi-step forecasting;
- raw datasets are not included;
- simulation results do not establish guaranteed production improvements;
- cloud infrastructure does not provision a complete managed
  observability stack;
- production capacity, high availability and disaster recovery
  require separate validation;
- customer-specific data, forecasting horizons, thresholds,
  security and retention requirements require adaptation.

## Related Projects

| Project | Focus |
|---|---|
| [MLOps Project Template](https://github.com/SL14-SL/mlops-project-template) | Reusable project generation for forecasting and classification systems |
| [Classification & Decisioning MLOps Blueprint](https://github.com/SL14-SL/mlops-churn-prediction) | Classification, business decision policies, model monitoring and controlled retraining |

## Usage

This repository is provided for portfolio, demonstration
and evaluation purposes.

Local execution for technical evaluation is permitted.

Commercial use, redistribution and incorporation into
third-party products require prior written permission,
except where otherwise permitted by applicable law
or existing license rights.
