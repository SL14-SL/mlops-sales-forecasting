# Local Development

## Purpose

This guide describes how to configure, run and verify the Sales
Forecasting MLOps system locally.

The reference environment supports model training, experiment tracking,
forecasting inference, monitoring, automated retraining and controlled
lifecycle experiments without requiring cloud infrastructure.

## Prerequisites

Install the following tools:

- Python 3.12;
- uv;
- Docker with Docker Compose;
- Git;
- make;
- curl.

Optional tools such as `jq` improve command-line output but are not
required.

Verify the main tools:

```bash
python --version
uv --version
docker --version
docker compose version
```

## Project Setup

Clone the repository:

```bash
git clone https://github.com/SL14-SL/mlops-sales-forecasting.git
cd mlops-sales-forecasting
```

Create the local environment file:

```bash
cp .env.example .env
```

Review the following settings:

```dotenv
APP_ENV=dev
API_KEY=replace-with-a-local-development-key
MLFLOW_TRACKING_URI=http://localhost:5000
PREFECT_API_URL=http://127.0.0.1:4200/api
```

The default development configuration is defined in:

[`configs/dev.yaml`](../configs/dev.yaml)

Local credentials must not be committed to the repository.

Install the locked development dependencies:

```bash
uv sync --locked --dev
```

For development that also includes the optional AWS and MLflow-server
dependencies, install the complete environment:

```bash
uv sync --locked --dev --all-extras
```

Verify the Docker Compose configuration:

```bash
docker compose config --quiet
```

## Dataset Preparation

The reference implementation uses the
[Rossmann Store Sales dataset](https://www.kaggle.com/competitions/rossmann-store-sales/data).

Download the required source files according to the dataset's
applicable access and usage conditions.

Place them under:

```text
data/raw/
├── train.csv
├── store.csv
└── test.csv
```

The training pipeline requires `train.csv` and `store.csv`.

The original Kaggle `test.csv` is optional.

Raw datasets and generated runtime artifacts are excluded from
version control.

### Verify Dataset Loading

```bash
uv run python - <<'PY'
from mlops_sales_forecasting.configs.loader import load_config
from mlops_sales_forecasting.data.raw.ingest import load_base_datasets

config = load_config()

train, store = load_base_datasets(
    config["paths"]["raw_data"]
)

print(f"Training rows: {len(train)}")
print(f"Store rows: {len(store)}")
print(
    f"Training period: "
    f"{train['Date'].min().date()} "
    f"to {train['Date'].max().date()}"
)
PY
```

## Local Services

The Docker Compose environment provides the following services:

| Service | Local address | Compose profile |
|---|---|---|
| Forecasting API | [localhost:8000](http://localhost:8000) | default |
| Swagger UI | [localhost:8000/docs](http://localhost:8000/docs) | default |
| MLflow | [localhost:5000](http://localhost:5000) | `tracking` |
| Prefect | [localhost:4200](http://localhost:4200) | `orchestration` |
| Streamlit | [localhost:8501](http://localhost:8501) | `monitoring` |
| Prometheus | [localhost:9090](http://localhost:9090) | `monitoring` |
| Alertmanager | [localhost:9093](http://localhost:9093) | `monitoring` |
| Grafana | [localhost:3000](http://localhost:3000) | `monitoring` |

Commands running on the host use local addresses.

Containers communicate through Docker Compose service names
such as `api`, `mlflow` and `prefect-server`.

## Start Tracking and Orchestration

Start MLflow and Prefect:

```bash
make mlflow-up
make prefect-up
```

Verify that the services are running:

```bash
make mlflow-ps
make prefect-ps
```

Configure host-side access:

```bash
export APP_ENV=dev
export MLFLOW_TRACKING_URI=http://localhost:5000
export PREFECT_API_URL=http://127.0.0.1:4200/api
```

## Configure Prefect

Create the local process work pool and register the deployments:

```bash
make prefect-pool
make prefect-deploy
```

During deployment, decline an additional interactive schedule for
`local-training`.

The scheduled `auto-retraining` deployment obtains its schedule
from [`prefect.yaml`](../prefect.yaml).

Start the worker in a separate terminal:

```bash
export PREFECT_API_URL=http://127.0.0.1:4200/api

make prefect-worker
```

The worker must remain active to execute deployment runs.

Inspect the registered deployments and work pools:

```bash
uv run prefect deployment ls
uv run prefect work-pool ls
```

## Train the Initial Model

With the source data available, MLflow running and the Prefect
worker active, trigger the regular training deployment:

```bash
uv run prefect deployment run \
  'mlops-sales-forecasting-training/local-training'
```

Inspect the execution through the Prefect UI.

The training lifecycle validates the dataset, constructs forecasting
features, trains and evaluates the model, registers the candidate
and applies the configured promotion policy.

An approved candidate produces an immutable serving release.

Verify the training and registration results in the MLflow UI.

The active local serving release is referenced by:

```text
artifacts/models/active_serving_release.json
```

An unsuccessful training or promotion run must be investigated
before proceeding with forecasting inference.

See [Testing and evaluation](evaluation.md) and
[Serving releases](serving-releases.md).

## Start the Forecasting API

Build and start the API container:

```bash
make api-rebuild
```

Inspect container status and logs:

```bash
make api-ps
make api-logs
```

### Verify Liveness

```bash
curl --fail --silent --show-error \
  http://localhost:8000/livez
```

### Verify Serving Readiness

```bash
curl --fail-with-body \
  http://localhost:8000/readyz
```

A valid loaded serving bundle produces HTTP `200` and the active
release identifier.

If no valid release has been loaded, readiness returns HTTP `503`
even when application liveness succeeds.

### Run a Forecast

Open the Swagger UI:

[http://localhost:8000/docs](http://localhost:8000/docs)

Use the `/predict` endpoint with the configured application API key
and a forecasting request compatible with the active serving release.

A complete example request and response are available in
[Forecasting API](api.md).

Forecast dates must be covered by the active release's known
calendar.

## Start Monitoring and Dashboards

Build and start the local monitoring environment:

```bash
make monitoring-rebuild
```

Verify the service status:

```bash
make monitoring-ps
```

The monitoring environment includes:

- forecasting API;
- MLflow;
- Streamlit;
- Prometheus;
- Alertmanager;
- Grafana.

The dashboard can also be started separately:

```bash
make dashboard-up
```

Open the Streamlit dashboard at:

[http://localhost:8501](http://localhost:8501)

Open Grafana at:

[http://localhost:3000](http://localhost:3000)

Grafana credentials are configured through the local environment.

### Monitoring Summary

Inspect the current application monitoring state:

```bash
curl --fail --silent --show-error \
  http://localhost:8000/monitoring/summary
```

Performance and feature-drift histories may initially be unavailable
until sufficient inference records and delayed ground truth exist.

See [Monitoring, SLOs and alerting](monitoring-and-slos.md) for
metric definitions, dashboards and monitoring requirements.

## Automated Retraining

The registered Prefect deployment evaluates the configured
retraining policy on its scheduled interval.

A manual evaluation can be triggered using:

```bash
uv run prefect deployment run \
  'mlops-sales-forecasting-auto-retraining/auto-retraining'
```

This operation evaluates the actual retraining policy and can
start a real candidate-training lifecycle.

A manual invocation does not bypass data-quality requirements,
minimum training volume, cooldown or other policy guardrails.

Valid delayed ground-truth batches are required for meaningful
retraining evaluation.

The expected input location is:

```text
data/raw/new_batches/ground_truth_*.csv
```

See [Retraining policy](retraining-policy.md) for the complete
decision logic.

## Reload an Active Serving Release

After a new serving release has been published and activated,
an already running local API can reload the active bundle.

Provide the configured API key in the shell environment, then run:

```bash
curl --fail-with-body \
  --request POST \
  --header "X-API-Key: ${API_KEY}" \
  http://localhost:8000/admin/reload
```

Verify the loaded release:

```bash
curl --fail-with-body \
  http://localhost:8000/readyz
```

The reload operation does not train a model or change the stored
active-release pointer.

A failed reload preserves an existing valid serving bundle.

See [Serving releases](serving-releases.md) and
[Operational reliability](operational-reliability.md).

## Lifecycle Simulation

The controlled lifecycle simulation compares a static champion
with a managed retraining and promotion lifecycle.

The simulation uses isolated workspaces and its own initial
serving release.

An existing development champion is not required.

Versioned reference results can be inspected through the
Lifecycle Simulation view of the Streamlit dashboard.

To reproduce the experiment, follow the dedicated
[Lifecycle simulation instructions](../examples/lifecycle_simulation/README.md).

The experimental methodology, observed results and AWS reproduction
are documented in [Testing and evaluation](evaluation.md).

## Quality Checks

Run the standard project quality checks:

```bash
make check
```

Run linting, tests and additional configuration checks explicitly:

```bash
uv run --locked ruff check .
uv run --locked pytest -q
docker compose config --quiet
git diff --check
```

For complete validation with optional AWS and MLflow-server
dependencies, use:

```bash
uv sync --locked --dev --all-extras

uv run --locked --all-extras ruff check .
uv run --locked --all-extras pytest -q
```

See [Testing and evaluation](evaluation.md) for the recorded
validation results and test coverage.

## Stop Local Services

Stop the running Docker Compose environment:

```bash
docker compose \
  --profile tracking \
  --profile orchestration \
  --profile monitoring \
  down
```

Stop foreground Prefect workers separately.

Docker volumes are retained unless explicitly removed.

Do not remove persisted volumes or local artifacts when
experiment history, model releases or monitoring evidence
must be preserved.

## Cloud Deployment

The local development environment does not require Google Cloud
or AWS credentials.

Cloud deployment uses separate infrastructure configuration and
environment-specific authentication.

See:

- [Google Cloud architecture](gcp-architecture.md)
- [AWS architecture](aws-architecture.md)

## Related Documentation

- [System architecture](architecture.md)
- [Forecasting API](api.md)
- [Serving releases](serving-releases.md)
- [Retraining policy](retraining-policy.md)
- [Monitoring and SLOs](monitoring-and-slos.md)
- [Testing and evaluation](evaluation.md)
- [Operational reliability](operational-reliability.md)