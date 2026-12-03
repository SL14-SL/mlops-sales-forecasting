# Monitoring, SLOs and Alerting

## Purpose

The monitoring architecture separates operational service health
from forecasting quality and model lifecycle evidence.

It provides visibility into:

- API availability, errors and latency;
- serving-bundle readiness;
- prediction execution and output distributions;
- forecast quality after delayed ground truth arrives;
- feature drift;
- automated-retraining decisions;
- estimated training costs.

Individual monitoring signals do not directly authorize model
replacement. Retraining and promotion remain subject to independent
policy decisions.

## Monitoring Layers

| Layer | Source | Primary consumer |
|---|---|---|
| Service metrics | FastAPI middleware | Prometheus and Grafana |
| Serving readiness | `ModelManager` | Health endpoints and alerts |
| Prediction metrics | Prediction router and model observability | Grafana |
| Inference history | Allowlisted Parquet partitions | Monitoring refresh |
| Forecast performance | Predictions and delayed ground truth | Retraining policy |
| Feature drift | Reference and inference features | Retraining policy |
| Retraining state | Persisted lifecycle decisions | API summary and Streamlit |
| Training costs | MLflow runs and configured hourly rate | Streamlit |

## Operational Metrics

The API exposes Prometheus-compatible metrics at:

```text
http://localhost:8000/metrics
```

The local Prometheus configuration scrapes the API every 15 seconds.

### Service Metrics

- HTTP request counts and status codes;
- request rate and server-error ratio;
- request latency distribution and p95 latency;
- availability and latency SLI ratios;
- remaining error-budget ratio;
- serving readiness.

### Prediction and Model Metrics

- prediction request and observation rates;
- prediction error ratio;
- p95 prediction latency;
- forecast value distribution;
- forecast-horizon distribution;
- forecast RMSE, MAE and bias after feedback;
- number of features currently marked as drifted.

The reference prediction endpoint currently returns `horizon_step=1`.

Recording rules are defined in:

[`monitoring/prometheus/recording_rules.yml`](../monitoring/prometheus/recording_rules.yml)

## Service-Level Objectives

The provided recording rules and alerts implement the following
reference objectives and operational targets:

| Objective | Target |
|---|---:|
| API availability | At least 99.5% |
| API p95 request latency | At most 1 second |
| Prediction error ratio | At most 5% |
| Prediction p95 latency | At most 1 second |
| Serving readiness | Complete serving bundle available |

The latency SLI additionally measures the proportion of requests
completed within one second over a rolling five-minute window.

The error-budget recording rule uses an allowed server-error
ratio of 0.5%.

These values represent demonstration objectives rather than
contractually guaranteed service levels.

They must be calibrated against representative traffic,
business requirements and infrastructure capacity.

## Alert Rules

| Alert | Condition | Duration | Severity |
|---|---|---:|---|
| `MlopsApiDown` | API scrape target unavailable | 2 min | critical |
| `MlopsApiHighServerErrorRate` | Server errors above 5% with meaningful traffic | 5 min | warning |
| `MlopsApiHighP95Latency` | API p95 latency above 1 second with meaningful traffic | 5 min | warning |
| `PredictionErrorRateHigh` | Prediction error ratio above 5% | 10 min | warning |
| `PredictionLatencyHigh` | Prediction p95 latency above 1 second | 10 min | warning |
| `MlopsServingBundleNotReady` | API reachable but no complete bundle ready | 2 min | critical |

The alert thresholds are distinct from the service-level objectives.

An alert may indicate an operational issue without necessarily
establishing that the forecasting model requires retraining.

Alert definitions are maintained in:

- [`alerts.yml`](../monitoring/prometheus/alerts.yml)
- [`serving_readiness.yml`](../monitoring/prometheus/serving_readiness.yml)

## Alertmanager

The local Alertmanager instance is available at:

[http://localhost:9093](http://localhost:9093)

| Setting | Configured behavior |
|---|---|
| Alert grouping | Alert name, service and severity |
| Initial group wait | 15 seconds |
| Group interval | 5 minutes |
| Repeat interval | 4 hours |
| Inhibition | Matching warnings suppressed while a critical alert is active |

The default `local-alerts` receiver does not deliver external
notifications.

Customer deployments require an approved notification receiver,
such as a webhook, email or incident-management integration.

Configuration:

[`monitoring/alertmanager/alertmanager.yml`](../monitoring/alertmanager/alertmanager.yml)

## Grafana Dashboards

Grafana is available locally at:

[http://localhost:3000](http://localhost:3000)

Administrative credentials are configured through
`GRAFANA_ADMIN_USER` and `GRAFANA_ADMIN_PASSWORD`.

Prometheus is provisioned automatically as the default data source.

| Dashboard | Purpose |
|---|---|
| `api-overview.json` | API traffic, errors and latency |
| `slo-overview.json` | Availability, latency SLI and error budget |
| `prediction-overview.json` | Prediction traffic, failures and execution latency |
| `model-observability.json` | Forecast quality, output distributions and feature drift |

### SLO Overview

![Grafana availability, error budget and latency dashboard](images/grafana-slo-overview.png)

The SLO overview derives operational service indicators from
Prometheus recording rules.

### Prediction Overview

![Grafana prediction monitoring dashboard](images/grafana-prediction-overview.png)

The prediction overview provides visibility into forecasting
request activity and execution behavior.

Dashboard definitions are maintained under:

[`monitoring/grafana/dashboards/`](../monitoring/grafana/dashboards/)

## Streamlit Operations Dashboard

The operations dashboard is available locally at:

[http://localhost:8501](http://localhost:8501)

It combines persisted operational and model-quality evidence,
including:

- serving readiness and active release;
- rolling forecast performance;
- feature-drift results;
- latest retraining decision;
- MLflow-based training-cost estimates;
- monthly training-cost scenarios.

Training-cost estimates use recorded training durations and
configured hourly rates.

They are estimates rather than actual cloud billing measurements.

The Lifecycle Simulation view compares the static champion
with the managed retraining scenario.

See [Testing and evaluation](evaluation.md) for the documented
experiment and reference results.

## Inference History

When inference monitoring is enabled, successful predictions
produce allowlisted monitoring records.

The logical storage layout is:

```text
data/predictions/history/date=YYYY-MM-DD/
```

Records contain the information required for delayed-label
evaluation and feature-drift analysis:

- request and release identifiers;
- store identifier and forecast date;
- prediction value;
- selected monitored features;
- event timestamp.

Technical application logs do not contain raw request payloads
or individual prediction values.

Inference monitoring records are distinct from technical logs
and require appropriate storage access controls.

The configured storage abstraction supports local filesystems,
Google Cloud Storage and Amazon S3.

### Persistence Failure Policy

The inference-logging configuration controls whether persistence
failures interrupt prediction execution.

| `monitoring.inference_logging.fail_on_error` | Behavior |
|---|---|
| `false` | Log the failure and continue serving |
| `true` | Propagate the persistence error |

The reference configuration favors continued prediction availability.

See [Operational reliability](operational-reliability.md) for
the corresponding failure boundaries.

## Delayed Ground Truth

Ground-truth batches are supplied as CSV files matching:

```text
data/raw/new_batches/ground_truth_*.csv
```

Each row must contain at least:

- `Store`;
- `Date`;
- `Sales`.

Monitoring refresh rebuilds cumulative ground truth from the
available batches.

When duplicate `Store` and `Date` combinations exist, the latest
available value is retained.

The refresh produces:

| Artifact | Purpose |
|---|---|
| `cumulative_ground_truth.csv` | Consolidated observed sales |
| `performance_rolling.parquet` | Historical rolling forecast metrics |
| `feature_drift_history.parquet` | Historical feature-drift evaluations |

These artifacts are stored under the configured monitoring path,
represented locally by `data/monitoring/`.

## Forecast Performance

Persisted predictions are joined with delayed ground truth
using the configured forecasting keys.

The monitoring layer calculates rolling RMSE, MAE, forecast
bias and evaluated sample counts.

The development configuration uses:

| Setting | Value |
|---|---:|
| Rolling evaluation window | 7 days |
| Minimum matched observations | 500 |
| RMSE degradation limit | 1375.0 |
| MAE degradation limit | 990.0 |
| Absolute bias degradation limit | 900.0 |
| Required consecutive degraded windows | 2 |

Performance degradation must persist across the configured
number of evaluation windows before it becomes retraining evidence.

Missing or insufficient ground truth does not establish
successful model performance.

## Feature Drift

Feature-drift evaluation compares recent inference features
with the validated training reference.

### Monitored Features

| Feature type | Features |
|---|---|
| Numeric | `CompetitionDistance` |
| Categorical | `Promo`, `Store`, `StoreType`, `Assortment`, `StateHoliday` |

### Numeric Drift

Numeric features are evaluated using the two-sample
Kolmogorov-Smirnov test.

Both conditions must be satisfied:

| Condition | Threshold |
|---|---:|
| KS test p-value | Below 0.01 |
| KS statistic | Above 0.10 |

### Categorical Drift

Categorical features are evaluated using a chi-square
goodness-of-fit comparison.

The configured p-value threshold is 0.01.

### Evaluation Requirements

| Setting | Value |
|---|---:|
| Current inference lookback | 14 days |
| Minimum reference observations | 50 |
| Minimum current observations | 50 |
| Required consecutive drift windows | 2 |

Feature drift must persist for the same feature across
consecutive evaluation windows.

A single drift detection is not sufficient to authorize
automatic retraining.

Feature drift indicates a change in observed input distributions.
It does not independently establish forecast-quality degradation.

## Retraining Evidence

The signal collector combines persisted performance and
feature-drift evidence with the current lifecycle state.

The policy evaluates whether training is justified and
permitted by its safety guardrails.

Monitoring evidence does not bypass training-data requirements,
cooldown, duplicate-decision checks or independent promotion
criteria.

See [Retraining policy](retraining-policy.md) for the complete
decision order and configured retraining limits.

## Monitoring Summary API

The latest persisted operational state is exposed through:

```text
GET /monitoring/summary
```

Example local request:

```bash
curl --fail --silent --show-error \
  http://localhost:8000/monitoring/summary
```

The response includes:

- generation timestamp;
- serving readiness;
- active release ID;
- latest reload error;
- latest rolling forecast performance;
- latest feature-drift evaluation;
- latest persisted retraining state.

Unavailable monitoring histories are reported explicitly
rather than represented by fabricated zero values.

See [Forecasting API](api.md) for endpoint access and
authentication boundaries.

## Local and Cloud Monitoring

The monitoring implementation separates application-level
evidence from the infrastructure used to collect and visualize it.

| Component | Local | Google Cloud | AWS |
|---|---|---|---|
| Application metrics | Prometheus endpoint | Application endpoint | Application endpoint |
| Inference storage | Local filesystem | GCS support | S3 support |
| Monitoring artifacts | Local filesystem | GCS support | S3 support |
| Monitoring refresh | Local execution or Prefect | External execution required | Fargate lifecycle task |
| Managed Prometheus and Grafana | Docker Compose services | Not provisioned | Not provisioned |
| Training-cost dashboard | Streamlit | Not provisioned | Not provisioned |

Local monitoring services are provided through Docker Compose.

The cloud infrastructure does not provision a complete managed
observability stack.

AWS monitoring refresh and policy evaluation have been verified
through the cloud lifecycle task.

GCS-backed monitoring persistence is supported by the application
but has not been verified end to end in the deployed reference
environment.

Cloud-specific runtime access and verification boundaries are
documented in:

- [Google Cloud architecture](gcp-architecture.md)
- [AWS architecture](aws-architecture.md)

## Operational Boundaries

The monitoring implementation provides operational evidence,
not a complete production monitoring service.

Important limitations include:

- demonstration SLOs and configurable thresholds;
- dependency on representative delayed ground truth;
- potentially incomplete evidence after persistence failures;
- no external Alertmanager receiver enabled by default;
- estimated rather than measured cloud training costs;
- no provisioned managed cloud observability stack.

Customer deployments require appropriate retention policies,
access controls, alert routing and workload-specific calibration.

## Related Documentation

- [System architecture](architecture.md)
- [Local development](local-development.md)
- [Forecasting API](api.md)
- [Retraining policy](retraining-policy.md)
- [Serving releases](serving-releases.md)
- [Testing and evaluation](evaluation.md)
- [Operational reliability](operational-reliability.md)
- [Google Cloud architecture](gcp-architecture.md)
- [AWS architecture](aws-architecture.md)