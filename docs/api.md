# Forecasting API

## Purpose

The FastAPI application exposes the active forecasting model through
a versioned, authenticated HTTP interface.

It separates prediction execution, serving readiness, administrative
operations and operational monitoring.

Clients submit store-level forecasting inputs without constructing
the complete model feature vector themselves.

The API uses the active serving release to resolve model features,
forecasting state, store metadata and known calendar information.

## API Overview

The default local API address is:

```text
http://localhost:8000
```

Interactive API documentation is available through:

- [Swagger UI](http://localhost:8000/docs)
- [OpenAPI schema](http://localhost:8000/openapi.json)

| Method | Endpoint | Purpose | API key |
|---|---|---|---|
| `GET` | `/livez` | Application liveness | No |
| `GET` | `/readyz` | Serving-bundle readiness | No |
| `POST` | `/predict` | Batch forecasting | Yes |
| `POST` | `/admin/reload` | Reload the active serving release | Yes |
| `GET` | `/metrics` | Prometheus metrics | No |
| `GET` | `/monitoring/summary` | Aggregated monitoring state | No |

The monitoring endpoints are intentionally excluded from the generated
OpenAPI schema.

Cloud infrastructure may impose additional authentication requirements
or restrict individual routes.

![Forecasting API OpenAPI contract](images/api-openapi-contract.png)

## Authentication

Prediction and administrative operations require the configured
application API key.

Clients provide the key through the following HTTP header:

```text
X-API-Key: YOUR_API_KEY
```

The application compares the submitted key with its configured value
using a constant-time comparison function.

| Authentication condition | HTTP status |
|---|---:|
| Valid API key | Request proceeds |
| Missing API key | `401` |
| Invalid API key | `403` |
| Authentication not configured | `503` |

Protected endpoints do not become anonymously accessible when the
application API key is missing from the server configuration.

Cloud deployment credentials and application API keys are separate
authentication mechanisms.

## Prediction Endpoint

```text
POST /predict
```

The endpoint accepts a non-empty list of forecasting input records
inside an `inputs` object.

Additional top-level request fields are not accepted.

### Example Request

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
    },
    {
      "Store": 2,
      "Date": "2015-04-28",
      "Open": 0,
      "Promo": 0,
      "StateHoliday": "0",
      "SchoolHoliday": 0
    }
  ]
}
```

The example date must be covered by the active release's forecasting
calendar. Adjust the request when using a different serving release.

### Input Fields

The reference Rossmann request uses the following fields:

| Field | Description |
|---|---|
| `Store` | Store identifier |
| `Date` | Requested forecast date |
| `Open` | Store-open indicator |
| `Promo` | Promotion indicator |
| `StateHoliday` | State-holiday category |
| `SchoolHoliday` | School-holiday indicator |

Store metadata, historical forecasting features and the known calendar
are resolved from the active serving bundle.

Clients do not need to submit the complete engineered model feature
vector.

The final input contract is enforced by the forecasting validation
and feature-construction layers.

### Example Response

```json
{
  "status": "success",
  "release_id": "release-example",
  "predictions": [
    {
      "row_index": 0,
      "horizon_step": 1,
      "prediction": 4967.65
    },
    {
      "row_index": 1,
      "horizon_step": 1,
      "prediction": 0.0
    }
  ]
}
```

The response is illustrative. Actual predictions depend on the active
model release, forecasting state and submitted inputs.

| Response field | Meaning |
|---|---|
| `status` | Successful prediction status |
| `release_id` | Serving release used for prediction |
| `row_index` | Zero-based position of the corresponding input record |
| `horizon_step` | Forecast horizon step, currently fixed to `1` |
| `prediction` | Predicted sales on the original target scale |

The API returns one prediction per submitted input record.

## Forecasting Execution

```mermaid
flowchart TD
    A[Forecasting request] --> B[Authentication and input validation]
    B --> C[Resolve active serving bundle]
    C --> D[Construct forecasting features]
    D --> E[Align model input columns]
    E --> F[XGBoost inference]
    F --> G[Inverse target transformation]
    G --> H[Apply forecasting business rules]
    H --> I[Build prediction response]
    I --> J[Return forecasts and release ID]
    I --> K[Inference monitoring]

    class A,C infrastructure
    class B,D,E,F,G,H,I,K automation
    class J success

    classDef infrastructure fill:#E8F0ED,stroke:#8BA99E,color:#123B35
    classDef automation fill:#D8F3E8,stroke:#00866E,color:#123B35
    classDef success fill:#00866E,stroke:#006B58,color:#FFFFFF
    linkStyle default stroke:#8BA99E,stroke-width:1.5px
```

The prediction service converts the submitted records into a validated
DataFrame.

Forecasting features are constructed using the validated input and
the metadata, state and calendar associated with the serving release.

The resulting feature columns are aligned with the loaded model's
expected input contract.

Model outputs must be numeric, finite and match the number of submitted
input records.

The configured target transformation is inverted before returning
predictions.

The reference implementation applies forecasting-specific business
rules, including zero sales for closed stores when the applicable
store-open information is available.

Predictions are rounded to two decimal places.

## Forecasting Semantics

The API supports batch prediction rather than exposing the internal
model feature representation directly.

Every accepted input record produces one forecast.

The current response contract uses `horizon_step=1`.

The endpoint does not expose a recursive multi-step forecasting
interface that automatically generates a sequence of future forecasts
and feeds previous predictions into subsequent horizon steps.

Forecasting state and known calendar information belong to the
active serving release.

Requested stores and forecast dates must be compatible with that
release's forecasting artifacts.

Extending the reference implementation to additional forecast
horizons requires an appropriate feature-state and evaluation strategy.

## Input Validation and Error Handling

Validation is performed at multiple layers:

- Pydantic validates the HTTP request and response structure.
- Pandera validates the forecasting input DataFrame.
- The forecasting feature provider resolves task-specific features.
- The prediction service validates model input and output contracts.

| HTTP status | Meaning |
|---|---|
| `200` | Successful request |
| `401` | Required API key missing |
| `403` | Invalid API key |
| `422` | Request or forecasting validation failed |
| `503` | Required authentication, configuration or serving state unavailable |
| `500` | Unexpected application error |

Invalid requests are not silently converted into successful forecasts.

Application readiness is independent of request validity. An HTTP
`422` response does not imply that the serving system is unavailable.

## Health and Readiness

The API distinguishes process health from model availability.

### Liveness

```bash
curl --fail http://localhost:8000/livez
```

Successful response:

```json
{
  "status": "live"
}
```

Liveness confirms that the HTTP application is running.

It does not establish that a forecasting model is available.

### Serving Readiness

```bash
curl --fail-with-body http://localhost:8000/readyz
```

Example ready response:

```json
{
  "status": "ready",
  "active_release_id": "release-example"
}
```

When no valid serving bundle is available, readiness returns HTTP
`503` with the unavailable status, reason and active release ID,
where available.

The application can therefore remain live while forecasting is
temporarily unavailable.

![Forecasting API serving readiness](images/api-serving-readiness.png)

## Administrative Reload

```text
POST /admin/reload
```

The authenticated reload endpoint loads the serving bundle referenced
by the active-release configuration.

Example:

```bash
curl --fail-with-body \
  --request POST \
  --header "X-API-Key: ${API_KEY}" \
  http://localhost:8000/admin/reload
```

Example successful response:

```json
{
  "status": "success",
  "previous_release_id": "release-previous",
  "active_release_id": "release-current"
}
```

The model manager loads and validates the replacement bundle before
atomically replacing the current in-memory bundle.

If loading or validation fails, the endpoint returns HTTP `503`.

An existing valid bundle remains available for prediction, and its
serving readiness is preserved.

The failure is recorded as the most recent reload error.

Reloading does not train a model, evaluate a candidate or change the
active-release pointer.

See [Serving releases](serving-releases.md) for publication and
activation behavior.

## Monitoring and Metrics

The API exposes operational monitoring through two dedicated endpoints.

| Endpoint | Output |
|---|---|
| `/metrics` | Prometheus-compatible metrics |
| `/monitoring/summary` | Aggregated operational monitoring state |

Prediction events record operational metadata such as request ID,
release ID, model version, batch size, execution duration and status.

Failures in operational event logging or metric recording do not
automatically invalidate an otherwise successful prediction.

Inference monitoring persistence is separately configurable.

When enabled, the application records prediction data and allowlisted
features for delayed-ground-truth evaluation and feature-drift
monitoring.

Inference persistence can either log storage failures and continue
or propagate them, depending on the configured `fail_on_error` policy.

See [Monitoring and SLOs](monitoring-and-slos.md) for monitoring
metrics, persistence and evaluation behavior.

## Cloud Exposure

The same application is used for local and cloud serving.

Cloud infrastructure defines the external access boundaries.

| Environment | Access model |
|---|---|
| Local Docker Compose | Local HTTP and application API key |
| Google Cloud Run | Cloud Run IAM by default, plus application API key |
| AWS ECS/Fargate | HTTPS gateway with application API key on protected routes |

The AWS gateway exposes health, OpenAPI documentation and prediction
routes.

Administrative and monitoring endpoints are not exposed through the
public AWS gateway.

Monitoring endpoints do not have application-level API-key protection
and should remain restricted to authorized infrastructure or networks.

See [Google Cloud architecture](gcp-architecture.md) and
[AWS architecture](aws-architecture.md) for deployment-specific
authentication and routing.

## API Testing

Integration tests cover the application routers:

- `tests/integration/test_prediction_api.py`
- `tests/integration/test_health_api.py`
- `tests/integration/test_admin_api.py`
- `tests/integration/test_metrics_api.py`
- `tests/integration/test_monitoring_api.py`

Additional unit tests cover request schemas, API bootstrap and
forecasting prediction services.

Run the dedicated API integration tests:

```bash
uv run --locked --all-extras pytest -q \
  tests/integration/test_prediction_api.py \
  tests/integration/test_health_api.py \
  tests/integration/test_admin_api.py \
  tests/integration/test_metrics_api.py \
  tests/integration/test_monitoring_api.py
```

See [Testing and evaluation](evaluation.md) for the broader
automated validation scope.

## Related Documentation

- [System architecture](architecture.md)
- [Local development](local-development.md)
- [Serving releases](serving-releases.md)
- [Monitoring and SLOs](monitoring-and-slos.md)
- [Operational reliability](operational-reliability.md)
- [Google Cloud architecture](gcp-architecture.md)
- [AWS architecture](aws-architecture.md)