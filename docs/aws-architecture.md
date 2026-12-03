# AWS Architecture

## Purpose

This document describes the AWS reference architecture for the forecasting
system, including cloud training, persistent model registration, portable
serving releases and authenticated inference.

The implementation reuses the shared forecasting pipeline, promotion
guardrails and retraining policy while providing AWS-specific infrastructure
and operational adapters.

## Deployment Architecture

```mermaid
flowchart TD
    GH[GitHub Actions] --> OIDC[AWS IAM and OIDC]
    OIDC --> TF[Terraform]
    TF --> STATE[Terraform state in S3]
    TF --> ECR[Elastic Container Registry]
    TF --> ECS[ECS infrastructure]

    ECR --> TRAIN[Fargate lifecycle task]
    ECR --> API[Fargate forecasting API]
    ECR --> ML[MLflow service]

    DATA[S3 training and monitoring data] --> TRAIN
    TRAIN -->|tracking and registration| ML
    ML --> RDS[RDS PostgreSQL]
    ML --> ART[S3 model artifacts]

    TRAIN -->|approved release| RELEASE[S3 serving releases]
    RELEASE --> API

    CLIENT[HTTPS client] --> GW[API Gateway]
    GW --> ALB[Internal load balancer]
    ALB --> API
    API -->|inference history| DATA

    SM[Secrets Manager] --> API
    SM --> ML

    class GH,TF,TRAIN automation
    class OIDC,STATE,ECR,ECS,DATA,RDS,ART,GW,ALB,SM,CLIENT infrastructure
    class ML,RELEASE,API success

    classDef infrastructure fill:#E8F0ED,stroke:#8BA99E,color:#123B35
    classDef automation fill:#D8F3E8,stroke:#00866E,color:#123B35
    classDef success fill:#00866E,stroke:#006B58,color:#FFFFFF
    linkStyle default stroke:#8BA99E,stroke-width:1.5px
```

Training, model registration and API serving operate as separate runtime
components. Persistent data and model artifacts are shared through S3
and MLflow rather than a shared container filesystem.

## Cloud Components

| Component | Responsibility |
|---|---|
| ECS/Fargate | Training tasks, API serving and MLflow |
| S3 | Application data, monitoring records, model artifacts and serving releases |
| ECR | Immutable API, training and MLflow container images |
| RDS PostgreSQL | Persistent MLflow metadata and model registry |
| API Gateway | HTTPS ingress |
| Application Load Balancer | Internal routing to ECS services |
| Lambda | MLflow bearer-token authorization |
| Secrets Manager | Application credentials and database secrets |
| CloudWatch | Container and gateway logging |
| IAM and OIDC | Deployment and runtime authentication |
| Terraform | Reproducible infrastructure configuration |

The application infrastructure is defined in
[`infrastructure/terraform-aws/`](../infrastructure/terraform-aws/).

The deployment identity and separate Terraform state bucket are prerequisites
outside this application module. Remote state uses encrypted S3 storage
and state locking.

## Deployment Lifecycle

The AWS implementation provides four dedicated GitHub Actions workflows:

| Workflow | Responsibility |
|---|---|
| [`deploy-aws.yml`](../.github/workflows/deploy-aws.yml) | Infrastructure planning, image publication and deployment |
| [`lifecycle-aws.yml`](../.github/workflows/lifecycle-aws.yml) | Training, retraining, simulation, refresh and model rollback |
| [`rollback-aws.yml`](../.github/workflows/rollback-aws.yml) | Application-image rollback |
| [`verify-mlflow-aws.yml`](../.github/workflows/verify-mlflow-aws.yml) | MLflow persistence verification |

Deployment follows a plan-before-apply model.

Plan-only execution previews infrastructure changes without creating
repositories, publishing images or updating the running application.

An applying deployment builds the required container images, resolves
their ECR digests and creates a fresh Terraform plan.

The initial infrastructure can be provisioned with forecasting serving
disabled. Training and initial champion publication can therefore complete
before the API is started.

Deployment and lifecycle workflows for the same environment share a
concurrency group.

## Authentication and Trust Boundaries

GitHub Actions authenticates through OpenID Connect using short-lived
AWS role credentials.

Deployment, ECS execution and application runtime permissions are
separated.

The forecasting API uses HTTPS through API Gateway and an internal
Application Load Balancer.

Security groups restrict application ingress and database access.
The API and MLflow tasks use public IP addresses for outbound connectivity,
but their application ports are not directly exposed to the internet.

Traffic between API Gateway, the load balancer and application containers
uses HTTP within the VPC. The reference deployment does not provide
end-to-end TLS.

Application credentials are stored in Secrets Manager.

The forecasting API task can read serving artifacts and write permitted
monitoring records. It cannot activate or overwrite serving releases.

### Public API Routes

| Route | Authentication |
|---|---|
| `GET /livez` | Public |
| `GET /readyz` | Public |
| `GET /docs` | Public |
| `GET /openapi.json` | Public |
| `POST /predict` | Application API key |

Prediction authentication is enforced by FastAPI.

Administrative and monitoring endpoints are not exposed through the
public AWS gateway.

## Managed MLflow

The optional managed MLflow infrastructure provides persistent experiment
tracking and model registration independently of training tasks.

```mermaid
flowchart TD
    CLIENT[MLflow client] -->|HTTPS and bearer token| GW[API Gateway]
    GW --> AUTH{Lambda authorizer}
    SM[Secrets Manager] --> AUTH
    AUTH -->|authorized| ALB[Internal load balancer]
    AUTH -->|unauthorized| DENY[Reject request]
    ALB --> ML[MLflow on ECS/Fargate]
    SM -->|database credentials| ML
    ML --> RDS[RDS PostgreSQL]
    CLIENT -->|AWS credentials| S3[S3 artifact storage]
    ML -->|artifact access| S3

    class CLIENT automation
    class GW,ALB,SM,RDS,S3 infrastructure
    class AUTH pending
    class DENY terracotta
    class ML success

    classDef infrastructure fill:#E8F0ED,stroke:#8BA99E,color:#123B35
    classDef automation fill:#D8F3E8,stroke:#00866E,color:#123B35
    classDef success fill:#00866E,stroke:#006B58,color:#FFFFFF
    classDef terracotta fill:#F3E2DC,stroke:#BF735F,color:#633C32
    classDef pending fill:#FFF2D6,stroke:#C9A04A,color:#70591E
    linkStyle default stroke:#8BA99E,stroke-width:1.5px
```

MLflow stores experiment metadata, metrics, registered model versions
and aliases in PostgreSQL on Amazon RDS.

Model files and other run artifacts are stored in S3.

Clients transfer artifacts directly through S3 using their AWS credentials,
avoiding API Gateway request-size limitations for large model files.

Tracking and registry requests use the authenticated HTTPS endpoint.

The database uses encrypted storage, has no public database endpoint
and requires TLS for client connections. Database credentials are
generated and managed by RDS.

An externally provided MLflow service remains supported as an alternative
to the included infrastructure.

## Cloud Training and Model Lifecycle

The Fargate training task executes the shared lifecycle through
`mlops_sales_forecasting.aws.lifecycle`.

The task reads training data from S3, executes the existing forecasting
pipeline, registers candidates in MLflow and publishes portable serving
releases after successful promotion.

| Operation | Responsibility |
|---|---|
| `train` | Training, evaluation, registration and gated promotion |
| `auto-retrain` | Monitoring refresh and policy-controlled retraining |
| `simulate` | Isolated lifecycle simulation |
| `refresh` | Reload the active serving release through ECS |
| `rollback-model` | Restore a previous registered serving release |

Scheduled retraining is opt-in. The provided workflow evaluates the
development environment daily at 05:00 UTC when enabled.

Prefect can connect to an externally supplied API. Otherwise, each task
uses a temporary local Prefect server without persistent central run history.

See [Retraining policy](retraining-policy.md) for the shared decision
logic and promotion boundaries.

### Optional SageMaker Training

The project also provides an isolated SageMaker-compatible training
entry point, a containerized training environment and a prepared
training-job configuration.

The Terraform infrastructure includes the required SageMaker execution
role and CloudWatch logging configuration.

The training entry point supports:

- isolated training configuration;
- model training and evaluation;
- candidate artifact export;
- SageMaker input and output channels.

Local training, container-based execution and automated configuration
tests have been verified.

Execution on SageMaker remains unverified because the required
AWS training-instance quota was unavailable.

The complete registry-backed model lifecycle currently targets
ECS/Fargate. SageMaker is an additional isolated training option,
not an alternative implementation of the complete lifecycle.

## Serving Releases and Rollback

The forecasting API loads a complete portable serving bundle from S3.

The AWS implementation supports conditional active-pointer updates and
validates release artifacts before activation.

A running API service can be refreshed through an ECS rolling deployment.
The lifecycle checks that readiness reports the expected release.

Application and model versions are managed independently:

| Layer | Update and rollback mechanism |
|---|---|
| Application image | Terraform-managed ECR image digest |
| Forecasting model | Registered model version and portable S3 release |
| Active serving state | Release pointer and ECS refresh |

Model rollback restores a previous validated release and its registered
champion alias.

Application-image rollback preserves the active model release and
training image.

The deployed API does not require access to MLflow at inference time
when a complete portable release is available.

See [Serving releases](serving-releases.md) for release contracts and
[Operational reliability](operational-reliability.md) for recovery behavior.

## Cloud Lifecycle Simulation

The AWS training task supports the same isolated lifecycle simulation
as the local implementation.

The full 95-day comparison was successfully executed on ECS/Fargate
on November 18, 2026, using S3 inputs and the shared MLflow service.

Simulation-specific model registration, mutable forecasting state and
serving reloads remain isolated from the live forecasting API.

Completed evaluation reports are persisted in S3.

See [Testing and evaluation](evaluation.md) for the experimental
methodology and results.

## Verified AWS Deployment

The registry-backed development system was verified in Stockholm
(`eu-north-1`) on November 18, 2026.

Verification covered:

- keyless GitHub Actions authentication and Terraform deployment;
- managed MLflow and persistent registry operations;
- cloud training from S3;
- initial champion registration and release publication;
- portable serving-release loading;
- authenticated forecasting inference;
- registry persistence across MLflow task replacement.

![AWS deployment and serving checks](images/aws-deployment-and-serving-checks.png)

![Running AWS forecasting API](images/aws-ecs-api-service.png)

### Managed MLflow Persistence

The persistence workflow replaced the running MLflow task and verified
that an existing registered model remained accessible through its alias.

Model metadata persisted in RDS and model artifacts remained available
in S3.

![Running MLflow service](images/aws-ecs-mlflow-service.png)

![Persistent MLflow database](images/aws-rds-mlflow-database.png)

### Live Model Switch and Rollback

A separate integration check verified live serving-release replacement
and recovery.

The test switched the registered champion and active serving release
from model version 1 to version 2, refreshed ECS and verified readiness
and authenticated inference.

The existing model rollback operation then restored version 1 and
its associated serving release.

![Verified AWS model switch and rollback](images/aws-api-release-switch-and-rollback.png)

![MLflow registry after rollback](images/aws-registry-after-rollback.png)

Both versions deliberately used identical model weights.

The test verifies live release activation, registry alignment, ECS
refresh and model rollback rather than forecast-quality improvement.

## Functional Comparison with Google Cloud

Both cloud implementations reuse the shared forecasting and
model-lifecycle services.

| Capability | Google Cloud | AWS |
|---|---|---|
| Object storage | GCS | S3 |
| Container registry | Artifact Registry | ECR |
| Forecasting API | Cloud Run | ECS/Fargate |
| Cloud training worker | External execution | ECS/Fargate |
| Managed MLflow infrastructure | Not provisioned | Optional ECS/RDS/S3 stack |
| Deployment authentication | Workload Identity Federation | OIDC |
| API authentication | IAM and API key | API key through HTTPS gateway |
| Release activation | Active GCS pointer | Conditional S3 pointer |
| Application rollback | Cloud Run revision | ECR image digest |
| Model rollback | Serving-release operations | Registry alignment and ECS refresh |
| Central Prefect service | External service | External service |
| Managed metrics infrastructure | Not provisioned | Not provisioned |
| Alternative managed training | Not included | SageMaker-compatible training prepared |

See [Google Cloud architecture](gcp-architecture.md) for the
complementary Cloud Run implementation.

## Infrastructure Lifecycle and Teardown

Training tasks execute on demand.

Forecasting serving can be disabled independently of training and
storage infrastructure.

The managed MLflow task can also be stopped independently, although
its database and load balancer may continue to generate costs.

The Terraform-managed application infrastructure supports complete
teardown subject to explicit data-retention and deletion safeguards.

These safeguards include:

- RDS deletion protection;
- a required final database snapshot;
- protection against forced deletion of non-empty S3 buckets;
- protection against forced deletion of non-empty ECR repositories;
- reviewed Terraform destruction plans.

The separate Terraform state bucket and account-level deployment identity
are outside the application module's teardown boundary.

Retained snapshots, storage and other resources may continue to generate
costs after application teardown.

## Operational Scope and Limitations

| Capability | Verification status |
|---|---|
| Cloud deployment and authenticated inference | Verified |
| Cloud training and initial champion publication | Verified |
| Managed MLflow and registry persistence | Verified |
| Live model release switch and rollback | Verified |
| Isolated 95-day lifecycle simulation | Verified |
| Manual monitoring refresh and cooldown skips | Verified |
| Automatic live API refresh after quality-driven promotion | Implemented; live verification pending |
| Scheduled AWS retraining | Implemented; scheduled execution verification pending |
| Application-image rollback | Implemented; live verification pending |
| Application infrastructure teardown | Supported; completed managed-stack teardown not documented |
| SageMaker-compatible training | Implemented and locally tested; cloud execution unverified |

The reference deployment uses single-instance API and MLflow services,
a single-Availability-Zone database and shared project-level credentials.

High availability, multi-user registry authorization, persistent central
orchestration and managed monitoring infrastructure are outside the
reference deployment scope.

The screenshots and runtime results describe dated development
verification runs, not continuous service availability or contractual
service-level guarantees.

## Related Documentation

- [System architecture](architecture.md)
- [Google Cloud architecture](gcp-architecture.md)
- [Serving releases](serving-releases.md)
- [Retraining policy](retraining-policy.md)
- [Operational reliability](operational-reliability.md)
- [Testing and evaluation](evaluation.md)