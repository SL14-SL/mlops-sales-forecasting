# Google Cloud Architecture

## Purpose

This document describes the Google Cloud reference architecture, its deployment
and serving boundaries, and the verified application rollback behavior.

The Google Cloud implementation demonstrates how a trained forecasting model
can be deployed as an authenticated, reproducible serving system without
requiring the original training environment at inference time.

The reference deployment focuses on:

- reproducible infrastructure managed with Terraform;
- keyless deployment authentication;
- immutable application images;
- portable forecasting releases;
- independent application and model-release lifecycles;
- controlled deployment and rollback;
- authenticated online forecasting.

## Deployment Architecture

```mermaid
flowchart TD
    DEV[Developer] --> GH[GitHub Actions]
    GH --> WIF[Workload Identity Federation]
    WIF --> TF[Terraform deployment]
    TF --> STATE[Terraform state in GCS]
    TF --> AR[Artifact Registry]
    TF --> SM[Secret Manager]
    TF --> CR[Cloud Run API]

    GH -->|build and publish| AR
    AR -->|immutable image| CR
    SM -->|API key| CR

    LOCAL[Training and model registry] --> EXPORT[Portable release exporter]
    EXPORT --> GCS[Serving releases in GCS]
    GCS -->|active release and artifacts| CR

    CLIENT[Authenticated client] --> CR
    CR --> RESULT[Forecast response]

    class DEV,GH,TF,EXPORT automation
    class WIF,STATE,AR,SM,GCS,LOCAL infrastructure
    class CR,RESULT success
    class CLIENT infrastructure

    classDef infrastructure fill:#E8F0ED,stroke:#8BA99E,color:#123B35
    classDef automation fill:#D8F3E8,stroke:#00866E,color:#123B35
    classDef success fill:#00866E,stroke:#006B58,color:#FFFFFF
    linkStyle default stroke:#8BA99E,stroke-width:1.5px
```

The deployment separates infrastructure provisioning, application-image
publication and model-release activation.

Cloud Run consumes a complete portable serving bundle from Cloud Storage.
The original training environment and its local MLflow server are not required
by the deployed API when a valid portable release is available.

## Cloud Components

| Component | Responsibility |
|---|---|
| Cloud Run | Containerized FastAPI forecasting service |
| Cloud Storage | Serving releases, application artifacts and Terraform state |
| Artifact Registry | Versioned and immutable application images |
| Secret Manager | Environment-specific API-key storage |
| Workload Identity Federation | Short-lived GitHub Actions authentication |
| IAM | Deployment and runtime permissions |
| Terraform | Reproducible infrastructure configuration |
| GitHub Actions | Deployment planning, application updates and rollback |

The infrastructure is divided into two Terraform layers:

| Layer | Repository path | Responsibility |
|---|---|---|
| Bootstrap | `infrastructure/terraform-bootstrap/` | Remote state and GitHub deployment identity |
| Application | `infrastructure/terraform/` | Environment-specific application infrastructure |

This separation allows application infrastructure to be managed independently
of its shared deployment foundation.

## Authentication and Trust Boundaries

The Google Cloud deployment uses separate identities for infrastructure
deployment and application execution.

GitHub Actions authenticates through OpenID Connect and Workload Identity
Federation. No long-lived Google service-account key is required in GitHub.

The Cloud Run service uses a dedicated runtime service account to access
its configured cloud resources.

The secure default is a private Cloud Run service:

- Cloud Run IAM authenticates access to the service;
- the application API key protects prediction and administrative operations;
- Secret Manager supplies the environment-specific API key;
- serving artifacts are accessed through the runtime identity;
- deployment credentials are separate from application credentials.

The infrastructure supports explicitly enabling unauthenticated Cloud Run
access for demonstration purposes. Application-level prediction
authentication remains enabled.

Public access is not the default and requires an appropriate security review
for customer workloads.

## Deployment Lifecycle

The deployment workflow is defined in
[`deploy.yml`](../.github/workflows/deploy.yml).

The workflow separates planning from application:

| Stage | Responsibility |
|---|---|
| Authentication | Obtain short-lived Google Cloud credentials |
| Validation | Initialize and validate Terraform configuration |
| Plan-only execution | Preview infrastructure changes without deployment |
| Apply execution | Provision or update the reviewed environment |
| Image publication | Build and publish an immutable application image |
| Deployment | Update Cloud Run using a fresh Terraform plan |
| Verification | Confirm successful application deployment |

The verified plan-only execution does not apply infrastructure changes,
publish secrets, build container images or update Cloud Run revisions.

The apply execution generates a fresh deployment plan and applies that
plan within the workflow.

Production deployment approval can be enforced through GitHub Environment
reviewers.

## Portable Forecasting Releases

A forecasting model requires more than trained model weights.

The deployed release contains:

- a materialized MLflow-format XGBoost model;
- the model signature and environment metadata;
- validated store metadata;
- the dated store-level forecasting state;
- the known forecasting calendar;
- the target transformation;
- a serving manifest with artifact checksums and model lineage.

The portable release exporter is implemented in
[`scripts/export_serving_release_to_cloud.py`](../scripts/export_serving_release_to_cloud.py).

The logical Cloud Storage structure is:

```text
gs://PROJECT_ID-ENVIRONMENT-artifacts/models/
├── active_serving_release.json
└── serving_releases/
    └── RELEASE_ID/
        ├── model/
        ├── serving_manifest.json
        └── task-specific serving artifacts
```

The exporter materializes the registered model, copies the required
forecasting artifacts and validates the portable manifest.

The active-release pointer is updated only after the complete bundle has
been published successfully.

Cloud Run therefore loads a complete release rather than resolving an
independent model and potentially incompatible forecasting artifacts.

## Application and Model Lifecycle Separation

Two independently managed deployment layers determine the running system:

| Layer | Versioning mechanism | Update mechanism |
|---|---|---|
| Application | Immutable container image and Cloud Run revision | Terraform deployment |
| Forecasting model | Immutable serving release and active pointer | Release publication and activation |

The application exposes an authenticated reload operation to activate an
updated serving bundle without requiring another container-image deployment.

Application rollback and model rollback address different failure modes.

```mermaid
flowchart TD
    A[Operational issue] --> B{Affected layer?}

    B -->|Application| C[Select previous healthy Cloud Run revision]
    C --> D[Restore application traffic]

    B -->|Model release| E[Select previous validated serving release]
    E --> F[Restore active release pointer]
    F --> G[Reload serving bundle]

    D --> H[Verify readiness and authenticated inference]
    G --> H

    class A infrastructure
    class B pending
    class C,D,E,F,G automation
    class H success

    classDef infrastructure fill:#E8F0ED,stroke:#8BA99E,color:#123B35
    classDef automation fill:#D8F3E8,stroke:#00866E,color:#123B35
    classDef success fill:#00866E,stroke:#006B58,color:#FFFFFF
    classDef pending fill:#FFF2D6,stroke:#C9A04A,color:#70591E
    linkStyle default stroke:#8BA99E,stroke-width:1.5px
```

Restoring a previous Cloud Run revision does not modify the active
forecasting release.

Restoring a previous serving release does not change the deployed
application image.

See [Serving releases](serving-releases.md) for the shared release
publication, activation and validation contracts.

## Verified Google Cloud Deployment

The forecasting API was deployed to a real private Cloud Run service
on October 2, 2026.

The verification covered the non-mutating plan-only workflow, an in-place
application deployment and authenticated forecasting inference.

### Deployment Verification

| Check | Verified result |
|---|---|
| Keyless GitHub authentication | Successful |
| Terraform initialization and validation | Successful |
| Plan-only workflow | No application deployment |
| Immutable image publication | Successful |
| Cloud Run deployment | Successful in-place update |
| Terraform application plan | 0 additions, 1 change, 0 deletions |
| Previous application revision | Preserved |

![Verified Google Cloud Run deployment](images/cloud-run-deployment.png)

The deployment created a new application revision without replacing the
existing Cloud Run service.

### Runtime Verification

The deployed API loaded its portable forecasting release from Cloud Storage
and successfully processed an authenticated prediction request.

| Check | Observed result |
|---|---|
| Unauthenticated Cloud Run request | HTTP `403` |
| Authenticated readiness request | HTTP `200` |
| Authenticated prediction with API key | HTTP `200` |
| Portable serving release | Successfully loaded |
| Returned forecast | `6148.34` |

This verified the runtime path from Cloud Run IAM and application
authentication through release loading, forecasting feature construction
and XGBoost inference.

The prediction value demonstrates successful inference. It is not a
measurement of forecasting accuracy.

## Verified Application Rollback

Application rollback is implemented in
[`rollback.yml`](../.github/workflows/rollback.yml).

The October 2, 2026 verification deployed a second application revision
using a different immutable container-image digest.

The rollback workflow:

1. resolved the previous application revision;
2. verified that the target revision was ready;
3. reassigned all Cloud Run traffic to the target;
4. verified the resulting traffic assignment;
5. authenticated to the private service;
6. required successful serving readiness.

![Verified Cloud Run revision rollback](images/cloud-run-rollback.png)

The resulting state was:

| Check | Observed result |
|---|---|
| Traffic assigned to previous revision | `100%` |
| Authenticated readiness | HTTP `200` |
| Authenticated prediction | HTTP `200` |
| Active forecasting release | Unchanged |
| Returned forecast | `6148.34` |
| Application revisions | Both retained |

The rollback changed the traffic target without rebuilding or deleting
either application revision.

After verification, traffic was restored to the latest healthy revision.

This test demonstrates application-revision recovery. It does not
constitute a separate live model-release rollback verification.

## Infrastructure Lifecycle

Application and bootstrap infrastructure have separate lifecycle boundaries.

The infrastructure supports a complete Terraform-managed teardown of both
the application and bootstrap layers.

The teardown procedure includes:

1. reviewing and backing up the application Terraform state;
2. preserving required model and monitoring artifacts;
3. destroying the application infrastructure;
4. reviewing and removing the bootstrap infrastructure;
5. verifying remaining resources and cleaning up deployment configuration.

The bootstrap layer can also be retained independently when the environment
is expected to be redeployed.

Application infrastructure can be removed independently while retaining
the shared deployment foundation.

A complete teardown must remove dependent application environments before
removing the bootstrap resources and remote state infrastructure.

Operational safeguards include:

- explicit project and environment selection;
- reviewed Terraform deployment and destruction plans;
- preservation of required artifacts and monitoring records;
- protected remote state infrastructure;
- verification of remaining cloud resources after teardown.

Terraform only manages resources recorded in its state. Manually created
or unrelated cloud resources require separate review.

## Operational Scope and Limitations

The Google Cloud reference deployment provisions the forecasting serving
layer. It does not provision every component of the local MLOps environment.

| Capability | Google Cloud reference scope |
|---|---|
| Authenticated cloud inference | Implemented and verified |
| Portable serving-release loading | Implemented and verified |
| Application deployment and rollback | Implemented and verified |
| Independent model-release management | Implemented |
| Managed MLflow server | External service required |
| Cloud-hosted training worker | Not provisioned |
| Managed Prefect orchestration | Not provisioned |
| Managed Prometheus and Grafana | Not provisioned |
| Organization-specific networking and IAM | Requires adaptation |
| Centralized billing integration | Not included |

The shared training and retraining services can be connected to externally
provided infrastructure.

The repository also includes an AWS implementation with dedicated
ECS/Fargate lifecycle execution and an optional managed MLflow service.

The screenshots and runtime results describe the verified development
environment. They do not imply continuous demo availability, production
traffic, a contractual service-level agreement or a measured customer
business outcome.

See [AWS architecture](aws-architecture.md) for the complementary
AWS implementation and its verification scope.

## Related Documentation

- [System architecture](architecture.md)
- [AWS architecture](aws-architecture.md)
- [Local development](local-development.md)
- [Serving releases](serving-releases.md)
- [Operational reliability](operational-reliability.md)
- [Monitoring and SLOs](monitoring-and-slos.md)
- [Testing and evaluation](evaluation.md)