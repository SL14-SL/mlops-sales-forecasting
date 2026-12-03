# Serving Releases

## Purpose

An MLflow model version alone is not sufficient to serve a stateful
sales forecast.

Inference also requires compatible store metadata, forecasting state,
known calendar information and target transformation.

A serving release groups these dependencies into one immutable,
validated unit.

This prevents combinations such as:

- a new model with outdated forecasting state;
- incompatible store metadata and model features;
- missing or incompatible calendar information;
- a mismatched target transformation;
- partially copied or modified artifacts.

The release lifecycle is independent of the application-image lifecycle.

## Release Contents

| Component | Release path or reference |
|---|---|
| Registered XGBoost model | Immutable MLflow model URI or materialized model |
| Store metadata | `store_metadata.parquet` |
| Forecasting state | `store_state.json` |
| Known calendar | `known_calendar.parquet` |
| Release metadata | Release manifest |

The forecasting artifacts originate from:

| Artifact | Configured source |
|---|---|
| Store metadata | `paths.validated_data/store.parquet` |
| Forecasting state | `paths.models/latest_state.json` |
| Known calendar | `paths.features/known_calendar.parquet` |

The release manifest records:

- schema version and release ID;
- timezone-aware creation timestamp;
- task type;
- model name, version and implementation type;
- MLflow run ID and immutable model URI;
- relative artifact paths and SHA-256 checksums;
- dataset version, configuration hash and Git commit when available;
- target transformation;
- evaluation metrics.

These references connect the deployed forecasting model to its
training and evaluation lineage.

## Release Types and Storage

The system supports registered-model releases and portable releases.

| Property | Registered-model release | Portable release |
|---|---|---|
| Model | Immutable MLflow model reference | Materialized model artifact |
| Manifest | `manifest.json` | `serving_manifest.json` |
| Forecasting artifacts | Included | Included |
| MLflow access | Required for referenced model loading | Not required for portable model loading |
| Reference usage | Local development | GCP and AWS serving |

### Local Storage

```text
artifacts/models/
├── active_serving_release.json
├── latest_state.json
└── serving_releases/
    └── release-<uuid>/
        ├── manifest.json
        ├── store_metadata.parquet
        ├── store_state.json
        └── known_calendar.parquet
```

### Portable Cloud Storage

```text
models/
├── active_serving_release.json
└── serving_releases/
    └── release-<uuid>/
        ├── model/
        ├── serving_manifest.json
        └── task-specific serving artifacts
```

The shared storage abstractions support:

- local filesystem paths;
- Google Cloud Storage paths using `gs://`;
- Amazon S3 paths using `s3://`.

Release identifiers are validated and generated as unique values
beginning with `release-`.

## Manifest Validation

All registered-model manifests must satisfy the shared release contract:

- supported schema version and task type;
- valid release identifier;
- timezone-aware creation timestamp;
- complete registered-model reference;
- non-empty artifact references;
- valid relative artifact paths;
- valid 64-character SHA-256 checksums;
- mapping-shaped optional metadata.

Artifact paths must not be absolute, reference independent object-storage
locations or contain parent-directory traversal.

The forecasting release policy additionally requires:

- task type `forecasting`;
- artifact `store_metadata`;
- artifact `store_state`;
- artifact `known_calendar`;
- a non-empty `target_transformation`.

Portable releases additionally include the materialized model and its
artifact integrity information.

Release validation protects artifact consistency. It does not replace
model-quality evaluation or establish the authenticity of artifacts
from an untrusted source.

## Publication Preconditions

Normal registry-backed release publication requires:

1. successful candidate registration;
2. a concrete model version and immutable model URI;
3. approval by the configured promotion policy;
4. an assigned `champion` alias;
5. alignment between the champion alias and registered candidate;
6. availability of all required forecasting artifacts.

A candidate that does not satisfy the promotion policy remains recorded
in MLflow without replacing the active serving release.

## Publication Flow

```mermaid
flowchart TD
    A[Approved registered candidate] --> B[Resolve artifact sources]
    B --> C[Calculate source checksums]
    C --> D[Build release manifest]
    D --> E[Publish release artifacts]
    E --> F[Verify published artifacts]
    F --> G[Persist and reload manifest]
    G --> H{Release valid?}
    H -->|yes| I[Activate release pointer]
    H -->|no| J[Retain previous pointer]
    J --> K[Attempt incomplete-release cleanup]

    class A infrastructure
    class B,C,D,E,F,G,K automation
    class H pending
    class I success
    class J terracotta

    classDef infrastructure fill:#E8F0ED,stroke:#8BA99E,color:#123B35
    classDef automation fill:#D8F3E8,stroke:#00866E,color:#123B35
    classDef success fill:#00866E,stroke:#006B58,color:#FFFFFF
    classDef terracotta fill:#F3E2DC,stroke:#BF735F,color:#633C32
    classDef pending fill:#FFF2D6,stroke:#C9A04A,color:#70591E
    linkStyle default stroke:#8BA99E,stroke-width:1.5px
```

Source checksums are calculated before artifact publication.

Published artifacts are checked against their expected references.
The persisted manifest is reloaded and validated before activation.

Failures during artifact copying or manifest validation do not
activate the incomplete release.

The publisher attempts to clean up incomplete release artifacts.

Published releases must remain immutable. Corrections require a new
release rather than modifying an existing release in place.

## Portable Release Publication

Cloud serving uses portable releases to avoid a runtime dependency
on the original training environment.

The portable release contains the materialized registered model and
all required forecasting artifacts.

The Google Cloud reference implementation provides the exporter:

[`scripts/export_serving_release_to_cloud.py`](../scripts/export_serving_release_to_cloud.py)

The AWS registry-backed lifecycle integrates portable release
publication into the normal training and promotion process.

Both implementations publish the complete release before activating
its pointer.

See [Google Cloud architecture](gcp-architecture.md) and
[AWS architecture](aws-architecture.md) for provider-specific
publication and deployment behavior.

## Active Release Pointer

The active serving release is selected through:

```text
active_serving_release.json
```

The pointer records:

- schema version;
- active release ID;
- previous release ID when available;
- operation type;
- timezone-aware update timestamp.

| Operation | Meaning |
|---|---|
| `bootstrap` | Activate the first release |
| `activation` | Activate a newer approved release |
| `rollback` | Restore a previous release |

The target manifest is validated before pointer activation.

The stored pointer is read back and checked against the intended
value before activation is considered successful.

The S3 implementation additionally supports conditional pointer
updates to detect conflicting modifications.

Pointer activation and in-process model loading are separate
operations. Updating the stored pointer does not by itself establish
that every running serving instance has loaded the new release.

## Bundle Loading

The bundle loader resolves the active release and assembles:

- the XGBoost model;
- store metadata;
- forecasting state;
- known calendar;
- target transformation;
- release manifest and model lineage.

The assembled `ServingBundle` is accepted only when:

- release and manifest identifiers match;
- the task type is forecasting;
- the model is available;
- the serving alias is non-empty;
- target transformation matches the manifest;
- store metadata and known calendar are non-empty DataFrames;
- forecasting state is a non-empty mapping.

Artifact integrity checks and task-specific validation are performed
before the replacement bundle becomes active.

## Serving Activation and Reload

`ModelManager` owns the active in-process serving bundle.

The model manager loads and validates the replacement before
atomically updating the active bundle reference.

A failed reload preserves an existing valid bundle and records
the latest reload error.

If no valid bundle is available, serving readiness fails.

| Environment | Serving update mechanism |
|---|---|
| Local API | Authenticated administrative reload |
| Google Cloud Run | Authenticated reload or application deployment |
| AWS ECS/Fargate | ECS service refresh and expected-release readiness verification |
| Lifecycle simulation | In-process bundle replacement |

The active release identifier is exposed through `/readyz` and
successful prediction responses.

See [Forecasting API](api.md) for endpoint contracts and
[Operational reliability](operational-reliability.md) for
failure isolation.

## Model Rollback

Model rollback restores an existing validated serving release
without rebuilding the application image.

The rollback operation resolves the previous release from the
active pointer and validates its manifest before activation.

The replaced release becomes the new previous release, preserving
a traceable transition between existing releases.

Rollback cannot proceed when:

- no previous release is recorded;
- the referenced release is unavailable;
- the release task type is incompatible;
- required release validation fails.

The AWS registry-backed rollback additionally aligns the MLflow
champion alias with the restored release and refreshes the API
service.

Registry updates, object-storage pointer updates and serving
refresh are separate operations.

The AWS lifecycle uses compensating recovery behavior rather
than a distributed transaction.

Application rollback and model rollback remain independent.
Restoring an application image does not automatically restore
a previous model release.

## Implementation Boundaries

| Component | Responsibility |
|---|---|
| `inference/releases/contracts.py` | Shared release contracts |
| `inference/releases/manifest.py` | Manifest construction and validation |
| `inference/releases/policy.py` | Task-specific release requirements |
| `inference/releases/builder.py` | Release construction |
| `inference/releases/artifact_publisher.py` | Artifact publication |
| `inference/releases/publisher.py` | Registry-backed release publication |
| `inference/releases/portable_publisher.py` | Portable release publication |
| `inference/releases/cloud_exporter.py` | Cloud release export |
| `inference/releases/repository.py` | Release persistence and retrieval |
| `inference/releases/storage.py` | Storage abstraction |
| `inference/releases/pointer.py` | Active release management |
| `inference/bundle_loader.py` | Serving-bundle loading |
| `inference/model_manager.py` | In-process bundle management |

The release infrastructure is separated from forecasting-specific
artifact generation and feature construction.

This allows the same release-management patterns to be adapted
to other model types while retaining task-specific validation.

## Operational Boundaries

Reliable serving requires preserving complete releases rather
than only registered model versions.

The reference implementation does not guarantee uninterrupted
availability during application replacement or cloud service
recovery.

Registry and storage consistency must be verified after failed
cross-system operations.

After activation or rollback, verify the expected active release,
serving readiness and representative authenticated inference.

Published release artifacts required for rollback must be retained.

## Related Documentation

- [System architecture](architecture.md)
- [Forecasting API](api.md)
- [Retraining policy](retraining-policy.md)
- [Monitoring and SLOs](monitoring-and-slos.md)
- [Operational reliability](operational-reliability.md)
- [Google Cloud architecture](gcp-architecture.md)
- [AWS architecture](aws-architecture.md)