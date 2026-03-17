# Retail Data & ML Architecture

## Overview

A layered, medallion-based architecture for a hybrid online/offline retail firm that unifies
SCM, transactional, and behavioral data into a governed platform supporting ETL, feature
engineering, and multiple ML use cases.

---

## Architecture Layers

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                            DATA SOURCES                                         │
│  ┌──────────┐ ┌──────────┐ ┌───────────┐ ┌──────────┐ ┌────────────────────┐  │
│  │ Product  │ │  Site    │ │ Customer  │ │ Address  │ │ Transaction /      │  │
│  │ Master   │ │ Master   │ │ Master    │ │ Master   │ │ Order Cycle Data   │  │
│  └──────────┘ └──────────┘ └───────────┘ └──────────┘ └────────────────────┘  │
│  ┌──────────┐ ┌──────────┐ ┌───────────┐ ┌──────────┐ ┌────────────────────┐  │
│  │   App    │ │  Store   │ │ Inventory │ │ External │ │ Supplier / Vendor  │  │
│  │Clickstream│ │ POS Data │ │   Data   │ │(Weather, │ │      Feeds         │  │
│  │& Events  │ │          │ │           │ │Trends)   │ │                    │  │
│  └──────────┘ └──────────┘ └───────────┘ └──────────┘ └────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────────┘
                                    │
                    ┌───────────────┴───────────────┐
                    │        INGESTION LAYER         │
                    │  ┌──────────┐  ┌────────────┐ │
                    │  │  Batch   │  │  Streaming │ │
                    │  │(Airflow/ │  │ (Kafka /   │ │
                    │  │ Spark)   │  │  Kinesis)  │ │
                    │  └──────────┘  └────────────┘ │
                    │  CDC for Master Data Changes   │
                    └───────────────────────────────┘
                                    │
┌─────────────────────────────────────────────────────────────────────────────────┐
│               DATA LAKE — MEDALLION ARCHITECTURE (S3 / ADLS / GCS)             │
│                                                                                 │
│  ┌─────────────────┐   ┌──────────────────┐   ┌──────────────────────────────┐│
│  │  BRONZE (Raw)   │   │  SILVER (Curated)│   │  GOLD (Serving-Ready)        ││
│  │                 │   │                  │   │                              ││
│  │ • Raw as-is     │──▶│ • Cleansed       │──▶│ • Domain Aggregates          ││
│  │   ingestion     │   │ • Deduplicated   │   │ • Conformed Dimensions       ││
│  │ • Append-only   │   │ • Validated      │   │ • Business Metrics           ││
│  │ • Partitioned   │   │ • Schema-enforced│   │ • Analytics-ready            ││
│  │   by date+src   │   │ • Joined masters │   │ • Optimized for reads        ││
│  └─────────────────┘   └──────────────────┘   └──────────────────────────────┘│
│                         Delta Lake / Apache Iceberg for ACID + Time Travel      │
└─────────────────────────────────────────────────────────────────────────────────┘
                                    │
                    ┌───────────────┴───────────────────────┐
                    │   DATA WAREHOUSE (Snowflake / BigQuery │
                    │         / Redshift / Databricks SQL)   │
                    │                                        │
                    │  • ODS (Operational Data Store)        │
                    │  • Fact & Dimension Tables             │
                    │  • Data Marts (per domain/use-case)    │
                    │  • dbt for transformation + lineage    │
                    └────────────────────────────────────────┘
                                    │
┌─────────────────────────────────────────────────────────────────────────────────┐
│                     FEATURE ENGINEERING & FEATURE STORE                         │
│                                                                                 │
│  ┌────────────────────────────────────────────────────────────────────────────┐│
│  │                    Feature Computation (Spark / dbt / Flink)               ││
│  │  Batch Features                      Streaming/Real-time Features          ││
│  │  • Customer RFM scores               • Live cart value                     ││
│  │  • Product velocity (7/30/90d)       • Session-level behavior              ││
│  │  • Price elasticity estimates        • Real-time inventory delta            ││
│  │  • Seasonal demand indices           • Click recency & frequency           ││
│  │  • Churn risk signals                • Live pricing signals                ││
│  └─────────────────────────────────────┬──────────────────────────────────────┘│
│                                         │                                       │
│  ┌──────────────────────────────────────▼──────────────────────────────────────┐│
│  │                         FEATURE STORE                                       ││
│  │            (Feast / Tecton / Hopsworks / SageMaker Feature Store)           ││
│  │                                                                              ││
│  │  ┌─────────────────────────┐   ┌────────────────────────────────────────┐  ││
│  │  │  Offline Store          │   │  Online Store                          │  ││
│  │  │  (S3 + Parquet)         │   │  (Redis / DynamoDB / Cassandra)        │  ││
│  │  │  • Training datasets    │   │  • Low-latency serving (<10ms)         │  ││
│  │  │  • Historical features  │   │  • Real-time inference features        │  ││
│  │  └─────────────────────────┘   └────────────────────────────────────────┘  ││
│  │                                                                              ││
│  │  Feature Registry: Versioning • Lineage • Discovery • Reuse across use-cases││
│  └─────────────────────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────────────────────┘
                                    │
┌─────────────────────────────────────────────────────────────────────────────────┐
│                            ML PLATFORM                                          │
│                                                                                 │
│  ┌─────────────────┐  ┌──────────────────┐  ┌────────────────────────────────┐│
│  │  Experiment     │  │  Model Training  │  │  Model Registry                ││
│  │  Tracking       │  │  (SageMaker /    │  │  (MLflow / SageMaker /         ││
│  │  (MLflow /      │  │  Vertex AI /     │  │  Vertex Model Registry)        ││
│  │  W&B)           │  │  Databricks ML)  │  │  • Versioning                  ││
│  │  • Params       │  │  • Distributed   │  │  • Staging → Prod gates        ││
│  │  • Metrics      │  │    training      │  │  • Rollback capability         ││
│  │  • Artifacts    │  │  • AutoML option │  │  • A/B model tags              ││
│  └─────────────────┘  └──────────────────┘  └────────────────────────────────┘│
│                                                                                 │
│  ┌─────────────────────────────────────────────────────────────────────────────┐│
│  │                    MODEL SERVING                                            ││
│  │  ┌─────────────────────┐          ┌──────────────────────────────────────┐ ││
│  │  │  Batch Inference     │          │  Real-time / Online Inference        │ ││
│  │  │  (Spark / Ray)      │          │  (SageMaker Endpoint / Seldon /      │ ││
│  │  │  • Overnight scoring │          │   TorchServe / BentoML)              │ ││
│  │  │  • Campaign lists    │          │  • REST/gRPC APIs (<100ms SLA)       │ ││
│  │  └─────────────────────┘          └──────────────────────────────────────┘ ││
│  └─────────────────────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────────────────────┘
                                    │
┌─────────────────────────────────────────────────────────────────────────────────┐
│                          USE CASE APPLICATIONS                                  │
│                                                                                 │
│  ┌──────────────────┐  ┌─────────────────┐  ┌────────────────┐  ┌───────────┐ │
│  │  DEMAND          │  │  PERSONALIZED   │  │  CUSTOMER      │  │  PRICING  │ │
│  │  FORECASTING     │  │  NUDGE &        │  │  CHURN         │  │  OPTIMI-  │ │
│  │                  │  │  RECO           │  │  PREDICTION    │  │  ZATION   │ │
│  │  • SKU-level     │  │  • Next best    │  │  • Churn risk  │  │  • Dynamic│ │
│  │  • Store-level   │  │    offer        │  │    scoring     │  │    pricing│ │
│  │  • Category-lvl  │  │  • Push notif   │  │  • Retention   │  │  • Elast- │ │
│  │  • Short/long    │  │  • Email/in-app │  │    campaigns   │  │    icity  │ │
│  │    horizon       │  │  • Ranking      │  │  • CLV buckets │  │  • Margin │ │
│  └──────────────────┘  └─────────────────┘  └────────────────┘  └───────────┘ │
│                                                                                 │
│  ┌──────────────────┐  ┌─────────────────┐  ┌────────────────┐  ┌───────────┐ │
│  │  INVENTORY       │  │  ASSORTMENT     │  │  CUSTOMER      │  │  FRAUD /  │ │
│  │  OPTIMIZATION    │  │  PLANNING       │  │  SEGMENTATION  │  │  ANOMALY  │ │
│  │                  │  │                 │  │                │  │  DETECTION│ │
│  │  • Reorder pts   │  │  • Store-local  │  │  • RFM clusters│  │           │ │
│  │  • Safety stock  │  │    assortments  │  │  • Behavioral  │  │           │ │
│  │  • Stockout pred │  │  • New product  │  │    segments    │  │           │ │
│  └──────────────────┘  └─────────────────┘  └────────────────┘  └───────────┘ │
└─────────────────────────────────────────────────────────────────────────────────┘
                                    │
┌─────────────────────────────────────────────────────────────────────────────────┐
│                         SERVING & INTEGRATION LAYER                             │
│                                                                                 │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────────┐  ┌───────────────────┐ │
│  │   API        │  │  Event Bus   │  │  BI / Dashbd  │  │  CDP / CRM        │ │
│  │  Gateway     │  │  (Kafka /    │  │  (Tableau /   │  │  Integration      │ │
│  │  (REST/gRPC) │  │  EventBridge)│  │  Looker / PBI)│  │  (Salesforce/     │ │
│  │              │  │              │  │               │  │  Segment)         │ │
│  └──────────────┘  └──────────────┘  └───────────────┘  └───────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────────┘
                                    │
┌─────────────────────────────────────────────────────────────────────────────────┐
│              CROSS-CUTTING CONCERNS (Platform-wide)                             │
│                                                                                 │
│  ┌─────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐│
│  │   Data      │  │  Data        │  │  Observab-   │  │  Security & Access   ││
│  │  Catalog    │  │  Quality     │  │  ility       │  │  Control             ││
│  │ (Datahub /  │  │  (Great      │  │  (OpenTel /  │  │  (IAM / Column-level ││
│  │  Amundsen)  │  │  Expectations│  │  Grafana /   │  │  security / PII      ││
│  │             │  │  / Monte     │  │  Datadog)    │  │  masking)            ││
│  │  Lineage    │  │  Carlo)      │  │  Model drift │  │                      ││
│  │  Discovery  │  │  SLAs        │  │  monitoring  │  │                      ││
│  └─────────────┘  └──────────────┘  └──────────────┘  └──────────────────────┘│
└─────────────────────────────────────────────────────────────────────────────────┘
```

---

## Layer-by-Layer Breakdown

### 1. Data Sources

| Domain | Datasets | Update Frequency |
|--------|----------|-----------------|
| SCM Masters | Product, Site, Customer, Address | Daily CDC / near-real-time |
| Transactions | Orders, returns, payments, line items | Near-real-time / streaming |
| Store Ops | POS events, inventory snapshots, replenishment | Hourly / streaming |
| Digital | App clickstream, web sessions, search queries | Streaming (sub-second) |
| External | Weather, holidays, competitor prices | Daily / hourly |
| Supplier | Lead times, fill rates, purchase orders | Daily batch |

---

### 2. Ingestion Layer

**Batch Ingestion (for masters & heavy SCM data)**
- Apache Airflow / Prefect for orchestration
- JDBC / API connectors to source systems
- Incremental loads via watermark columns or CDC (Debezium for DB sources)

**Streaming Ingestion (for events & behavioral data)**
- Apache Kafka / AWS Kinesis as the event backbone
- Kafka Connect for source connectors
- Schema Registry (Confluent / Glue) for schema governance

---

### 3. Data Lake — Medallion Architecture

```
Bronze → Silver → Gold
(Raw)    (Clean)   (Domain-ready)
```

| Layer | Purpose | Storage Format | Tools |
|-------|---------|---------------|-------|
| Bronze | Exact copy of source, immutable | JSON, CSV, Avro (raw) | Spark, Glue |
| Silver | Cleansed, typed, deduped, joined masters | Delta / Iceberg Parquet | Spark, dbt |
| Gold | Business aggregates, fact/dim, KPI-ready | Delta / Iceberg Parquet | dbt, Spark |

**Key decision:** Use **Delta Lake** or **Apache Iceberg** for ACID transactions,
schema evolution, and time-travel (critical for point-in-time correct training data).

---

### 4. Feature Engineering & Feature Store

This is the most critical reuse layer. Features computed once are reused across
all downstream use cases.

**Feature Categories for Retail:**

| Feature Group | Examples | Serving |
|---------------|----------|---------|
| Customer Behavioral | RFM scores, session frequency, category affinity | Offline + Online |
| Product Performance | Velocity (7/30/90d), return rate, review score | Offline |
| Demand Signals | Seasonal index, trend, promo lift factor | Offline |
| Pricing | Price elasticity, competitive index, margin band | Offline + Online |
| Inventory | Stock coverage days, stockout risk score | Offline + Online |
| Real-time Behavioral | Live cart value, session depth, click recency | Online only |

**Feature Store Architecture:**

```
Feature Pipeline (Spark / Flink / dbt)
         │
         ├──▶ Offline Store (S3 + Parquet)
         │       └── Training dataset generation via point-in-time joins
         │
         └──▶ Online Store (Redis / DynamoDB)
                 └── Low-latency feature retrieval for real-time inference
```

**Feature Registry** (Feast / Hopsworks):
- Feature definitions as code
- Lineage: which pipeline computes which feature
- Discoverability: data scientists browse and reuse existing features
- Versioning: safe feature schema evolution

---

### 5. ML Platform

**Training Flow:**
```
Feature Store (Offline) → Training Dataset → Model Training → Experiment Tracking
                                                                      │
                                                              Model Registry
                                                                      │
                                                         Staging → Evaluation → Production
```

**Serving Flow:**
```
┌─────────────────────────────────────────┐
│         Batch Inference                 │
│  Scheduled Airflow DAG                  │
│  → Pull features from offline store     │
│  → Score all customers/SKUs             │
│  → Write results to Gold layer / DWH    │
│  → Campaign systems pick up outputs     │
└─────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│         Real-time Inference             │
│  App/Web request → API Gateway          │
│  → Feature Store (Online) lookup        │
│  → Model endpoint (SageMaker / Seldon)  │
│  → Return prediction (<100ms)           │
└─────────────────────────────────────────┘
```

---

### 6. Use Case Blueprints

#### 6.1 Demand Forecasting
- **Granularity:** SKU × Site × Day
- **Models:** LightGBM / Prophet / DeepAR / TFT
- **Key Features:** Historical sales, seasonality, promotions, price, weather, holidays
- **Output:** Forecast tables in Gold layer → replenishment system
- **Horizon:** Short (7d), Mid (30d), Long (90d)

#### 6.2 Personalized Nudge / Recommendations
- **Online flow:** Session events → Kafka → Feature enrichment → Scoring endpoint → Push/In-app
- **Offline flow:** Weekly collaborative filtering / embedding model → batch scores → Campaign tool
- **Models:** Two-tower retrieval + ranking layer (LightFM / TensorFlow Recommenders)

#### 6.3 Customer Churn Prediction
- **Features:** RFM, channel engagement, complaint history, last purchase recency, CLV
- **Models:** XGBoost / LightGBM + calibrated probabilities
- **Output:** Churn risk score in Feature Store → CRM → Retention campaigns

#### 6.4 Pricing Optimization
- **Inputs:** Price elasticity features, competitor prices, inventory levels, margin rules
- **Models:** Elasticity regression + constrained optimization (PuLP / CVXPY)
- **Guardrails:** Margin floor, brand guidelines, regulatory constraints
- **Output:** Recommended price per SKU × site → pricing engine API

---

### 7. Data Contracts & Governance

```
Source System Owners → Data Contracts (schema, SLA, quality rules)
          │
          ▼
Data Catalog (DataHub / Amundsen)
  • Business glossary
  • Column-level lineage
  • PII tagging for GDPR compliance

Data Quality (Great Expectations / Monte Carlo)
  • Automated checks at Bronze → Silver → Gold transitions
  • Alerting on anomalies, nulls, schema drift

Security
  • Column-level encryption for PII (name, email, address, phone)
  • Role-based access control per layer
  • Audit logs for all data access
```

---

### 8. Orchestration & CI/CD

| Concern | Tool |
|---------|------|
| Pipeline orchestration | Apache Airflow / Prefect / Dagster |
| Infra as Code | Terraform / Pulumi |
| ML pipeline CI/CD | GitHub Actions + MLflow / SageMaker Pipelines |
| Container registry | ECR / GCR / ACR |
| Feature pipeline deployment | Feature Store SDK + CI/CD |

---

## Technology Stack Options

### Cloud-Native AWS Stack
```
Ingestion:      Kinesis + Glue + DMS
Storage:        S3 + Delta Lake
Processing:     EMR / Glue Spark + dbt
DWH:            Redshift
Feature Store:  SageMaker Feature Store
ML Training:    SageMaker Training Jobs
Serving:        SageMaker Endpoints + Lambda
Orchestration:  MWAA (Managed Airflow)
Catalog:        AWS Glue Catalog + DataHub
```

### Databricks-Centric Stack
```
Ingestion:      Kafka + Delta Live Tables (DLT)
Storage:        S3/ADLS + Delta Lake
Processing:     Databricks Spark + dbt
DWH:            Databricks SQL / Snowflake
Feature Store:  Databricks Feature Store / Feast
ML Training:    Databricks ML + MLflow
Serving:        Databricks Model Serving + Seldon
Orchestration:  Databricks Workflows + Airflow
```

### GCP Stack
```
Ingestion:      Pub/Sub + Dataflow + Datastream
Storage:        GCS + BigLake
Processing:     Dataproc / Dataflow + dbt
DWH:            BigQuery
Feature Store:  Vertex AI Feature Store
ML Training:    Vertex AI Training
Serving:        Vertex AI Endpoints
Orchestration:  Cloud Composer (Airflow)
```

---

## Key Architectural Principles

1. **Feature Reuse First** — every feature must be registered in the Feature Store before a use case can use it. No ad-hoc feature silos.
2. **Point-in-Time Correctness** — all training datasets are generated with temporal joins to prevent data leakage.
3. **Separation of Compute and Storage** — lake + warehouse pattern for cost-efficient scaling.
4. **One Source of Truth per Entity** — product, customer, site masters are single-sourced and versioned.
5. **Data Contracts at Ingestion** — schema and SLA agreements enforced before data enters Bronze.
6. **Observability by Default** — every pipeline emits metrics; models are monitored for drift.
7. **Least-Privilege Access** — PII is masked/encrypted; role-based access to each lake layer.
