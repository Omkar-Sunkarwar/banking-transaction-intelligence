# Banking Transaction Intelligence Platform
## Architecture and Technical Design

**Project:** Banking Transaction Intelligence Platform – End-to-End Lakehouse and ML Platform  
**Platform:** Databricks  
**Core Technologies:** Python, PySpark, Apache Spark, Delta Lake, Spark ML, MLflow, Databricks SQL  
**Architecture Pattern:** Medallion Architecture (Bronze → Silver → Gold)  
**Workload:** Batch Data Engineering and Machine Learning

---

## 1. Overview

The Banking Transaction Intelligence Platform is an end-to-end data engineering and machine learning project built on Databricks.

The platform demonstrates how raw banking transaction data can be ingested, quality-checked, transformed into analytical features, used to train a machine learning model, and subsequently scored in independent batches.

The implementation follows a layered Lakehouse architecture using Delta tables, with separate workflows for:

- Synthetic transaction data generation and ingestion.
- Data cleansing, validation and deduplication.
- Historical and behavioural feature engineering.
- Machine learning dataset preparation.
- Model training, evaluation and experiment tracking.
- Model recovery and batch inference.
- Risk classification and analytical reporting.

The project uses synthetic data to demonstrate the engineering workflow. It is not connected to a real banking system or intended to make operational financial decisions.

## 2. Architecture at a Glance

The platform follows a Medallion architecture for data processing, followed by a machine learning lifecycle and batch inference workflow.

```text
                 SYNTHETIC TRANSACTION SOURCE
                            |
                            v
                 01. DATA GENERATION
                            |
                            v
                  RAW SOURCE DELTA TABLE
                            |
                            v
                 02. BRONZE INGESTION
                            |
                            v
                  BRONZE DELTA TABLE
                 (60,000 records)
                            |
                            v
               03. SILVER TRANSFORMATION
             - Data quality validation
             - Invalid record quarantine
             - Duplicate identification
             - Transaction deduplication
                            |
                            v
                   SILVER DELTA TABLE
                 (50,000 records)
                            |
                            v
              04. GOLD FEATURE ENGINEERING
             - Customer transaction history
             - Historical behavioural features
             - Temporal features
             - Transaction amount features
                            |
                            v
                    GOLD DELTA TABLE
                 (50,000 records)
                            |
                            v
              05. ML DATASET PREPARATION
             - Chronological data splitting
             - Train-only preprocessing fit
             - Feature encoding and imputation
             - Persist transformed datasets
                            |
                            v
               06. MODEL TRAINING & EVALUATION
             - Logistic Regression baseline
             - Random Forest model
             - Validation threshold selection
             - Held-out test evaluation
             - MLflow experiment tracking
                            |
                            v
                  REGISTERED RUN ARTIFACTS
                 (MLflow-tracked model artifacts)
                            |
                            v
                 07. BATCH INFERENCE
                            |
             +--------------+--------------+
             |                             |
             v                             v
          BATCH 1                       BATCH 2
       5,000 records                 3,000 records
             |                             |
             v                             v
      Historical features          Historical features
      Preprocessing                 Preprocessing
      Model inference               Model inference
             |                             |
             +--------------+--------------+
                            |
                            v
                  RISK SCORING OUTPUT
                            |
                            v
                 DELTA MERGE / UPSERT
                            |
                            v
                 CURATED ANALYTICS TABLE
                     (8,000 records)
                            |
                            v
                 DATABRICKS SQL ANALYTICS
```

## 3. Technology Stack

| Component | Technology | Purpose |
|---|---|---|
| Development platform | Databricks | Notebook-based development and execution |
| Programming language | Python | Data generation, orchestration logic and ML workflow |
| Distributed processing | Apache Spark / PySpark | Large-scale data transformations |
| Storage format | Delta Lake | Persistent transactional data storage |
| Data architecture | Medallion Architecture | Separation of raw, cleaned and enriched data |
| Feature engineering | PySpark | Historical and behavioural feature construction |
| Machine learning | Spark ML | Model training and prediction |
| Experiment tracking | MLflow | Model parameters, metrics and artifacts |
| Analytical querying | Databricks SQL / Spark SQL | Business-oriented analytical queries |
| Version control | Git and GitHub | Source code management and project versioning |

## 4. Data Architecture: Medallion Layers

### 4.1 Raw Source Layer

The source dataset is generated using deterministic synthetic data generation logic.

The initial dataset contains 50,000 unique banking transactions. An additional 10,000 duplicate records are introduced to demonstrate duplicate identification and data cleansing.

The generated dataset includes:

- Transaction ID
- Customer ID
- Transaction timestamp
- Transaction amount
- Merchant category
- Transaction type
- Location
- Device type
- Synthetic fraud label

The raw source is persisted as a Delta table:

`workspace.default.raw_transactions_source`

**Purpose:** Preserve the generated source dataset as a persistent input for downstream ingestion.

### 4.2 Bronze Layer — Raw Ingestion

The Bronze layer ingests the persisted source dataset and adds ingestion metadata.

**Table:**

`workspace.default.bronze_transactions`

Key operations:

- Read the persisted raw source.
- Add ingestion timestamp.
- Add ingestion date.
- Persist the ingested records in Delta format.
- Validate total records, unique transaction IDs and duplicate records.

**Validated baseline:**

| Metric | Result |
|---|---:|
| Total records | 60,000 |
| Unique transactions | 50,000 |
| Duplicate records | 10,000 |

The Bronze layer retains duplicate records rather than prematurely removing them. Deduplication is performed in the Silver layer.

### 4.3 Silver Layer — Cleansing and Data Quality

The Silver layer converts ingested records into a cleaned and standardized transaction dataset.

**Tables:**

- `workspace.default.silver_transactions`
- `workspace.default.silver_quarantine`

Key operations:

1. Validate mandatory transaction fields.
2. Check transaction identifiers and customer identifiers.
3. Validate transaction timestamps and transaction amounts.
4. Validate permitted transaction types and fraud-label values.
5. Identify records that violate data quality rules.
6. Separate invalid records into a quarantine dataset.
7. Deduplicate transactions using transaction ID.
8. Standardize optional categorical null values using `UNKNOWN`.
9. Add processing metadata.

Duplicate analysis is performed before deduplication to distinguish exact duplicate groups from conflicting records.

The observed duplicate records have identical business fields, supporting the use of transaction ID for deduplication in this synthetic dataset.

**Validated baseline:**

| Metric | Result |
|---|---:|
| Bronze records | 60,000 |
| Valid candidate records | 60,000 |
| Quarantined records | 0 |
| Silver records | 50,000 |
| Unique transaction IDs | 50,000 |
| Remaining duplicate records | 0 |

The quarantine count is zero because the generated dataset contains no violations of the mandatory data quality rules. Optional categorical nulls are standardized rather than quarantined.

### 4.4 Gold Layer — Feature Engineering

The Gold layer enriches cleaned transactions with customer-history and transaction-level features.

**Table:**

`workspace.default.gold_transaction_features`

The feature engineering process uses PySpark window functions partitioned by customer and ordered by transaction timestamp and transaction ID.

Historical calculations use only preceding transactions. The current transaction is excluded from its own historical aggregates.

Key engineered features include:

| Feature | Description |
|---|---|
| `prior_transaction_count` | Number of previous transactions for the customer |
| `prior_avg_amount` | Average amount of previous customer transactions |
| `has_customer_history` | Indicates whether historical transactions exist |
| `transaction_hour` | Hour extracted from transaction timestamp |
| `transaction_day_of_week` | Day of the week |
| `is_weekend` | Indicates weekend transactions |
| `amount_log` | Log-transformed transaction amount |
| `amount_vs_prior_avg` | Current amount relative to historical average |

The first transaction for each customer has no prior transaction history. Consequently, historical average and amount-relative-to-average features are null for those records.

These nulls are expected and are handled later during ML preprocessing.

**Validated baseline:**

- 50,000 Gold records.
- 50,000 unique transaction IDs.
- 5,000 customers without prior transaction history.
- 45,000 records with customer history.
- Exactly 10 transactions per customer in the generated base dataset.
- Chronological validation and independently reconstructed historical averages passed.

## 5. Machine Learning Architecture

### 5.1 Dataset Preparation

The ML dataset is prepared from the Gold Delta table.

A chronological split is used to preserve temporal ordering and reduce the risk of training on future observations.

| Dataset | Time period |
|---|---|
| Training | Through 4 March 2025 |
| Validation | 5–17 March 2025 |
| Testing | After 17 March 2025 |

The target variable is `is_fraud`.

The target is excluded from the feature vector to prevent direct target leakage.

The feature set contains:

- 9 numerical features.
- 4 categorical features.

### 5.2 Preprocessing Pipeline

A Spark ML preprocessing pipeline is fitted exclusively on the training dataset.

The pipeline includes:

1. Numerical type conversion.
2. Median imputation using a fitted `Imputer`.
3. Categorical encoding using `StringIndexer`.
4. One-hot encoding using `OneHotEncoder`.
5. Feature assembly using `VectorAssembler`.

The same fitted preprocessing model is applied to training, validation and test datasets.

The resulting feature vector has 38 dimensions.

The transformed datasets are persisted as Delta tables:

- `workspace.default.ml_train_transformed`
- `workspace.default.ml_validation_transformed`
- `workspace.default.ml_test_transformed`

The fitted preprocessing model is also persisted for reuse during inference.

### 5.3 Model Training and Evaluation

Two classification algorithms are evaluated:

- Logistic Regression — baseline model.
- Random Forest — selected model.

The validation dataset is used for model comparison and classification threshold selection.

The selected Random Forest configuration is:

- 50 trees.
- Maximum depth: 8.
- Maximum bins: 32.
- Gini impurity.
- Square-root feature subset strategy.
- Random seed: 42.

A probability threshold of 0.60 is selected based on the highest F1-score among the tested validation thresholds.

The held-out chronological test dataset is evaluated using the selected model and frozen threshold.

**Held-out test results:**

| Metric | Result |
|---|---:|
| Precision | 92.36% |
| Recall | 90.48% |
| F1-score | 91.41% |
| Accuracy | 98.27% |
| PR-AUC | 0.9549 |
| ROC-AUC | 0.9773 |

These metrics measure performance against the project's synthetic, rule-generated labels. They should not be interpreted as evidence of real-world banking fraud detection effectiveness.

### 5.4 MLflow Tracking and Model Recovery

MLflow is used to track model experiments, parameters, metrics and model artifacts.

The project tracks:

- Logistic Regression baseline.
- Random Forest selected model.
- Classification threshold.
- Preprocessing pipeline.
- Random Forest model artifact.
- Inference configuration.

Both the preprocessing model and Random Forest model are logged under the selected Random Forest MLflow run.

During inference, the models are loaded from their MLflow run artifacts rather than retrained.

Model recovery is validated by comparing predictions and preprocessing outputs from the original and reloaded models.

The selected classification threshold is retrieved from the tracked run parameters and applied explicitly to the positive-class probability.

This keeps the inference threshold consistent with the threshold selected during validation.

## 6. Batch Inference Architecture

The inference workflow is implemented separately from model training.

It loads the persisted preprocessing pipeline and trained Random Forest model from MLflow.

New transaction batches are enriched using historical customer transaction information before scoring.

### 6.1 Batch 1

Batch 1 contains 5,000 incoming transactions generated for 5,000 customers.

The historical features are calculated using the 50,000 Silver transactions.

Each incoming transaction has 10 preceding historical transactions.

The fitted preprocessing pipeline transforms the incoming records, and the recovered Random Forest model generates fraud probabilities.

The selected threshold of 0.60 is applied to produce the final prediction.

Risk categories are assigned using probability-based rules:

| Risk category | Probability |
|---|---|
| HIGH | 0.80 and above |
| MEDIUM | 0.60 to below 0.80 |
| LOW | Below 0.60 |

The scored output includes transaction identifiers, predicted fraud probability, prediction, risk category and inference metadata.

### 6.2 Batch 2

Batch 2 contains 3,000 additional transactions.

Unlike Batch 1, its historical feature calculations include:

- The original 50,000 Silver transactions.
- The 5,000 previously scored Batch 1 transactions.

Therefore, each Batch 2 customer has 11 preceding transactions:

- 10 historical Silver transactions.
- 1 preceding Batch 1 transaction.

A customer-partitioned chronological window ensures that the current transaction is excluded from its own historical calculations.

The same persisted preprocessing pipeline, recovered Random Forest model and selected classification threshold are reused.

### 6.3 Persisting Batch Predictions

Scored transactions are maintained in:

`workspace.default.gold_transaction_risk_scores`

Batch 1 is initially persisted, followed by Batch 2 using an insert-only Delta MERGE.

The MERGE operation uses transaction identifiers to insert records that do not already exist.

The same Batch 2 is replayed to verify that existing transaction IDs are not inserted again.

This demonstrates idempotent replay behaviour for the same transaction identifiers under the implemented workflow. It is not a claim of exactly-once processing across a production distributed pipeline.

**Final validated scoring baseline:**

| Metric | Result |
|---|---:|
| Batch 1 records | 5,000 |
| Batch 2 records | 3,000 |
| Total scored records | 8,000 |
| Unique transaction IDs | 8,000 |
| Duplicate transaction IDs | 0 |

## 7. Curated Analytics Layer

A business-oriented analytical dataset is created from the scored transactions.

**Table:**

`workspace.default.gold_transaction_risk_analytics`

The curated table contains 8,000 records and 25 columns.

It retains business-relevant transaction, scoring, risk and lineage information while excluding intermediate machine learning vectors.

Analytical queries demonstrate:

- Risk category distribution.
- Highest-risk transactions.
- Transaction-type analysis.
- Merchant-category analysis.

The final audit reconciles the scored transaction table with the curated analytics table and verifies that no records are missing or extra.

## 8. Data Quality, Validation and Reliability

Validation is incorporated throughout the workflow rather than being limited to a single final check.

| Layer | Validation focus |
|---|---|
| Raw source | Record counts and unique transaction IDs |
| Bronze | Ingestion counts, duplicate counts and schema |
| Silver | Mandatory-field checks, quarantine and deduplication |
| Gold | Feature nulls, chronological correctness and historical aggregates |
| ML preparation | Split integrity, target validation and feature completeness |
| Model evaluation | Validation threshold selection and held-out test evaluation |
| Model recovery | Original-versus-loaded model consistency |
| Batch 1 | Input integrity, historical feature correctness and scoring |
| Batch 2 | Input integrity, historical feature correctness and scoring |
| Delta MERGE | Duplicate prevention and replay validation |
| Analytics | Record reconciliation, schema and lineage |
| Final audit | Prediction probability and threshold consistency |

The final end-to-end audit verifies the expected Silver, Gold, scoring and analytics record counts, transaction uniqueness, prediction integrity, model lineage and reconciliation between scored and curated outputs.

## 9. Key Engineering Design Decisions

### 9.1 Separation of Data Layers

Bronze, Silver and Gold tables separate ingestion, cleansing and feature engineering responsibilities.

This makes the data flow easier to inspect, validate and troubleshoot.

### 9.2 Persistent Delta Tables Between Workflows

Important intermediate datasets are persisted rather than relying on temporary in-memory DataFrames.

This allows downstream notebooks to operate independently when the required upstream tables and model artifacts are available.

### 9.3 Historical Feature Correctness

Customer-history features use preceding records only.

Ordering by transaction timestamp and transaction ID provides deterministic ordering when timestamps are equal.

This prevents the current transaction from contributing to its own historical features.

### 9.4 Training and Inference Separation

The preprocessing pipeline is fitted during training and reused during inference.

New transactions are transformed using the same fitted preprocessing logic instead of fitting new encoders or imputers on incoming data.

### 9.5 Model Reproducibility

MLflow tracks model artifacts and the selected classification threshold.

The inference workflow recovers these artifacts and validates their behaviour before scoring incoming transactions.

### 9.6 Idempotent Batch Replay

An insert-only Delta MERGE prevents records with already-existing transaction identifiers from being inserted again during replay of the same batch.

This provides a demonstrated safeguard against duplicate insertion in the implemented scenario.

## 10. Scope and Limitations

The project demonstrates an end-to-end batch data engineering and machine learning workflow.

The following boundaries are important:

- Transaction data is synthetic.
- Fraud labels are generated using predefined rules, not independently verified real-world fraud outcomes.
- Risk categories are illustrative probability bands.
- Batch inference is notebook-driven and not an automated real-time serving system.
- The project does not implement a production orchestration framework.
- The Delta MERGE replay test demonstrates idempotent insertion for the tested transaction IDs, not a complete exactly-once processing guarantee.
- The implementation does not establish production security, regulatory compliance, high availability or operational service-level guarantees.

These limitations are intentional boundaries of the project implementation, not capabilities that should be assumed to exist.

## 11. Repository Structure

The project source code and documentation are organised as follows:

```text
banking-transaction-intelligence/
│
├── notebooks/
│   ├── 01_data_generation.py
│   ├── 02_bronze_ingestion.py
│   ├── 03_silver_transformation.py
│   ├── 04_gold_feature_engineering.py
│   ├── 05_ml_dataset_preparation.py
│   ├── 06_model_training_evaluation.py
│   └── 07_batch_inference_analytics.py
│
├── src/
├── sql/
├── tests/
├── docs/
│   └── architecture.md
│
├── images/
├── README.md
├── .gitignore
└── LICENSE
```

## 12. End-to-End Outcome

The completed implementation demonstrates a complete batch-oriented Lakehouse and machine learning workflow:

1. Generate and persist synthetic transaction data.
2. Ingest 60,000 raw records into the Bronze layer.
3. Clean and deduplicate data into 50,000 Silver records.
4. Engineer customer-history and transaction features for 50,000 Gold records.
5. Prepare chronological ML datasets and reusable preprocessing artifacts.
6. Train and evaluate classification models with MLflow tracking.
7. Recover the trained model and preprocessing pipeline for inference.
8. Score two independent batches containing 8,000 transactions in total.
9. Validate historical feature correctness and batch replay behaviour.
10. Publish 8,000 reconciled records in the curated analytics table.

The result is an end-to-end, notebook-driven banking transaction intelligence platform demonstrating distributed data processing, Delta Lake storage, data quality engineering, temporal feature engineering, machine learning lifecycle management and batch risk analytics.