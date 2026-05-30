# Early Prediction of Sepsis Risk in Intensive Care Patients

# Using Machine Learning and Deep Learning Methods

## by

## Umut Arslan

## Engineering Project Report

## Yeditepe University

## Faculty of Engineering

## Department of Computer Engineering

## 2026

> **Document version:** `THESIS_DOCUMENT_v1.md` — plain-English revision of `THESIS_DOCUMENT.md`.  
> Technical content, figures, metrics, and file paths are unchanged. Wording is simplified for readability.

---

*i*

---

# Early Prediction of Sepsis Risk in Intensive Care Patients

# Using Machine Learning and Deep Learning Methods

## APPROVED BY:

## Assoc. Prof. Dr. [Supervisor Name]................................

## (Supervisor)

## Prof. Dr. [Committee Member Name]................................

## Assoc. Prof. Dr. [Committee Member Name]................................

## DATE OF APPROVAL: __ / __ / 2026

---

*ii*

---

## ACKNOWLEDGEMENTS

First, I would like to thank my advisor [Title and Name] for their guidance and support throughout this project.

I would also like to thank the faculty members of the Yeditepe University Faculty of Engineering, Department of Computer Engineering, who contributed to my education.

Finally, I would like to thank my family and friends for their endless support and encouragement throughout my education.

---

*iii*

---

## ABSTRACT

### Early Prediction of Sepsis Risk in Intensive Care Patients Using Machine Learning and Deep Learning Methods

Sepsis kills or seriously harms many ICU patients. The earlier staff can see the risk, the more time they have to treat it. This project builds a prediction system on hourly ICU records from the **MIMIC-III Clinical Database**. Instead of asking “does the patient have sepsis now?”, we ask “will sepsis start within the next few hours?” — for example, within six hours.

We tested two families of models. Classic machine learning reads a single hour of vitals and labs. Deep learning reads the last 24 hours as a time series. Both produce a risk score. We also explain those scores with SHAP, LIME, and attention maps, and expose everything through a REST API plus a web demo.

On a fixed test set (patients never seen during training), the best deep model (GRU) scored **AUROC 0.841** and **AUPRC 0.290**. The best snapshot model (tuned XGBoost) scored **AUROC 0.826** and **AUPRC 0.180**, using a rule that keeps specificity at 85% or higher. Time-window models clearly help when positives are rare. The finished prototype can be re-run and demonstrated as a decision-support tool.

**Keywords:** sepsis, early warning, MIMIC-III, machine learning, deep learning, explainable AI

---

*iv*

---

## LIST OF SYMBOLS AND ABBREVIATIONS

| Abbreviation | Meaning |
|--------------|---------|
| AUROC | Area under the ROC curve — overall ranking quality |
| AUPRC | Area under the precision–recall curve — useful when positives are rare |
| ICU | Intensive care unit |
| ML | Machine learning |
| DL | Deep learning |
| XAI | Explainable AI |
| REST | HTTP-based web service style |
| API | Application Programming Interface |
| SHAP | SHapley Additive exPlanations |
| LIME | Local Interpretable Model-agnostic Explanations |
| GRU | Gated Recurrent Unit |
| LSTM | Long Short-Term Memory |
| h | Prediction horizon in hours |

---

## LIST OF FIGURES

| Figure | Title | Section |
|--------|-------|---------|
| Figure 4.1 | Overall system architecture | §4.2.1 |
| Figure 4.2 | Project workflow | §4.2.3 |
| Figure 5.1 | Missing values in raw data | §5.1.2 |
| Figure 5.2 | HorizonLabel / class imbalance | §5.1.2 |
| Figure 5.3 | Patient-level train/val/test split | §5.1.4 |
| Figure 5.4 | Preprocessing pipeline | §5.1.4 |
| Figure 5.5 | Tabular feature importance (XGB/RF) | §5.2.1 |
| Figure 5.6 | XGBoost hyperparameter heatmap | §5.2.2 |
| Figure 5.7 | Prediction horizon comparison | §5.2.3 |
| Figure 5.8 | Deep learning model comparison | §5.3.1 |
| Figure 5.9 | BiGRU attention heatmap (training) | §5.3.1 |
| Figure 5.10 | Temporal Transformer training curves | §5.3.2 |
| Figure 5.11 | LIME local explanation example | §5.4 |
| Figure 5.12 | Demo application flow | §5.5.2 |
| Figure 6.1 | Optuna: baseline vs improved XGB/RF (h=6) | §6.3 |
| Figure 6.2 | ML ROC curves (five models) | §6.3 |
| Figure 6.3 | ML PR curves | §6.3 |
| Figure 6.4 | ML lead-time distributions | §6.3 |
| Figure 6.5 | ML confusion matrices | §6.3 |
| Figure 6.6 | ROC Curves for ML and DL (combined) | §6.5 |
| Figure 6.7 | Precision-Recall Curves for ML and DL (combined) | §6.5 |
| Figure 6.8 | Confusion Matrix of the Temporal Transformer | §6.5 |
| Figure 6.9 | SHAP global summary (XGBoost) | §6.6 |
| Figure 6.10 | BiGRU time attention (24 hours) | §6.6 |
| Figure 6.11 | Transformer time attention | §6.6 |
| Figure 6.12 | Ensemble ROC and PR curves | §6.7 |
| Figure 6.13 | Threshold choice in light of clinical cost | §6.7 |
| Figure 6.14 | Summary of advanced analyses | §6.7 |

*Extra training curves and alternate plots (quick/standard/thorough tiers): see [Appendix E — Extra figure catalog](#e-extra-figure-catalog).*

---

## LIST OF TABLES

| Table | Title | Section |
|-------|-------|---------|
| Table 2.1 | Classic ML literature comparison | §2.1 |
| Table 2.2 | Deep learning literature comparison | §2.2 |
| Table 2.3 | Comparison with sepsis-early-detection | §2.4 |
| Table 3.1 | Software stack | §3.2 |
| Table 3.2 | Performance metrics | §3.4 |
| Table 3.3 | Preprocessing and evaluation protocol | §3.5 |
| Table 4.1 | Functional requirements | §4.1.1 |
| Table 4.2 | Non-functional requirements | §4.1.2 |
| Table 5.1 | Feature groups (18 features) | §5.1.1 |
| Table 5.2 | Prediction horizon comparison (XGBoost) | §5.2.3 |
| Table 5.3 | Recurrent model summary | §5.3.1 |
| Table 6.1 | Requirement–evidence summary | §6.1 |
| Table 6.2 | Machine learning test results | §6.3 |
| Table 6.3 | Deep learning test results | §6.4 |
| Table 6.4 | SHAP global feature ranking | §6.6 |
| Table 6.5 | Threshold analysis (bootstrap) | §6.7 |
| Table 6.6 | DL ensemble comparison | §6.7 |

---

*vii*

---

## Table of Contents

**Front matter**

- Approval page
- Acknowledgements
- Abstract
- List of symbols and abbreviations
- List of figures
- List of tables

**Main chapters**

1. [Introduction](#1-introduction)
   - 1.1 [Problem Statement](#11-problem-statement)
   - 1.2 [Requirements](#12-requirements)
2. [Background](#2-background)
   - 2.1 [Standard Machine Learning Models](#21-standard-machine-learning-models)
   - 2.2 [Deep Learning Techniques](#22-deep-learning-techniques)
   - 2.3 [Class Imbalance and Goal Definition](#23-class-imbalance-and-goal-definition)
   - 2.4 [Comparison with sepsis-early-detection](#24-comparison-with-sepsis-early-detection)
3. [Methodology](#3-methodology)
   - 3.1 [Prediction Approaches](#31-prediction-approaches)
   - 3.2 [Libraries and Frameworks](#32-libraries-and-frameworks)
   - 3.3 [Model Families](#33-model-families)
   - 3.4 [Performance Metrics](#34-performance-metrics)
   - 3.5 [Data Preparation and Evaluation Protocol](#35-data-preparation-and-evaluation-protocol)
4. [Analysis and Design](#4-analysis-and-design)
   - 4.1 [Analysis](#41-analysis)
   - 4.2 [Design](#42-design)
   - 4.3 [Model Selection](#43-model-selection)
5. [Implementation](#5-implementation)
   - 5.1 [Data and Preprocessing](#51-data-and-preprocessing)
   - 5.2 [Classic Machine Learning Models](#52-classic-machine-learning-models)
   - 5.3 [Deep Learning Models](#53-deep-learning-models)
   - 5.4 [Explainability](#54-explainability)
   - 5.5 [REST API and Demo Application](#55-rest-api-and-demo-application)
   - 5.6 [Parallel Sensitivity Experiment](#56-parallel-sensitivity-experiment)
6. [Testing and Evaluation](#6-testing-and-evaluation)
   - 6.1 [Requirement–Evidence Summary](#61-requirement-evidence-summary)
   - 6.2 [Unit and End-to-End Tests](#62-unit-and-end-to-end-tests)
   - 6.3 [Machine Learning Results](#63-machine-learning-results)
   - 6.4 [Deep Learning Results](#64-deep-learning-results)
   - 6.5 [Comparing ML and DL](#65-comparing-ml-and-dl)
   - 6.6 [Explainability (XAI)](#66-explainability-xai)
   - 6.7 [Additional Analyses](#67-additional-analyses)
7. [Conclusion](#7-conclusion)
   - 7.1 [Goals and Achievements](#71-goals-and-achievements)
   - 7.2 [Limitations](#72-limitations)
   - 7.3 [Future Work](#73-future-work)
   - 7.4 [Technical Contribution](#74-technical-contribution)

[References](#references) · [Appendices](#appendices)

### Reading guide (plain language)

| Term | Simple meaning |
|------|----------------|
| **Horizon (h=6)** | “Will sepsis start in the next 6 hours?” |
| **Snapshot model** | Uses one hour of patient data |
| **Window model** | Uses the last 24 hours of patient data |
| **Frozen split** | The same patients always stay in train, validation, or test |
| **AUROC** | How well the model ranks high-risk patients above low-risk ones |
| **AUPRC** | How well the model finds rare positive cases |
| **Sens@Spec85** | Catch rate while keeping false alarms under control (specificity ≥ 85%) |
| **Lead-time** | How many hours before sepsis the first correct alarm appears |

---

## 1. Introduction

### 1.1 Problem Statement

Sepsis remains one of the leading contributors to mortality and morbidity within intensive care units. The implementation of early warning capabilities provides clinicians with the benefit of additional risk scoring in conjunction with the standard clinical and laboratory information to enable early intervention.

This project leverages the MIMIC-III Clinical Database with hourly time-series data to forecast if the onset of sepsis will occur in a given future time frame. It also strives for model interpretability, in addition to accuracy.

We seek to solve the following: Given the sequence of hourly patient observations and simple patient demographics, determine if sepsis will be initiated within a fixed horizon, such as 6 hours. This is a binary classification problem, resulting in a yes/no output.

The problem context is as follows: The data are drawn from an anonymized collection of multi-center intensive care unit (ICU) data. Predictions can be made from either a given timepoint (tabular, snapshot) or 24-hour data from a window around a given time point (deep learning). Model outputs are meant to help with clinical decisions and do not serve as a final diagnosis. Prospective clinical validation of the developed models is out of scope of this work.

**Why should the above be pursued:**

1. Positive cases are rare, hence we must work with metrics well suited to imbalanced datasets (especially AUPRC) and provide a useful trade-off between sensitivity and specificity.
2. Snapshot and time-window approaches are compared in our experiments over the same data set.
3. We provide the working research prototype, a web demo, and a REST API to support further research and development instead of just off-line experiments.

### 1.2 Requirements

The system should make sepsis risk within a fixed window predictions from the hourly ICU observations using classical ML and deep learning. Scores are presented in an explainable demo environment.

**Functional requirements**

- Provide binary classification for both a snapshot (tabular) and 24-hour (sequence, sliding window).
- Train a set of five classical ML algorithms on tabular data: Logistic Regression, Random Forest, XGBoost (gradient tree boosting), Gradient Boosting, and Gaussian Naive Bayes.
- Train a set of four deep learning algorithms (sequence classification): Gated Recurrent Unit (GRU), Long Short-term Memory (LSTM), Bidirectional GRU (BiGRU) + Attention, and Temporal Transformer.
- Assess all models against a fixed patient-level training/validation/test set split.
- Compute SHAP global feature importance scores for tabular (ML) models, LIME local explanation scores for an individual case, and attention maps (activation) for a case for deep learning models.
- Provide prediction and metadata services over the REST API; the demonstration application should present both snapshot and window predictions.

**Non-functional requirements**

- Fit feature scaler on training data only (no data leakage).
- The dataset splits manifest (`splits.json`) is not changed from now on; the dataset splits should be reused in each experiment.
- Provide unit and end-to-end smoke test suites for the REST API in pytest.
- Keep code, trained models, and generated reports as traceable as possible through a dedicated phase folders (`adim_*`).
- The implementation is written in Python 3.x with scikit-learn, XGBoost, PyTorch, FastAPI, and Next.js; CPU is required, GPU can be used for experiments.

**Performance requirements**

- Provide accuracy metrics for binary classification: AUROC, AUPRC.
- Provide accuracy metrics to align with a medical policy: F1, sensitivity at fixed specificity (≥ 0.85), lead-time distributions. All accuracy and policy metrics are evaluated against the frozen patient-level test split.
- Provide feature importance (SHAP, LIME) for tabular models and activation (attention) for sequence models.
- Provide unit and end-to-end (`verify_pipeline_e2e.py`) tests for the entire solution: **28** unit tests (unit) and **13** end-to-end HTTP tests (e2e-http).

See [§6.1](#61-requirement-evidence-summary) for an extended requirement-to-evidence mapping.

---

## 2. Background

This chapter begins by contextualizing our project within the broader landscape of sepsis research. Numerous teams have endeavored to forecast sepsis onset utilizing intensive care unit (ICU) datasets. However, performance metrics vary dramatically based on a single methodological decision: does the model aim to identify sepsis occurring at the present moment, or to anticipate its occurrence several hours in advance? Our investigation centers on the latter scenario, a more challenging endeavor that offers greater clinical value.

### 2.1 Standard Machine Learning Models

The application of standard machine learning to tabular ICU data (e.g. the MIMIC-III dataset) for sepsis-early-detection is relatively mature. Reyna et al. [2] evaluated a wide range of algorithms, including XGBoost, achieving a validation AUROC of approximately 0.80. Zhao et al. [6] employed machine learning techniques to forecast sepsis within MIMIC-III ICU logs. As summarized by systematic reviews from Moor et al. [4] and Islam et al. [7], the MIMIC-II/MIMIC-III datasets remain predominant among study cohorts; AUROCs tend to cluster between 0.80–0.97, yet definitions of sepsis, prediction windows, and evaluation strategies differ significantly across investigations.

| Study | Data / method | AUROC | Note |
|-------|---------------|-------|------|
| Reyna et al. (2020) [2] | Tabular ML (XGBoost) | 0.80 | Validation; early prediction protocol |
| Zhao et al. (2021) [6] | MIMIC-III; ML algorithms | — | Early sepsis prediction; see [6] |
| This work (ML) | MIMIC-III; XGBoost, h=6 | 0.822 | Test; frozen split |
| This work (ML) | MIMIC-III; XGBoost + Optuna, h=6 | 0.826 | Test; frozen split |

A direct comparison is only possible when protocols (horizon, split, threshold) are equivalent. We use a 6-hour horizon and a policy requiring specificity ≥ 0.85.

### 2.2 Deep Learning Techniques

Time-series ICU records are typically modeled using recurrent neural networks and attention-based architectures. Moor et al. [3] documented an AUROC of 0.846 (95% CI: 0.841–0.852) on internal validation and 0.761 on external cohorts using a deep learning model enhanced with self-attention layers. Goh et al. [5] constructed a system (SERA) leveraging both structured datasets and clinical notes, demonstrating an AUROC of 0.94 twelve hours prior to sepsis onset. Yan et al. [8] provide an overview of how incorporating clinical text may augment sepsis prediction performance.

| Study | Architecture / data | AUROC | Note |
|-------|----------------------|-------|------|
| Moor et al. (2023) [3] | Deep learning + self-attention; multi-site | 0.846 (internal) / 0.761 (external) | Sepsis-3; hourly ICU data |
| Goh et al. (2021) [5] | SERA (tabular + clinical text) | 0.94 | 12 hours ahead |
| This work (DL) | GRU; 24-hour window, MIMIC-III | 0.841 | Test; frozen split |

Our work employed a GRU sequence model, which yielded the best AUPRC (0.290) ([§6.4](#64-deep-learning-results)).

### 2.3 Class Imbalance and Goal Definition

Prevalence of sepsis at the patient level is approximately 7.27%, whereas prevalence of the binary goal (HorizonLabel, e.g., 6-hour horizon) is roughly 2.71% (Phase 3 preprocessing). This distinction may explain why the AUROC looks good and absolute F1 remains mediocre. Moor et al. [4] and Islam et al. [7] recommend reporting AUPRC (not just AUROC) in the presence of rare positive events.

**AUPRC explanation:** A random classifier yields an AUPRC near the prevalence (approx. 0.027 on our test set). XGBoost's AUPRC 0.180 represents a ~6–7x elevation over that. Though the number appears small, that is typical in imbalanced datasets. The high AUPRCs from instant-detection studies (e.g. 0.65 on validation) are not meant to be directly compared; their setup is different (task, split, method) ([§6.3.1](#631-why-auprc-looks-low)).

### 2.4 Comparison with sepsis-early-detection

The reference sepsis-early-detection study focuses on instantaneous sepsis (SepsisLabel, h=0) and cites an XGBoost validation AUROC near 0.958. We compared against that project in Phases 4.5 and 4.6.

| Dimension | sepsis-early-detection | This work (sepsis-son) |
|-----------|------------------------|-------------------------|
| Target | Instant sepsis (h=0) | 6-hour ahead horizon (h=6) |
| Features | ~22+ (may include Hour, Unit, ID) | 18 (lower leakage risk) |
| Split | Patient-level external split | Patient-level frozen split |
| Balance | SMOTEENN 1:1 | `scale_pos_weight` / `class_weight` |
| HPO | Optuna (F1, row CV) | Optuna (val AUROC, separate patient val) |
| Reporting | Validation, threshold 0.5 | Test, Spec≥0.85 threshold |

**What we implemented (Phase 4.6):** Optuna hyperparameter tuning for XGB/RF; `metadata.json` version control.

**What we excluded on purpose:** SMOTEENN 1:1 (can inflate metrics on patient splits); instantaneous detection task definition; `Patient_ID` / `Hour` as features; row-wise cross-validation.

**Note (parallel path):** The main workflow utilizes `scale_pos_weight` / `class_weight`, not SMOTE. A separate experiment (`adim_10_2026-05-23/rapor.md`) explored SMOTETomek + v2 preprocessing to evaluate sensitivity; it was not the main protocol. Canonical gains came from Optuna and the frozen split.

On the h=6 protocol, Optuna boosted test AUROC from 0.822 to 0.826 for XGBoost and from 0.798 to 0.815 for Random Forest (`adim_4_6_2026-05-20/rapor.md`). The remaining AUROC differential (roughly 0.13) versus sepsis-early-detection is primarily attributable to the task definition and features, an acceptable trade-off in early-warning settings.

---

## 3. Methodology

In this chapter, we discuss the approach we took before getting into the implementation details in Section 5. As per typical ICU sepsis works, we followed the following design choices: tabular models with early-warning features from Reyna et al. [2], temporal deep models from Moor et al. [3], and reporting guidelines from systematic reviews [4, 7]. We used the snapshot (single timepoint) and 24-hour window approaches on a fixed set of patient splits and reported appropriate metrics for rare positive cases (see Section 5).

### 3.1 Prediction Approaches

Reyna et al. [2] take each hour as an individual feature vector for tabular models; Moor et al. [3] show that for labels that rely on future deterioration in the near future, the performance of temporal models can be improved by ranking. We compare these two approaches on the same patient cohort.

- **Tabular (snapshot):** A binary classification problem with 18 input features at each hour; five tabular (classic ML) models produce score outputs.
- **Sequence (windowed):** A model that uses W=24 hours of data from the past as input; GRU, LSTM, BiGRU+Attention and a temporal transformer model.

A time *t* **HorizonLabel** is positive if the patient developed sepsis in interval (*t*, *t*+*h*]. For our main protocol, we chose **h=6**; we also include **h=0** and **h=24** for comparison.

Horizon labels are highly imbalanced: only 2.71% of time points have positive labels (h=6). Following Moor et al. [4] and Islam et al. [7], we did not create synthetic instances to balance the data as this can inflate performance metrics across patient-level splits. Instead, we followed their guideline and used `scale_pos_weight` / `class_weight` for balanced binary cross entropy with a patient level frozen split.

### 3.2 Libraries and Frameworks

- **Python:** Data preprocessing / training / backend logic
- **pandas / NumPy:** Tabular data / pre-tensor array data
- **scikit-learn:** Classic ML model library / scaler
- **XGBoost:** Tabular gradient-boosted model
- **PyTorch:** Training and inference of sequence models
- **FastAPI:** REST API / OpenAPI schema
- **Next.js:** Frontend demo (`/simulator`, `/aciklanabilirlik`)
- **React:** UI components for the demo frontend
- **SHAP:** Feature importance / explanations
- **LIME:** Model explanations / feature attribution

We use the MIMIC-III Clinical Database [1], preprocessed for our purposes and de-identified. We use the libraries above across all experiments; we also use the `adim_*` folders for phase-identifiable data.

### 3.3 Model Families

**Classic ML:** Logistic regression / Gaussian Naive Bayes as baselines; random forest / gradient boosting / XGBoost [2] as strong tabular models. Hyperparameters for XGBoost and random forest were set with Optuna, a search method based on validation AUROC and the patient-level validation dataset.

**Deep learning:** LSTM and GRU were used as base sequence models; we also evaluate BiGRU+Attention [3] as a more advanced sequence model and a CLS-based temporal transformer. To save time and computational cost on CPU hardware, we offer three tiers for training speed and complexity: Quick (10 iterations), Standard (20 iterations), and Thorough (40 iterations).

**Explainability:** We use SHAP [9] to evaluate importance of tabular features for the whole cohort; we use LIME [10] for case-level explanations; and we use attention weights from the softmax layers for sequence models (see [Section 6.6](#66-explainability-xai)).

### 3.4 Performance Metrics

As shown in [4] and [7], we focus on AUPRC as the most representative performance metric for imbalanced positive class. We also present AUROC for general model performance and summary rankings.

- **AUROC:** General model ranking across thresholds
- **AUPRC:** Performance on rare positives — main performance metric
- **Sens@Spec=0.85:** The sensitivity given 85% specificity — clinical threshold for alarm
- **F1:** Balance of precision and recall
- **Lead-time:** Time between first alarm on time *t* and sepsis onset at time *t*+*k*
- **Brier:** Probabilistic score (calibration, only tabular models)

All thresholds for Sens@Spec=0.85 were set from the validation split (to follow [2]) and tested as-is without modification on the frozen test set. The lead-time was calculated based on correct positive predictions (see [3]). Our primary analysis on the test set was focused on final performance metrics. Clinical validation on prospective data is not in scope of this work.

### 3.5 Data Preparation and Evaluation Protocol

The hourly data for the full cohort are run through our 8-step preprocessed pipeline in Phase 3: Merge & clean → Within-patient fill → Transform and scale → Encode → HorizonLabel → Window → Split → Frozen split.

- **Merge and clean:** Read in the preprocessed cohort files / Drop columns that are unstable or have excessive data missing (90%+)
- **Within-patient fill:** Within-patient fill / Interpolate vitals / labs forward/backward within the patient's ICU stay
- **Transform and scale:** log1p transformation of a subset of lab data / fit a StandardScaler on the training subset, only
- **Encode:** Gender one-hot encoding → 18 final input features
- **Label:** HorizonLabel set for time *t* for sepsis at h=6 (main protocol)
- **Window:** 24 hour window of data at stride 6 to prepare tensor inputs
- **Split:** Patient-level 70% (train) / 15% (val) / 15% (test) stratified by sepsis label
- **Freeze:** Frozen splits in `splits.json` are applied in all phases of the experiment

Our split yields 28234 / 6051 / 6051 patients in train, validation, and test (seed=42). All details of data splits can be found in [Section 5.1](#51-data-and-preprocessing).

---

## 4. Analysis and Design

This chapter describes what the system must do and how its parts fit together. It is written without tying the design to a specific operating system or vendor, so the architecture can be understood on its own. Concrete tool names (FastAPI, PyTorch, and so on) appear in Chapter 5.

### 4.1 Analysis

The project requirements were shaped by the objectives established in Chapter 1: forecasting sepsis risk several hours in advance, conducting a fair evaluation of tabular and sequence-based models, providing model interpretability, and delivering a functional proof-of-concept. These goals have been translated into specific testable items, as shown in the tables below.

#### 4.1.1 Functional Requirements

- **FR-1:** Generate probability estimates using no fewer than five standard ML models on individual snapshots
- **FR-2:** Generate probability estimates using no fewer than four sequence models on 24-hour observation windows
- **FR-3:** Deliver performance metrics based on a consistent patient-level train/val/test division
- **FR-4:** Return feature importance at the global level for tabular models, provide case-level explanations, and visualize temporal attention patterns
- **FR-5:** Implement an HTTP interface to return predictions with supporting metadata, while the demo frontend displays inference across both snapshot and sliding-window scenarios

The combination of FR-1 and FR-2 satisfies the two distinct forecasting pathways outlined in Section 3.1. FR-4 guarantees that the predicted risk is not an opaque output; stakeholders—clinicians or research assistants—should be able to see which features drove a specific prediction. The functionality in FR-5 allows model inference to function as a reusable API that the demo application can call.

#### 4.1.2 Non-Functional Requirements

- **NFR-1:** Ensure that the feature normalization parameters are derived exclusively from the training set
- **NFR-2:** Maintain a static patient split manifest and reuse it consistently across all experiments
- **NFR-3:** Ensure that the API is fully covered with unit tests, as well as high-level smoke tests to verify functionality
- **NFR-4:** Organize all artifacts generated during the experiment into their designated directories named with the `adim_` prefix

NFR-1 and NFR-2 safeguard scientific integrity: data from neither the validation nor the test set should be used during preprocessing or training. NFR-3 and NFR-4 facilitate reproducibility and project maintainability: a future practitioner should be able to run the code again without issue or trace a specific performance metric to its corresponding phase directory.

### 4.2 Design

The design consists of a straightforward data pipeline: hourly time-series data is ingested and preprocessed into a unified format; two parallel pipelines then train models and generate predictions; finally, a unified interface serves those predictions and associated explanation data. The diagrams below (Figures 4.1 and 4.2) illustrate the system in broad strokes; the system architecture, data flow diagram, runtime interaction diagram, and component diagram further break down the architecture to describe data movement across stages, component-level interconnections, and the major software elements involved.

#### 4.2.1 System Architecture

Figure 4.1 provides a visual summary of the system's components. Data flows from raw patient inputs in ICU units, passes through a preprocessing stage that generates both snapshot and sequence inputs, then moves into the two model inference engines. The API layer exposes the output data back to the web frontend on the far right.

#### Figure 4.1. Overall system architecture

![Figure 4.1. Overall system architecture](figures/adim_1_2026-05-07/mimari_genel.png)

Functionally, each box in the architecture maps to a distinct `adim_` folder (ranging from `adim_2` to `adim_9`) that represents a logical project stage: raw data, training, inference engine, web frontend, etc. This compartmentalization makes it possible to modify a single component (e.g. retraining models) without impacting the rest of the stack.

#### 4.2.2 Users and Stakeholders

There are four primary user types who interact with our application at different times:

- **Clinician / web app user:** Enters the patient's attributes into the web form or uses a pre-set sample set; then reads the model's probability output and accompanying explanation.
- **Data engineer:** Prepares the raw hourly data into preprocessed features; generates the data_split manifest; runs data preprocessing code.
- **Data scientist:** Runs the experiments with each model and collects evaluation metrics using a consistent test dataset split; runs the inference code.
- **Integrator:** Deploys the inference engine backend to a public API and connects its endpoint to the web frontend.

The demo is focused primarily on the first role: it demonstrates a risk score and a brief explanation within a clinical workflow. The other roles are reflected in the development and assessment work described in Chapters 5–6.

#### 4.2.3 Data Flow

Figure 4.2 summarizes the project lifecycle, from initial planning through to delivery of the demo. The mermaid diagram that follows traces the same sequence, but from a data-engineering perspective: each phase depends on the outputs produced by the preceding phase, and both ML and DL pipelines draw upon an identical feature set that has already been cleansed.

#### Figure 4.2. Project workflow

![Figure 4.2. Project workflow](figures/adim_1_2026-05-07/tez_akis_semasi.png)

*Source: Phase 1 planning — phases of data preparation through to demo delivery.*

```mermaid
flowchart LR
  subgraph ingest [DataIngestion]
    Raw[RawHourlyObservations]
  end
  subgraph prep [Preprocessing]
    Clean[CleanAndFill]
    Split[PatientSplit]
    Feat[ScaleAndEncode]
    Win[BuildWindows]
  end
  subgraph train [Training]
    MLTrain[TabularModels]
    DLTrain[SequenceModels]
  end
  subgraph serve [Serving]
    API[PredictionService]
    XAI[ExplanationService]
  end
  subgraph ui [Interface]
    Demo[DemoPanel]
  end
  Raw --> Clean --> Split --> Feat
  Feat --> MLTrain
  Feat --> Win --> DLTrain
  MLTrain --> API
  DLTrain --> API
  MLTrain --> XAI
  DLTrain --> XAI
  API --> Demo
  XAI --> Demo
```

In preprocessing, we employ a shared processing path (cleaning → splitting → standardization) alongside a window-based path that is used only for sequence models. During inference, each trained model is registered exactly once within a common repository, ensuring that both snapshot and window APIs can retrieve predictions from the same collection.

#### 4.2.4 Sequence Diagram

The sequence diagram captures a typical demo interaction. A user supplies input data through the frontend, the backend selects and loads the appropriate model, and it returns risk probabilities. If requested, an explanation is then retrieved via a second request. By isolating the prediction step from the explanation retrieval, we preserve low latency for use cases where only the score is required.

```mermaid
sequenceDiagram
  participant U as User
  participant F as DemoUI
  participant A as PredictionService
  participant M as ModelLayer
  participant X as ExplanationLayer
  U->>F: Select snapshot or preset
  F->>A: Prediction request
  A->>M: Compute score
  M-->>A: Probabilities
  A-->>F: Response body
  F->>U: Cards and alerts
  opt Explanation request
    F->>A: Explain request
    A->>X: Importance or local breakdown
    X-->>F: Top feature contributions
  end
```

#### 4.2.5 Class Diagram

The class diagram organizes the codebase into the main logical components. A preprocessing component prepares the data in preparation for both model families. The prediction endpoint dispatches requests to either the tabular or the sequence model collection and may optionally forward calls to the explanation service. This organization closely follows the package structure outlined in Chapter 5.

```mermaid
classDiagram
  class PreprocessingModule {
    +loadRawStream()
    +handleMissingValues()
    +createSplitManifest()
    +fitScaler()
  }
  class TabularModelPool {
    +train()
    +probability(): Float
  }
  class SequenceModelPool {
    +train()
    +probability(): Float
    +timeWeights(): Vector
  }
  class ExplanationService {
    +globalImportance()
    +localExample()
    +timeMap()
  }
  class PredictionEndpoint {
    +tabularPredict()
    +sequencePredict()
  }
  PreprocessingModule --> TabularModelPool
  PreprocessingModule --> SequenceModelPool
  PredictionEndpoint --> TabularModelPool
  PredictionEndpoint --> SequenceModelPool
  PredictionEndpoint --> ExplanationService
```

#### 4.2.6 State Diagram

The demo UI conceptualizes each case as transitioning from a baseline monitoring state to a high-risk state once a risk score exceeds a predefined threshold; the system returns to the monitoring state following a manual reset. (This is a workflow simulation, not an operational alarm system.)

```mermaid
stateDiagram-v2
  [*] --> Monitoring
  Monitoring --> HighRisk: score_above_threshold
  HighRisk --> Monitoring: user_reset
```

No production database is used; instead, the system relies on file-based storage. All outputs—cleaned feature tables, sequence windows, model weights, and explanation artifacts—are persisted to disk within dedicated phase- and backend-specific folders. The conceptual entity-relationship sketch below illustrates the relationships among patient records, data splits, and model runs; there is no distinct database server component.

```mermaid
erDiagram
  PATIENT ||--o{ OBSERVATION_ROW : overTime
  SPLIT_MANIFEST ||--|{ PATIENT : trainValTestAssignment
  PROCESSED_TABLE ||--o{ OBSERVATION_ROW : derivedFrom
  WINDOW_TENSOR ||--|{ PATIENT : trainingSubset
  MODEL_WEIGHT ||--|| TRAINING_RUN : underFixedSplit
```

### 4.3 Model Selection

Our model-selection strategy rests on two guiding questions. Which architectures represent established baselines in the sepsis-detection literature? How should label definitions and sliding-window constructions be formulated so that tabular and sequence models can be compared on an equal footing?

#### 4.3.1 Tabular vs. Sequence Models

A tabular model is intended to accept a single observation in time and corresponds to our snapshot-prediction API. By contrast, a sequence model ingests the most recent 24 hours of data and corresponds to our window-based API. Both model families operate on the same 18 feature set, and both are evaluated against the same held-out test set. Consequently, any observed differences in performance metrics arise from differences in input context and network architecture rather than from a differing cohort or evaluation design.

#### 4.3.2 Horizon Label and Window Design

We have specified the labeling scheme and window configuration with precision to guarantee reproducibility from training to final evaluation. The algorithmic sketch below mirrors the pre-processing code written for Phase 3 (see [Section 5.1](#51-data-and-preprocessing)).

```
PROCEDURE LabelSepsisWithinHorizon(timeSeries, horizonHours):
  for each time t:
    if sepsisOnset occurs in (t, t + horizonHours]:
      target[t] ← Positive
    else:
      target[t] ← Negative

PROCEDURE BuildWindow(timeSeries, W, stride):
  output ← empty list
  for each patient:
    if length ≥ W: create sliding windows (with stride)
    else: zero-pad for a single window (exclude stations below defined threshold)
  return output tensor and mask
```

Under our primary protocol, **W=24** hours, **stride=6** hours, and **horizonHours=6**. Any patients with shorter observation periods are padded as necessary; patients with observations that are too brief are omitted to avoid constructing windows that would be semantically empty.

---

## 5. Implementation

The design developed in Chapter 4 was implemented in this chapter by working in numerical stages (`adim_*`). At each stage we produced scripts, models, figures, and a brief report. The sections below follow that sequence: preprocessing, then tabular models, then sequence models, then explainability, the API and demo, and finally the parallel sensitivity branch.

### 5.1 Data and Preprocessing

> **Source:** `adim_2_2026-05-07/`, `adim_3_2026-05-07/`

The work in phase 2 investigated the raw cohort; in phase 3 the cohort was transformed to the fixed table of 18 features and the sequence tensors required for every subsequent phase. These preprocessing choices reflect §3.5 and §4.3.2.

#### 5.1.1 Data

The cohort is based on hourly ICU records in the MIMIC-III database [1]. After combining set A and set B, we retained vitals, labs and stay-level demographics that are frequently used in previous sepsis prediction work and that also survived the missing-value filter.

- **Source:** MIMIC-III Clinical Database — hourly ICU patient observations.
- **Summary:** ~40,336 patients; ~1.55M raw rows; train / val / test patients **28,234 / 6,051 / 6,051** [Phase 3 report].
- **Patient-level sepsis rate:** ~**7.27%** (stratified in exactly the same way across the three splits).
- **HorizonLabel positive rate:** ~**2.71%** (6-hour horizon).

**List of features (18 features)**

| Group | Features |
|-------|----------|
| Vitals | HR, O2Sat, Temp, MAP, Resp |
| Labs | BUN, Chloride, Creatinine, Glucose, Hct, Hgb, WBC, Platelets |
| Demographics / stay | Age, HospAdmTime, ICULOS |
| Gender (1-hot) | Gender_0, Gender_1 |

#### 5.1.2 Data EDA and Cleaning

Exploratory analysis found that many raw columns were almost always missing at the row level. Instead of trying to impute unstable fields we opted for a proven set of 18 features and then filled in missing values within each patient. Figures 5.1 and 5.2 summarize missingness and label imbalance.

EDA found **>80% missing values** in many of the raw columns. To match a proven feature list we dropped those columns, and we then filled missing values within each patient via forward/backward fill. The full pipeline has eight steps; it starts with a merge and ends with group fill using `transform` to maintain pandas 2.x compatibility.

#### Figure 5.1. Missing values in raw data

![Figure 5.1. Missing values in raw data](figures/adim_2_2026-05-07/missing_bar.png)

#### Figure 5.2. HorizonLabel / class imbalance

![Figure 5.2. HorizonLabel / class imbalance](figures/adim_2_2026-05-07/label_balance.png)

Additional EDA plots (boxplots for vitals and labs, missing heatmap, distribution of sequence length) are in [Appendix E](#e-extra-figure-catalog).

#### 5.1.3 Feature Engineering and Standard Scaling

For labs, we applied log-transforms to stabilize very skewed distributions, and we applied standard scaling to vitals and labs to make them comparable for tree-based and linear models. The scaler was learned only from training patients and is not refit when applied to validation or test patients.

We used log-transforms for several lab fields. Gender was 1-hot encoded. Standard scaling was fit only on the training patients.

#### 5.1.4 Split and Window Generation

The Phase 3 split manifest was marked frozen and used in Phases 4–7. Sliding window datasets were constructed with the same scaled features, yielding one tensor file for training sequence models.

Patient-level `splits.json` was frozen for all experiments. The `windows_train.npz` data was derived from **HorizonLabel** plus sliding windows defined by **W=24 / stride=6**, resulting in a tensor of shape **94,535 × 24 × 18**.

#### Figure 5.3. Patient-level train/val/test split

![Figure 5.3. Patient-level train/val/test split](figures/adim_3_2026-05-07/train_val_test_split.png)

#### Figure 5.4. Preprocessing pipeline flow

![Figure 5.4. Preprocessing pipeline flow](figures/adim_3_2026-05-07/pipeline_flow.png)

### 5.2 Classic Machine Learning Models

> **Source:** `adim_4_2026-05-07/rapor.md`, `adim_4_6_2026-05-20/rapor.md`, `adim_4_7_2026-05-23/rapor.md`

In Phase 4, we trained five snapshot classifiers on the h=6 label, used Optuna to fine-tune the best-performing models, and then registered them as endpoints in the backend snapshot service. A subsequent sub-phase expanded this set to include instant (h=0) and 24-hour (h=24) windows, allowing us to benchmark prediction horizons.

#### 5.2.1 Model Training

We adhered to a uniform training split and identical class-weighting schedule across all five models. Specificity targets on the validation set informed our threshold selection, which was then serialized into a JSON file to ensure predictable behavior during inference.

The tabular models in `train_5_models.py` achieved a specificity of roughly 0.85. XGBoost was fitted with a defined hyperparameter grid and `scale_pos_weight`, while the remaining models relied on class weighting. Deployment thresholds are hardcoded in `snapshot_thresholds.json` and consumed by the backend service. Inference is exposed via `/predict/snapshot`.

#### Figure 5.5. Tabular feature importance (XGB/RF)

![Figure 5.5. Tabular feature importance (XGB/RF)](figures/adim_4_2026-05-07/feature_importance_xgb_rf.png)

#### 5.2.2 Hyperparameter Optimization

We borrowed the Optuna tuning logic from the sepsis-early-detection reference codebase, excluding its SMOTE oversampling and instant-detection pipelines. Our objective function was the validation set AUROC for models trained on the frozen patient split.

We adapted only Optuna hyperparameter optimization from **sepsis-early-detection** (skipping SMOTEENN and instant detection). XGBoost and Random Forest were tuned using validation AUROC on the h=6 horizon. After optimization, the resulting models were persisted to backend snapshots. Notably, we reduced the Random Forest memory footprint from 883 MB to approximately 5.6 MB by capping the number of trees.

#### Figure 5.6. XGBoost hyperparameter heatmap

![Figure 5.6. XGBoost hyperparameter heatmap](figures/adim_4_2026-05-07/xgb_grid_heatmap.png)

#### 5.2.3 Prediction Horizon Extension

To isolate the variable of time-to-event from the choice of learner, we refit the same XGBoost pipeline for two additional targets: instant (h=0) and 24-hour (h=24) labels. Each prediction window is assigned its own API route so that the application can toggle scenarios dynamically without recomputing the model.

**h=0 (instant SepsisLabel)** models were registered to the backend under `current_*.pkl` (`POST /predict/snapshot/current`). **h=24** was trained on five models using features from the h=24 preprocessing stage (stored in `data/processed/h24/`), yielding a positive case rate of roughly 4.8%.

| Horizon | XGBoost AUROC (test) | XGBoost AUPRC (test) | Backend endpoint |
|---------|----------------------|----------------------|------------------|
| h=0 (instant) | 0.828 | 0.136 | `/predict/snapshot/current` |
| h=6 (6 hours) | 0.826 | 0.180 | `/predict/snapshot` (default) |
| h=24 (24 hours) | 0.819 | 0.275 | `/predict/snapshot/horizon/24` |

While AUROC remains relatively stable (and dips slightly) as the horizon increases, AUPRC climbs noticeably. This shift is driven by the rising prevalence of positive cases, which reaches ~4.8% at the 24-hour mark. Clinically, this trade-off requires balancing the utility of early warning against these distinct performance profiles.

#### Figure 5.7. Prediction horizon comparison

![Figure 5.7. Prediction horizon comparison](figures/adim_4_5_2026-05-07/horizon_comparison.png)

### 5.3 Deep Learning Models

> **Source:** `adim_5_2026-05-08/rapor.md`, `adim_6_2026-05-09/rapor.md`

Phase 5 and 6 both use the window tensors created in Phase 3. We started off training our recurrent baselines, then in Phase 6 we started training the temporal transformer and evaluated it on the same set of test patients used for the ML models.

#### 5.3.1 Recurrent Models

There are three recurrent models, all with the 24×18 input tensor shape. Each recurrent model has 3 training tiers: quick, standard, and thorough, which correspond to varying the number of epochs and hidden size to balance wall time on CPU. The thorough tier uses **hidden=128** for recurrent models, while the quick and standard tiers use smaller values.

| Model | Summary | Parameter scale |
|-------|---------|-----------------|
| LSTM | 2-layer RNN; thorough hidden **128** | ~10⁵ |
| GRU | 2-layer RNN; thorough hidden **128** | ~10⁵ |
| BiGRU + Attention | Bidirectional + additive attention | ~10⁵ |

#### Figure 5.8. Deep learning model metric comparison

![Figure 5.8. Deep learning model metric comparison](figures/adim_5_2026-05-08/thorough/dl_metric_comparison.png)

#### Figure 5.9. BiGRU attention heatmap (training)

![Figure 5.9. BiGRU attention heatmap (training)](figures/adim_5_2026-05-08/thorough/attention_heatmap_bigru.png)

#### 5.3.2 Temporal Transformer

The transformer reads the same windows with a CLS token and multi-head self attention. The transformer is run alongside the recurrent models via the `/predict/window` endpoint so the demo application can make direct comparisons across different architectures for the same input.

Here is the quick tier as an example: `d_model=128`, 4 attention heads, 2 encoder layers. Running it in `/predict/window` alongside 4 sequence models: The transformer quick tier (~15 epoch run) is competitive with the GRU but trails a bit in AUROC while still being the most sensitive model at Spec=0.85.

#### Figure 5.10. Temporal Transformer training curves

![Figure 5.10. Temporal Transformer training curves](figures/adim_6_2026-05-09/train_curves_transformer.png)

### 5.4 Explainability

> **Source:** `adim_7_2026-05-09/rapor.md`

Explainability artifacts were generated during the offline Phase 7 process and then wired into the API in Phase 9. Tabular models are explained via SHAP and LIME. The sequence models generate the attention heatmap for the last 24 hours.

All SHAP (tabular), LIME (TP / FP / FN examples), and BiGRU and Transformer time attention plots have been generated. The `/predict/snapshot/explain` endpoint is currently implemented and serves SHAP top-5 for XGBoost. Artifact retrieval API is currently restricted to a whitelist of files for safe file access.

#### Figure 5.11. LIME local explanation example

![Figure 5.11. LIME local explanation example](figures/adim_9_2026-05-19/08_lime_local.png)

### 5.5 REST API and Demo Application

The backend loads all trained models on startup, and serves inference, metadata, and artifacts endpoints. The frontend connects to these endpoints through an intermediate server-side proxy, which prevents long-running model inference from directly blocking the browser.

#### 5.5.1 Backend (FastAPI)

API documentation is autogenerated via OpenAPI, and the entire server-side application is covered by automated tests to ensure the demo application is not delivered in a broken state. All relevant model descriptors and preprocessing stats are available to the frontend without it having to directly touch the file system.

Automatically generated Swagger and ReDoc API documentation. `pytest` is used for automated testing, and the test suite has **13** HTTP requests in `verify_pipeline_e2e.py` which verify endpoint health, inference, and artifact metadata. All trained ML and DL models are registered via an inference registry, which loads five ML and four DL models.

#### 5.5.2 Frontend and Runtime Architecture

The demo application features a snapshot input, preset patients, window-based DL inference, and optional explanation views. The proxy layer also handles timeouts and retries to heavy endpoints.

The demo application connects a **Next.js** browser-based frontend to a FastAPI backend through a single entry point. All long-running predictions calls are routed through a Route Handler / server proxy (`frontend/src/lib/backend-proxy.ts`). The production target backend URL is determined through the **`BACKEND_API_URL`** environment variable.

```mermaid
flowchart LR
  Browser[BrowserDemo]
  Next[NextJsAppRouter]
  Proxy[ServerProxy_backendProxy]
  Api[FastAPI_8000]
  Reg[InferenceRegistry]
  Browser --> Next --> Proxy --> Api --> Reg
```

High latency API endpoints (e.g. `/predict/snapshot`, `/predict/snapshot/explain`, `/predict/window`) are allowed a long timeout (e.g. 120 seconds) and retry on connection reset (`ECONNRESET`).

#### Figure 5.12. Demo application flow

![Figure 5.12. Demo application flow](figures/adim_9_2026-05-19/demo_akis_diagrami.png)

Demo deliverables included Reveal.js slide deck, executive summary PDF, and smoke checklist (`backend_smoke_checklist.md`).

### 5.6 Parallel Sensitivity Experiment

> **Source:** `adim_10_2026-05-23/rapor.md`, `IMPLEMENTATION_TRACKER.md` (Phase 10)

Phase 10 is outside of the above pipeline. Phase 10 explores alternative feature sets and alternative class balancing via SMOTE-based oversampling using the same frozen data splits, to serve as a comparison point against literature-standard pre/post-processing rather than as a replacement to Phase 4 results.

`IterativeImputer` for filling in the missing lab values was fit exclusively on the training set and applied on the test set. A different branch (not the main pipeline) explored the use of alternative derivative features (based on Zhao et al. paper) and a 20-column `processed_setAB_v2.csv`. The patient splits (frozen data splits) are reused and copied over. A `train_smote_models.py` script is used to apply SMOTETomek only on the training set and then save the resulting artifacts to a different directory, so that they don't interfere with the results generated via the main pipeline in Phase 4.

**Limitation:** Memory constraints may truncate the number of rows before applying SMOTE. This should be regarded as an sensitivity study / alternate pre-processing, rather than a report which is directly comparable to the results reported in Phase 4.

**Finding:** The test set XGBoost AUROC is **≈ 0.803** and AUPRC is **≈ 0.145**, which is worse than the canonical Phase 4.6 XGBoost test set performance (AUROC **≈ 0.826** and AUPRC **≈ 0.180**, see [§5.2.2](#522-hyperparameter-optimization)). Making this set of v2 + SMOTE artifacts available as a live backend profile for the demo application is listed as future work, see [§7.3](#73-future-work).

---

## 6. Testing and Evaluation

Did the system actually achieve its intended objectives? This chapter addresses that question by presenting automated test results (both unit and end-to-end), model performance metrics evaluated on the held-out test set, and findings from explainability analyses. It is important to clarify that no live hospital trials or clinician surveys were conducted; all evaluation is based on retrospective analysis of the MIMIC-III dataset.

### 6.1 Requirement–Evidence Summary

- **FR-1:** ML test metrics — XGBoost AUROC **0.826**, AUPRC **0.180**, Precision **0.104**, Accuracy **0.845** (Phase 4.6, Spec85)
- **FR-2:** DL test metrics — GRU AUROC **0.841**, AUPRC **0.290**
- **FR-3:** Fixed split — `splits.json` frozen; patient counts match Phase 3
- **FR-4:** SHAP / LIME / Attention — Global order in [§6.6](#66-explainability-xai); BiGRU and Transformer heatmaps
- **FR-5:** pytest + E2E — **28** unit tests; **13** end-to-end calls
- **NFR-1:** Preprocessing design — Scaler fit on train only
- **NFR-2:** Reproducibility — Same manifest for all reported models

### 6.2 Unit and End-to-End Tests

```bash
cd sepsis-son/backend
python -m pytest tests/ -v --override-ini="addopts="
python ../../adim_8_2026-05-10/kod/verify_pipeline_e2e.py
```

### 6.3 Machine Learning Results

> **Source:** `adim_4_2026-05-07/rapor.md`, `adim_4_6_2026-05-20/rapor.md`

| Model | AUROC | AUPRC | Accuracy | Precision | Sens@Spec85 | F1 | Brier | Median Lead (h) |
|-------|-------|-------|----------|-----------|-------------|-----|-------|-----------------|
| Logistic Regression | 0.744 | 0.109 | 0.846 | 0.091 | 0.520 | 0.154 | 0.196 | 33.5 |
| Random Forest | **0.815** | **0.155** | 0.846 | 0.104 | 0.621 | **0.179** | 0.133 | 31.0 |
| **XGBoost** | **0.826** | **0.180** | 0.845 | 0.104 | 0.622 | **0.179** | 0.139 | 30.0 |
| Gradient Boosting | 0.822 | 0.164 | 0.844 | 0.103 | 0.624 | 0.174 | 0.025 | 29.5 |
| Gaussian NB | 0.740 | 0.072 | 0.838 | 0.080 | 0.476 | 0.137 | 0.087 | 23.0 |

Note: XGBoost and Random Forest results are from Phase 4.6 Optuna runs (h=6, test). For Accuracy and Precision, the **Spec≥0.85** threshold (reflecting a clinical sensitivity-focused policy) was used. Accuracy and precision values for Gradient Boosting are approximate due to a mismatch in the stored `.pkl` file versions.

The high accuracy figures (84%) paired with low precision (10%) occur because roughly 97% of the dataset rows are negative. While the model correctly identifies the vast majority of negatives, it still generates a significant number of false alarms among the positive predictions.

#### 6.3.1 Why AUPRC Looks Low

- **Random baseline:** Given a test positive rate of 2.71%, a random classifier would achieve an AUPRC of roughly **0.027**. Our result of **0.180** is approximately **6.7×** higher than that.
- **Task difficulty (h=6):** Early-warning labels are inherently sparser and noisier than immediate sepsis detection; consequently, precision–recall curves for this task tend to remain lower.
- **Reference difference:** The early-detection XGBoost AUPRC of **0.651** in our references is calculated on validation data, using h=0 and a threshold of 0.5; here we report on test data, with h=6 and the Spec85 threshold. Although the metric name is identical, the experimental setups differ.
- **Clinical threshold policy:** The Sens@Spec85 threshold prioritizes sensitivity and accepts low precision (approximately **33,000** false positives versus **6,300** true positives for the XGB test model). AUPRC mathematically penalizes this trade-off on the precision-recall curve.
- **DL comparison:** The GRU model achieved an AUPRC of **0.290**, indicating that temporal windows clearly outperform tabular ML on this specific metric, suggesting the lower ML AUPRC is partly attributable to the limited input scope.

```
AUPRC comparison (XGBoost):
  Random baseline (h=6 test)     ≈ 0.027
  This work ML (test, h=6)       = 0.180  (~6.7× baseline)
  This work DL/GRU (test)        = 0.290
  Reference early-det (val, h=0) = 0.651  (different protocol; not apples-to-apples)
```

#### Figure 6.1. Optuna: baseline vs improved XGB/RF (h=6)

![Figure 6.1. Optuna: baseline vs improved XGB/RF (h=6)](figures/adim_4_6_2026-05-20/baseline_vs_optuna_h6.png)

#### Figure 6.2. ML ROC curves (five models)

![Figure 6.2. ML ROC curves (five models)](figures/adim_4_2026-05-07/roc_5_models.png)

#### Figure 6.3. ML PR curves

![Figure 6.3. ML PR curves](figures/adim_4_2026-05-07/pr_5_models.png)

#### Figure 6.4. ML lead-time distributions

![Figure 6.4. ML lead-time distributions](figures/adim_4_2026-05-07/lead_time_5_models.png)

#### Figure 6.5. ML confusion matrices

![Figure 6.5. ML confusion matrices](figures/adim_4_2026-05-07/confusion_matrix_5_models.png)

#### ML evaluation summary

Sensitivity at Specificity=0.85 (Sens@Spec=0.85) was used as the fixed threshold for reporting. Accuracy and Precision values were derived from the test set using this specific threshold.

### 6.4 Deep Learning Results

| Model | AUROC | AUPRC | Sens@Spec85 | F1 | Median Lead (h) |
|-------|-------|-------|-------------|-----|-----------------|
| **GRU** | **0.841** | **0.290** | 0.663 | 0.271 | 29.0 |
| BiGRU+Attention | 0.829 | 0.283 | 0.637 | 0.265 | 27.0 |
| LSTM | 0.826 | 0.276 | 0.656 | 0.264 | 28.0 |
| Temporal Transformer | 0.813 | 0.263 | 0.683 | 0.227 | 26.0 |

### 6.5 Comparing ML and DL

```
               AUROC    AUPRC    F1      Lead(h)
ML Best        0.826    0.177    0.179   30.0
DL Best        0.841    0.290    0.271   29.0
Difference     +0.015   +0.113  +0.092  -1.0
```

#### Figure 6.6. ROC Curves for ML and DL (combined)

![Figure 6.6. ROC Curves for ML and DL (combined)](figures/adim_6_2026-05-09/roc_overlay_all_families.png)

#### Figure 6.7. Precision-Recall Curves for ML and DL (combined)

![Figure 6.7. Precision-Recall Curves for ML and DL (combined)](figures/adim_6_2026-05-09/pr_overlay_all_families.png)

#### Figure 6.8. Confusion Matrix of the Temporal Transformer

![Figure 6.8. Confusion Matrix of the Temporal Transformer](figures/adim_6_2026-05-09/confusion_matrix_transformer.png)

### 6.6 Explainability (XAI)

> **Ref:** `adim_7_2026-05-09/rapor.md`

**SHAP – Overall feature ranking for XGBoost (entire test set)**

| Rank | Feature | Mean \|SHAP\| | Interpretation |
|------|---------|---------------|----------------|
| 1 | ICULOS | 0.557 | Extended ICU stay correlates with higher risk |
| 2 | HospAdmTime | 0.307 | Hours since hospital admission |
| 3 | Temp | 0.250 | Body temperature, fever/hypothermia range |
| 4 | Creatinine | 0.214 | Renal function marker |
| 5 | WBC | 0.164 | Indicator of infection/inflammation |

#### Figure 6.9. Global SHAP summary for XGBoost

![Figure 6.9. Global SHAP summary for XGBoost](figures/adim_7_2026-05-09/shap_summary_xgboost.png)

**LIME:** Individual predictions for true positives, false positives, and false negatives; threshold set at **0.531** (target specificity ≥ 0.85). HTML versions of the explanations are in the folder `adim_7_2026-05-09/ciktilar/`; an overall local explanation is shown in [Figure 5.11](#figure-511-lime-local-explanation-example).

**Attention – BiGRU:** High attention weights appear in the most recent time steps (hours S24 through S22); summed softmax values equal approximately 1 in the notebook.

#### Figure 6.10. BiGRU time-series attention (last 24 hours)

![Figure 6.10. BiGRU time-series attention (last 24 hours)](figures/adim_7_2026-05-09/attention_heatmap_bigru_24h.png)

**Attention – Temporal Transformer:** Similarly, the attention is concentrated on the most recent time steps; the heat map is based on the CLS token.

#### Figure 6.11. Temporal Transformer time-series attention

![Figure 6.11. Temporal Transformer time-series attention](figures/adim_7_2026-05-09/attention_heatmap_transformer_24h.png)

Note: In an earlier draft the Transformer plot had the BiGRU caption; now each architecture points to its own file.

#### Notes on XAI validation

- RF SHAP on the entire data set was too slow, so it was evaluated on a sample.
- The LR explainer was a distinct masking explainer.
- Backend artifact file paths are whitelisted to stop path traversal.

### 6.7 Additional Analyses

**Threshold selection using bootstrapping**

| Approach | Threshold | F1 | 95% CI |
|----------|-----------|-----|--------|
| Spec=0.85 | 0.531 | 0.176 | [0.162, 0.191] |
| **F1-max** | **0.086** | **0.265** | **[0.253, 0.277]** |
| Youden | 0.181 | 0.248 | [0.236, 0.261] |

**Feature engineering (expanded features and time slope):** AUROC improvements were modest (+0.001 … +0.002), which matches the discussion of missing data in the report.

**Ensemble of DL models (after isotonic calibration)**

| Approach | AUROC | AUPRC | F1 |
|----------|-------|-------|-----|
| Average | 0.841 | 0.285 | 0.265 |
| **Weighted (0.5/0.5)** | **0.842** | **0.287** | **0.268** |
| Rank-based (3 models) | 0.840 | 0.294 | 0.266 |

#### Figure 6.12. Ensemble ROC and PR curves

![Figure 6.12. Ensemble ROC and PR curves](figures/adim_7_5_2026-05-10/ensemble_roc_pr.png)

#### Figure 6.13. Threshold choice in light of clinical cost

![Figure 6.13. Threshold choice in light of clinical cost](figures/adim_7_5_2026-05-10/threshold_clinical_cost.png)

#### Figure 6.14. Summary of advanced analyses

![Figure 6.14. Summary of advanced analyses](figures/adim_7_5_2026-05-10/summary_comparison.png)

---

## 7. Conclusion

This project was aimed at sepsis prediction 24 hours in advance, comparing single-point ("snapshot") and time-window based prediction models, providing model explanations, and developing a working software demo. Our primary targets were all met. The results follow a common trade-off pattern for clinical machine learning where increased sensitivity (true positive rate) means more false alarms at the given specificity threshold.

### 7.1 Goals and Achievements

- **AUROC:** Target ≥ 0.80, Achieved **0.841** (GRU), Status **Met**
- **AUPRC:** Target ≥ 0.15, Achieved **0.290** (GRU), Status **Met**
- **Lead time:** Target ≥ 20 hours, Achieved **~23–34 hours** (depending on model), Status **Met**
- **F1 (Spec = 0.85):** Target ≥ 0.15, Achieved **0.271** (GRU), Status **Met**
- **Explainability:** Target SHAP + LIME, Achieved SHAP + LIME + Attention, Status **Met**
- **REST API:** Target robust service, Achieved **13** endpoints, documented in OpenAPI format, Status **Met**
- **Automation:** Target unit test + E2E tests, Achieved **28** pytest tests + **13** HTTP smoke test cases, Status **Met**

### 7.2 Limitations

- **Retrospective dataset:** The performance metrics are untested in a clinical trial scenario.
- The positive rate is low in the prediction window, so additional clinical calibration is necessary to determine the false alarm rate.
- The additional feature set used in Set B had very little effect.
- The current platform has known issues in multi-threaded deployments on macOS (see deployment notes).

### 7.3 Future Work

**Immediate project-specific enhancements and research from [§5.6](#56-parallel-sensitivity-experiment):**

- Use an improved, v2 model that has the same feature set and imputation parameters used during model training.
- Include an optional v2 endpoint in the REST API and a `--profile` flag for the frontend interface; ensure the current v1.0 features and endpoint remain as default options.
- Re-train the transformer and sequence models if input dimensions change to **N=20** features.

**Additional research areas:**

- Federated learning in clinical settings for multi-institution learning and data privacy.
- Online learning and monitoring of dataset drift during inference.
- Multi-task learning to simultaneously predict sepsis onset, patient mortality, and ICU length of stay.
- Prospective testing in an ICU pilot study with surveys regarding the clinical workflow and time savings.
- Work with clinical staff to decide whether the F1-maximum metric or a more specific false alarm rate is optimal for a clinical trial.

### 7.4 Technical Contribution

1. End-to-end comparative analysis of three different model architectures (tabular, GRU, Transformer) with a focus on clinical interpretability and real-time prediction using an 18-dimensional feature set.
2. Multi-level model explainability using two local methods (SHAP and LIME) and a novel visualization of attention weights in the trained deep learning models.
3. Comprehensive model and feature selection based on sensitivity, specificity, and F1 score thresholds with statistical significance tested using a bootstrap method.
4. Production-like software delivery using a well-structured REST API and interactive frontend for repeatable demonstration to stakeholders.

---

## References

1. Johnson, A. E. W., Pollard, T. J., Shen, L., Lehman, L. H., Feng, M., Ghassemi, M., Moody, B., Szolovits, P., Celi, L. A., & Mark, R. G. (2016). MIMIC-III, a freely accessible critical care database. *Scientific Data*, *3*, 160035. https://doi.org/10.1038/sdata.2016.35

2. Reyna, M. A., Josef, C., Jeter, R., Shashikumar, S., Moody, B., Mark, R. G., Clifford, G. D., & Sharma, A. (2020). Early Prediction of Sepsis From Clinical Data. *Critical Care Medicine*, *48*(2). https://doi.org/10.1097/CCM.0000000000004145

3. Moor, M., Bennett, N., Plečko, D., Horn, M., Rieck, B., Meinshausen, N., Bühlmann, P., & Borgwardt, K. (2023). Predicting sepsis using deep learning across international sites: a retrospective development and validation study. *eClinicalMedicine*, *62*, 102124. https://doi.org/10.1016/j.eclinm.2023.102124

4. Moor, M., Rieck, B., Horn, M., Jutzeler, C. R., & Borgwardt, K. (2021). Early Prediction of Sepsis in the ICU Using Machine Learning: A Systematic Review. *Frontiers in Medicine*, *8*, 607952. https://doi.org/10.3389/fmed.2021.607952

5. Goh, K. H., Wang, L., Yeow, A. Y. K., Poh, H., Li, K., Yeow, J. J. L., & Tan, G. Y. H. (2021). Artificial intelligence in sepsis early prediction and diagnosis using unstructured data in healthcare. *Nature Communications*, *12*, 711. https://doi.org/10.1038/s41467-021-20910-4

6. Zhao, X., Shen, W., & Wang, G. (2021). Early Prediction of Sepsis Based on Machine Learning Algorithm. *Computational Intelligence and Neuroscience*, *2021*, 6522633. https://doi.org/10.1155/2021/6522633

7. Islam, K. R., Prithula, J., Kumar, J., Tan, T. L., & Hossain, E. (2023). Machine Learning-Based Early Prediction of Sepsis Using Electronic Health Records: A Systematic Review. *Journal of Clinical Medicine*, *12*(17), 5658. https://doi.org/10.3390/jcm12175658

8. Yan, M. Y., Gustad, L. T., & Nytrø, Ø. (2022). Sepsis prediction, early detection, and identification using clinical text for machine learning: a systematic review. *Journal of the American Medical Informatics Association*, *29*(3), 559–575. https://doi.org/10.1093/jamia/ocab236

9. Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. In *Advances in Neural Information Processing Systems (NeurIPS)* (Vol. 30). Curran Associates, Inc.

10. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). “Why Should I Trust You?” Explaining the Predictions of Any Classifier. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD)* (pp. 1135–1144). ACM. https://doi.org/10.1145/2939672.2939778

---

## Appendices

### A. Project Directory Structure

```
sepsis-son/
  adim_1_2026-05-07/   Scope and planning
  adim_2_2026-05-07/   Exploratory data analysis (EDA)
  adim_3_2026-05-07/   Preprocessing and feature engineering
  adim_4_2026-05-07/   ML model training and evaluation
  adim_4_5_2026-05-07/ Gaussian NB + hyperparameter calibration
  adim_5_2026-05-08/   DL model training (LSTM, GRU, BiGRU, pre-Transformer)
  adim_6_2026-05-09/   Transformer + ML/DL comparison
  adim_7_2026-05-09/   XAI (SHAP, LIME, Attention)
  adim_7_5_2026-05-10/ Advanced analyses (threshold, features, ensemble)
  adim_8_2026-05-10/   Code finalization + thesis build + pytest/E2E
  adim_9_2026-05-19/   Delivery + presentation (Reveal.js, smoke checklist)
  adim_10_2026-05-23/  Parallel v2 preprocessing + SMOTE sensitivity branch
  backend/             FastAPI REST API
  docs/thesis/         This thesis document and figures
```

### B. API Summary

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Service health check |
| `/predict/snapshot` | POST | Five ML model predictions |
| `/predict/snapshot/explain` | POST | ML + XGBoost SHAP top-5 |
| `/predict/window` | POST | Four DL model predictions |
| `/models/descriptors` | GET | Model metrics |
| `/preprocessing/feature-stats` | GET | Feature statistics |
| `/patients/presets` | GET | Preset patient profiles |
| `/artifacts/shap-summary/{id}` | GET | SHAP global summary (whitelist) |
| `/artifacts/attention/{id}` | GET | Attention heatmap (whitelist) |
| `/artifacts/feature-ranking` | GET | Feature ranking |
| `/artifacts/lime` | GET | LIME summary download |
| `/artifacts/version-comparison` | GET | ML vs DL table |
| `/artifacts/lead-time` | GET | Lead-time analysis |
| `/docs`, `/redoc`, `/openapi.json` | GET | OpenAPI documentation |

### C. Test Package

```bash
cd sepsis-son/backend
python -m pytest tests/ -v --override-ini="addopts="
bash ../adim_8_2026-05-10/kod/lint_check.sh
python ../adim_8_2026-05-10/kod/verify_pipeline_e2e.py
```

### D. Defense Delivery Package (Phase 9)

| File / folder | Description |
|---------------|-------------|
| `adim_9_2026-05-19/ciktilar/sunum.html` | Reveal.js presentation |
| `adim_9_2026-05-19/ciktilar/executive_summary.md` | One-page summary |
| `adim_9_2026-05-19/ciktilar/backend_smoke_checklist.md` | Demo checklist |
| `adim_9_2026-05-19/grafik_diagramlar/sunum_ana_grafikler/` | Defense figures |
| `adim_9_2026-05-19/grafik_diagramlar/demo_akis_diagrami.png` | Demo flow diagram |
| `adim_9_2026-05-19/kod/run_demo_backend.sh` | Safe backend startup (macOS) |

Details: `adim_9_2026-05-19/rapor.md`.

### E. Extra Figure Catalog

Figures not in the main text or alternate plots from **quick / standard / thorough** tiers. For Word/LaTeX export, add directly from `docs/thesis/figures/`.

| File path | Suggested topic |
|-----------|-----------------|
| `figures/adim_1_2026-05-07/gantt_zaman_cizelgesi.png` | Project timeline (Phase 1) |
| `figures/adim_2_2026-05-07/vital_boxplots.png` | Vital sign boxplots (EDA) |
| `figures/adim_2_2026-05-07/lab_boxplots.png` | Lab value boxplots (EDA) |
| `figures/adim_2_2026-05-07/missing_heatmap.png` | Missing value heatmap |
| `figures/adim_2_2026-05-07/length_dist.png` | Patient observation length distribution |
| `figures/adim_3_2026-05-07/dist_before_after_HR.png` | HR before/after preprocessing |
| `figures/adim_3_2026-05-07/dist_before_after_Temp.png` | Temperature before/after preprocessing |
| `figures/adim_3_2026-05-07/dist_before_after_Lactate.png` | Lactate before/after preprocessing |
| `figures/adim_4_2026-05-07/metric_bar_5_models.png` | Five ML model metric bar chart |
| `figures/adim_4_2026-05-07/calibration_5_models.png` | Probability calibration curves |
| `figures/adim_4_5_2026-05-07/technique_impact.png` | h=0 technique impact |
| `figures/adim_4_5_2026-05-07/roc_5_models_h0.png` | h=0 ROC curves |
| `figures/adim_4_5_2026-05-07/pr_5_models_h0.png` | h=0 PR curves |
| `figures/adim_5_2026-05-08/{quick,standard,thorough}/train_curves_*.png` | DL training curves (by tier) |
| `figures/adim_5_2026-05-08/{quick,standard,thorough}/confusion_matrix_*.png` | DL confusion matrices |
| `figures/adim_5_2026-05-08/{quick,standard,thorough}/dl_metric_comparison.png` | DL metric comparison (by tier) |
| `figures/adim_6_2026-05-09/lead_time_per_family.png` | Lead-time by model family |
| `figures/adim_6_2026-05-09/transformer_attention_heatmap.png` | Transformer attention (training) |
| `figures/adim_7_2026-05-09/shap_summary_random_forest.png` | SHAP — Random Forest |
| `figures/adim_7_2026-05-09/shap_summary_logistic_regression.png` | SHAP — Logistic Regression |
| `figures/adim_7_2026-05-09/feature_ranking_global.png` | Global feature ranking |
| `figures/adim_7_5_2026-05-10/threshold_tradeoff.png` | Threshold precision/recall trade-off |
| `figures/adim_7_5_2026-05-10/feature_importance_expanded.png` | Expanded feature importance |
| `figures/adim_7_5_2026-05-10/temporal_slope_impact.png` | Temporal slope feature impact |

*All paths are relative to the `docs/thesis/` root.*
