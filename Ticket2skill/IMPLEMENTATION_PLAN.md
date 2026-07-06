# Ticket-to-Skill Mapping System — Implementation Plan

## 1. System Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                     INFERENCE PIPELINE                       │
│                                                             │
│  Raw Ticket Text                                            │
│       │                                                     │
│       ▼                                                     │
│  ┌──────────────┐   ┌───────────────────┐   ┌───────────┐  │
│  │  Preprocessor │──▶│ Encoder (BERT/    │──▶│ Multi-Label│  │
│  │  (clean,      │   │ RoBERTa)          │   │ Classifier │  │
│  │  tokenize)    │   │ z = Encoder(T)    │   │ (sigmoid)  │  │
│  └──────────────┘   └───────────────────┘   └─────┬──────┘  │
│                                                    │         │
│                           ┌────────────────────────┤         │
│                           ▼                        ▼         │
│                    ┌─────────────┐        ┌──────────────┐   │
│                    │ Uncertainty │        │ Skill Probs  │   │
│                    │ Score       │        │ [p1..pN]     │   │
│                    └─────────────┘        └──────┬───────┘   │
│                                                  │           │
│                                                  ▼           │
│                                          ┌──────────────┐    │
│                                          │ Graph Upward │    │
│                                          │ Propagation  │    │
│                                          └──────────────┘    │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                   ACTIVE LEARNING LOOP                       │
│                                                             │
│  Unlabeled Pool ──▶ Uncertainty Ranking ──▶ Top-B Selection │
│       ▲                                          │          │
│       │                                          ▼          │
│  Remove from U ◀── Expert Labels ◀── Human Review Queue    │
│       │                                                     │
│       ▼                                                     │
│  Append to L ──▶ Retrain Classifier ──▶ Update Graph Edges │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Implementation Phases

### Phase 1: Data & Skill Taxonomy Setup

| Task | Detail |
|------|--------|
| Define Skill Taxonomy | Build the hierarchical skill graph (tree/DAG). Each node = a skill. Define parent-child edges. Example: `Networking > DNS > DNS_Misconfiguration`. |
| Collect / Generate Dataset | See Section 5 below. |
| Seed Labeling | Manually label 500–1000 tickets with multi-label skill tags. This is dataset **L**. |
| Schema Design | Define data schema: `{ticket_id, text, [skill_labels], split, uncertainty_score}`. |

### Phase 2: Encoder & Baseline Classifier

| Task | Detail |
|------|--------|
| Encoder Selection | Use `bert-base-uncased` or `roberta-base` from HuggingFace. Fine-tune the last 2–4 layers. |
| Embedding Layer | Take the `[CLS]` token output as embedding `z` (768-dim). |
| Classifier Head | Linear layer → sigmoid activation per skill. Output: `[p1, p2, ..., pN]` where N = total skills. |
| Loss Function | `BCEWithLogitsLoss` (binary cross-entropy per label). Optionally use `pos_weight` to handle class imbalance. |
| Bootstrapping Train | Train on seed dataset L. Use stratified multi-label split (80/10/10). |
| Metrics | micro-F1, macro-F1, Hamming loss, label-wise precision/recall. |

### Phase 3: Active Learning Loop

| Task | Detail |
|------|--------|
| Uncertainty Computation | For each unlabeled ticket, compute average binary entropy across all N skills: `Uncertainty(z) = (1/N) * sum(H(yi))` where `H(p) = -p*log2(p) - (1-p)*log2(1-p)`. |
| Batch Selection | Sort unlabeled pool by uncertainty descending. Pick top **B** (e.g., B=50 per round). |
| Annotation Interface | Build a lightweight labeling UI (Streamlit or Label Studio) where the expert sees the ticket text + model's predicted skills + confidence scores. Expert confirms/corrects. |
| Retraining Loop | After each annotation round: merge verified B into L, remove from U, retrain classifier (warm-start from previous weights). |
| Stopping Criteria | Stop when: (a) macro-F1 on held-out set plateaus, or (b) average uncertainty of top-B drops below threshold, or (c) annotation budget exhausted. |

### Phase 4: Skill Graph Propagation

| Task | Detail |
|------|--------|
| Build Skill Graph | Represent skills as a DAG using `networkx`. Nodes = skills, edges = parent-child. |
| Upward Propagation | After classifier produces leaf-level probabilities, propagate upward: `parent_score += alpha * child_score`. Alpha is a hyperparameter (start with 0.3–0.5). |
| Normalization | Clip propagated scores to [0, 1]. Optionally apply `min(1.0, parent_score)`. |
| Confusion Flag | Output a scalar confusion metric per ticket: the `Uncertainty(z)` score itself. Threshold it (e.g., > 0.6 = "confused") to flag tickets needing human review. |

### Phase 5: Evaluation & Deployment

| Task | Detail |
|------|--------|
| End-to-End Eval | Evaluate on a held-out test set with graph-propagated scores. |
| Threshold Tuning | Per-skill threshold optimization (don't just use 0.5). Use precision-recall curves per label. |
| API Wrapping | FastAPI endpoint: `POST /predict` → `{ticket_text}` → `{skill_scores[], uncertainty}`. |
| Monitoring | Log predictions, flag high-uncertainty tickets, track label distribution drift. |

---

## 3. Tech Stack

| Component | Tool |
|-----------|------|
| Language | Python 3.10+ |
| Encoder | HuggingFace Transformers (`roberta-base` recommended) |
| Training | PyTorch + HuggingFace Trainer or PyTorch Lightning |
| Skill Graph | NetworkX |
| Active Learning | Custom loop (or modAL / libact for scaffolding) |
| Annotation UI | Label Studio or Streamlit app |
| Experiment Tracking | Weights & Biases or MLflow |
| Serving | FastAPI + Uvicorn |
| Data Storage | Parquet files or SQLite for labeled/unlabeled pools |

---

## 4. Key Hyperparameters

| Parameter | Starting Value | Notes |
|-----------|---------------|-------|
| Encoder | `roberta-base` | Switch to `roberta-large` if GPU budget allows |
| Learning Rate | 2e-5 | Use linear warmup + decay |
| Batch Size | 16–32 | Depends on GPU memory |
| Max Seq Length | 256 | Increase to 512 for verbose tickets |
| AL Batch Size (B) | 50 | Tickets per active learning round |
| Alpha (propagation) | 0.3 | Tune on validation set |
| Uncertainty Threshold | 0.6 | Above = "model confused" |
| Pos Weight | class-frequency-based | `num_neg / num_pos` per label |

---

## 5. Dataset Strategy

### Option A: Use Public Datasets (Recommended Starting Point)

These datasets give you real ticket text. You'll need to **add skill labels** yourself (or map existing category labels to your skill taxonomy).

| Dataset | Source | Size | Labels | Notes |
|---------|--------|------|--------|-------|
| IT Service Ticket Classification | [Kaggle](https://www.kaggle.com/datasets/adisongoh/it-service-ticket-classification-dataset) | ~33k | Single-category | Good text variety; remap categories to skills |
| Customer Support Ticket Dataset | [Kaggle](https://www.kaggle.com/datasets/suraj520/customer-support-ticket-dataset) | ~8.5k | Category + priority | Structured; add skill labels manually |
| Multilingual Customer Support Tickets | [Kaggle](https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets) | Varies | Department, type, priority | Rich metadata; English subset usable |
| ITSM Ticket Classification (Endava/Microsoft) | [GitHub](https://github.com/pourabkarchaudhuri/itsm-ticket-classification) | ~50k | 13 categories | Largest; good for pretraining encoder |
| ticket_classification_IT_EN | [HuggingFace](https://huggingface.co/datasets/Noise144/ticket_classification_IT_EN) | Varies | Classification labels | Directly loadable via `datasets` library |
| Automatic Ticket Classification | [Kaggle](https://www.kaggle.com/datasets/venkatasubramanian/automatic-ticket-classification) | Varies | Topic labels | Financial domain tickets |

**Workflow with public data:**
1. Download 2–3 datasets above.
2. Unify schema: `{ticket_id, text, original_category}`.
3. Define your skill taxonomy (20–50 skills in a hierarchy).
4. Map `original_category` → skill labels where obvious.
5. Use the unmapped tickets as your initial unlabeled pool U.
6. Manually label 500–1000 as seed set L.
7. Run the active learning loop to grow L efficiently.

### Option B: Generate Synthetic Data

If public data doesn't match your domain, generate synthetic tickets using an LLM.

**Generation Pipeline:**
1. Define your skill taxonomy with descriptions.
2. For each skill (or skill combination), prompt an LLM:
   ```
   Generate a realistic IT support ticket that requires the following skills
   to resolve: {skill_list}. Include a subject line and body.
   Vary the tone (frustrated, neutral, technical).
   ```
3. Generate ~200 tickets per skill combination.
4. Have 1–2 humans spot-check 10% for quality.
5. Use these as your seed set L.

**Pros:** Perfect label coverage, controlled distribution.
**Cons:** May not capture real-world noise/ambiguity. Mitigate by mixing with real unlabeled tickets in the AL loop.

### Option C: Hybrid (Recommended)

1. Use **public datasets** for the unlabeled pool U (real text distribution).
2. Use **synthetic generation** for the initial seed set L (controlled label coverage).
3. Let **active learning** bridge the gap — the model learns from real text while the expert provides clean labels.

---

## 6. Skill Taxonomy Example

```
Skills (example hierarchy):
├── Networking
│   ├── DNS_Resolution
│   ├── Firewall_Configuration
│   ├── VPN_Setup
│   └── Network_Connectivity
├── Software
│   ├── Installation
│   ├── Patch_Management
│   ├── License_Management
│   └── Compatibility_Issue
├── Hardware
│   ├── Printer_Support
│   ├── Disk_Failure
│   └── Peripheral_Setup
├── Security
│   ├── Password_Reset
│   ├── Access_Control
│   ├── Malware_Remediation
│   └── Encryption
├── Database
│   ├── Query_Optimization
│   ├── Backup_Recovery
│   └── Schema_Migration
└── Cloud
    ├── AWS_Services
    ├── Azure_Administration
    └── Container_Orchestration
```

---

## 7. File/Folder Structure

```
Ticket2skill/
├── IMPLEMENTATION_PLAN.md        # This file
├── data/
│   ├── raw/                      # Downloaded public datasets
│   ├── processed/                # Unified schema, train/val/test splits
│   ├── skill_taxonomy.json       # Skill hierarchy (DAG definition)
│   └── labeled_pool.parquet      # Growing labeled set L
├── src/
│   ├── config.py                 # Hyperparameters, paths
│   ├── data/
│   │   ├── preprocess.py         # Text cleaning, tokenization
│   │   ├── dataset.py            # PyTorch Dataset class
│   │   └── synthetic_gen.py      # LLM-based ticket generation
│   ├── model/
│   │   ├── encoder.py            # Transformer encoder wrapper
│   │   ├── classifier.py         # Multi-label classifier head
│   │   └── skill_graph.py        # NetworkX graph + propagation
│   ├── active_learning/
│   │   ├── uncertainty.py        # Entropy computation
│   │   ├── batch_selector.py     # Top-B selection
│   │   └── loop.py               # Full AL loop orchestration
│   ├── train.py                  # Training script
│   ├── evaluate.py               # Evaluation metrics
│   └── predict.py                # Inference with graph propagation
├── app/
│   ├── api.py                    # FastAPI serving endpoint
│   └── labeling_ui.py            # Streamlit annotation interface
├── notebooks/
│   ├── 01_eda.ipynb              # Exploratory data analysis
│   ├── 02_baseline.ipynb         # Baseline model experiments
│   └── 03_al_analysis.ipynb      # Active learning curve analysis
├── tests/
│   └── test_pipeline.py
├── requirements.txt
└── README.md
```

---

## 8. Risk & Mitigation

| Risk | Mitigation |
|------|-----------|
| Cold-start (too few labels) | Synthetic seed + aggressive AL in early rounds |
| Label imbalance (rare skills) | `pos_weight` in loss, oversampling rare combos in synthetic gen |
| Skill taxonomy changes | Store taxonomy as JSON config; re-map labels, don't retrain from scratch |
| Encoder too slow for inference | Distill to `distilroberta-base` or use ONNX export |
| Expert bottleneck in AL loop | Cap B at 50/round, show model predictions to speed review |
| Graph propagation inflates scores | Tune alpha conservatively; validate with human judgment |

---

## 9. Success Metrics

| Metric | Target |
|--------|--------|
| Micro-F1 (after 5 AL rounds) | > 0.75 |
| Macro-F1 (after 5 AL rounds) | > 0.65 |
| Hamming Loss | < 0.10 |
| Avg uncertainty on test set | < 0.40 |
| Labels needed vs. full labeling | < 30% (AL efficiency) |
