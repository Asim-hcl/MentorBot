# Ticket2Skill — IT Ticket to Skill Mapping System

A multi-label classification system that maps IT support tickets to required technical skills using a fine-tuned RoBERTa encoder with active learning.

## Project Structure

```
├── main.py                  # CLI entry point (init, bootstrap, al_round, predict)
├── requirements.txt         # Python dependencies
├── data/
│   ├── skill_taxonomy.json  # Hierarchical skill tree
│   ├── processed/           # Parquet files (labeled/unlabeled pools)
│   └── raw/                 # Raw ticket data
├── src/
│   ├── config.py            # All configuration dataclasses
│   ├── train.py             # Training loop
│   ├── predict.py           # Inference / prediction
│   ├── evaluate.py          # Evaluation metrics
│   ├── data/                # Dataset & preprocessing
│   ├── model/               # Encoder, classifier, skill graph
│   └── active_learning/     # AL loop, uncertainty sampling
└── outputs/                 # Saved model checkpoints
```

## Dataset

### Skill Taxonomy

The model predicts skills defined in `data/skill_taxonomy.json` — a hierarchical tree with **5 categories** and **18 leaf skills**:

| Category       | Leaf Skills                                              |
|----------------|----------------------------------------------------------|
| Programming    | python, javascript, java, sql                            |
| Infrastructure | devops_cicd, docker_kubernetes, aws_cloud, linux_sysadmin, networking |
| Data           | machine_learning, data_engineering, database_admin       |
| Web            | react_frontend, nodejs_backend, api_development, microservices |
| Operations     | security, qa_testing                                     |

### Data Format

Training data is stored as Parquet files in `data/processed/`:

- **`labeled_pool.parquet`** — Labeled tickets with columns:
  - `ticket_id` (str): Unique identifier
  - `text` (str): Ticket description
  - One column per leaf skill (0 or 1, multi-hot encoded)

- **`unlabeled_pool.parquet`** — Unlabeled tickets with columns:
  - `ticket_id` (str)
  - `text` (str)


## Installation

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/Mac

pip install -r requirements.txt
```

## Training

### 1. Initialize the Project

Creates the skill taxonomy and empty data pools if they don't exist:

```bash
python main.py init
```

### 2. Bootstrap Training

Train the model on your seed labeled data:

```bash
python run_training.py --epochs 20 --lr 3e-5
```

This will:
- Load `data/processed/labeled_pool.parquet`
- Fine-tune a RoBERTa-base encoder with a multi-label classifier head
- Save the checkpoint to `outputs/bootstrap.pt`

**Training configuration** (in `src/config.py`):
- Encoder: `roberta-base` (first 8 layers frozen)
- Epochs: 10
- Batch size: 16
- Learning rate: 2e-5
- Validation split: 10%

### 3. Active Learning (Optional)

Improve the model iteratively by selecting the most uncertain tickets for expert labeling:

```bash
python main.py al_round
```

Each round:
1. Scores unlabeled tickets for uncertainty
2. Selects the top-B most uncertain tickets → `data/processed/pending_review.json`
3. After you label them and add to `labeled_pool.parquet`, run another round

## Prediction

Predict skills for a single ticket:

```bash
python main.py predict "My VPN keeps disconnecting when I try to access the internal wiki"
```

**Output includes:**
- **Predicted skills** — skills above the decision threshold
- **Uncertainty score** — how confused the model is (high = low confidence)
- **Leaf skill scores** — probability per skill
- **Propagated scores** — scores rolled up to parent categories via the skill graph

### Example Output

```
=== Prediction ===
Uncertainty: 0.2314 (OK)

Predicted skills: ['networking', 'linux_sysadmin']

Leaf skill scores:
  networking                     0.874 █████████████████
  linux_sysadmin                 0.712 ██████████████
  security                       0.234 ████
  ...

Propagated scores (top-10):
  Infrastructure                 0.891
  networking                     0.874
  linux_sysadmin                 0.712
  ...
```

## Configuration

All settings are in `src/config.py`. Key parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `encoder.model_name` | `roberta-base` | Pretrained transformer model |
| `encoder.max_seq_length` | 256 | Max token length |
| `encoder.freeze_layers` | 8 | Frozen transformer layers |
| `training.epochs` | 10 | Training epochs |
| `training.batch_size` | 16 | Batch size |
| `training.learning_rate` | 2e-5 | Learning rate |
| `active_learning.batch_size_B` | 50 | Tickets per AL round |
| `graph.alpha` | 0.3 | Score propagation weight |
