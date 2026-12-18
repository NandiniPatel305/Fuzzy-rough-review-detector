# Fuzzy-Rough Product Review Classifier

An interpretable Streamlit application that combines fuzzy review signals with rough-set class evidence. Its primary dataset is `data/fake_reviews.csv`, downloaded from [Hugging Face: debojit01/fake-review-dataset](https://huggingface.co/datasets/debojit01/fake-review-dataset). The existing Amazon TXT file and `reviews.csv` remain available as separate data files; neither is mixed into training or evaluation of the primary dataset.

> **Scope:** The supplied labels distinguish computer-generated (CG) reviews from original human-authored (OR/REAL) reviews. This is an authorship-class task. It does not establish whether a review is paid, deceptive, or otherwise fraudulent.

## Dataset

The CSV has 40,432 source records and the columns `category`, `rating`, `label`, and `text_`. The loader uses the actual `text_` body, not the category/title metadata. The user-provided dataset documentation defines CG as computer-generated and OR/REAL as original human-authored.

| Source label | Meaning | Internal rough-set target |
|---|---|---|
| `CG` | Computer-generated review | `Fake` |
| `OR` or `REAL` | Original human-authored review | `Genuine` |

Original label values are retained as `original_label`; normalized target labels are kept separately in `review_label`. Twelve exact duplicate rows are removed, leaving 40,420 records: 20,205 CG and 20,215 OR. There are no missing fields or empty review texts in the supplied cleaned file. The data has five rating values and ten product categories. It contains no verified-purchase field; that feature is treated as unavailable, not as evidence of an unverified purchase. Invalid/missing ratings, if present in another copy, are replaced with neutral rating 3 and reported in dataset information.

## Application and model flow

`app.py` loads and caches the primary CSV, and the same cleaned dataset feeds training, dashboard analysis, and model evaluation:

1. `src/dataset.py` validates columns, removes exact duplicate records, preserves source labels, maps CG to `Fake` and OR/REAL to `Genuine`, and normalizes rating/category/text fields.
2. `src/feature_engineering.py` extracts review length, word count, punctuation, uppercase ratio, promotional keyword count/rate, repeated-word/phrase ratios, specificity, sentiment estimate, rating-text mismatch, and purchase-verification availability. The class label is never a feature.
3. `src/fuzzy_logic.py` applies the existing interpretable fuzzy membership functions and rules to produce a 0–100 suspicion score.
4. `src/rough_set.py` discretizes four feature conditions and builds equivalence classes, lower/upper approximations, and rough class membership from training labels only.
5. `src/hybrid_model.py` combines fuzzy score and rough-set membership. Predictions are displayed as likely original, uncertain, or likely computer-generated when this dataset is active.

The decision thresholds are fixed at 35 and 65 for evaluation; they are not selected from the held-out test data. Dashboard predictions over all records are exploratory in-sample outputs and are not evaluation metrics.

## Evaluation

The Model Evaluation page runs a deterministic, grouped-stratified 80/20 holdout (`seed=42`) and grouped 5-fold cross-validation on the labeled primary dataset. Exact normalized duplicate review text stays in one partition. Each rough-set table is fit only on its training partition. The held-out labels are used only to score predictions. Accuracy, per-class precision/recall/F1, macro and weighted averages, confusion matrix, classification report, test size, and cross-validation mean ± standard deviation are computed at runtime.

Suspicious predictions are counted as incorrect for exact binary class metrics. The displayed classes mean `Fake` = CG/computer-generated and `Genuine` = OR/REAL/original human-authored; they do not mean fraudulent versus truthful. The actual held-out and cross-validation scores are displayed in the dashboard and are not hardcoded. Results measure performance on this dataset's labels, not general performance on unseen marketplaces or all forms of manipulation.

## Dashboard

- **Dashboard Overview:** source, loaded/removed record counts, original and mapped label distributions, category/rating counts, and prediction/fuzzy-score charts.
- **Review Explorer:** review text, source and mapped labels, prediction, extracted features, fuzzy score, rough-set result, category/rating/class filters, and suspicion-score range.
- **Analyze a Review:** custom text/rating analysis through the same feature and fuzzy-rough model; unavailable metadata is not inferred.
- **Methodology:** label definitions and the implemented fuzzy, rough-set, and hybrid steps.
- **Model Evaluation:** held-out metrics, classification report, confusion matrix, and cross-validation results from `fake_reviews.csv`.

The dashboard caches loading, fitted models, analysis, and evaluation results to avoid repeating costly work on every Streamlit rerun. The UI theme, layout, navigation, and synthetic-demo button remain in place. `data/amazon_reviews.txt` and `data/reviews.csv` are not modified or mixed into the primary data.

## Installation and running (Windows PowerShell)

From the project directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest
python -m streamlit run app.py
```

Or use the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The project uses Python, Streamlit, Pandas, NumPy, Plotly, and pytest. No GPU or deep-learning packages are required. The source layout is unchanged: dashboard in `app.py`, data utilities and model components in `src/`, datasets in `data/`, and tests in `tests/`.
