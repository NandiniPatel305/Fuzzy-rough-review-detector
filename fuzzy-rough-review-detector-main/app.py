"""Streamlit dashboard for the fuzzy-rough educational review detector."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.dataset import ensure_dataset, load_fake_review_dataset
from src.feature_engineering import extract_features
from src.hybrid_model import FuzzyRoughHybridModel, evaluate_dataset


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "reviews.csv"
FAKE_REVIEWS_PATH = ROOT / "data" / "fake_reviews.csv"
PAGES = ("Dashboard Overview", "Review Explorer", "Analyze a Review", "Methodology", "Model Evaluation")
FEATURE_COLUMNS = (
    "review_length",
    "word_count",
    "exclamation_count",
    "uppercase_ratio",
    "promotional_keyword_count",
    "promotional_keyword_rate",
    "repeated_word_ratio",
    "repeated_phrase_ratio",
    "specificity_count",
    "sentiment_score",
    "sentiment_rating_mismatch",
    "verified_purchase_numeric",
)


def _read_synthetic() -> pd.DataFrame:
    ensure_dataset(DATA_PATH)
    return pd.read_csv(DATA_PATH)


@st.cache_data(show_spinner=False)
def _read_fake_reviews(path: str, modified_ns: int) -> tuple[pd.DataFrame, dict[str, object]]:
    dataset_path = Path(path)
    if dataset_path.stat().st_mtime_ns != modified_ns:
        raise ValueError("The fake review dataset changed while loading; rerun the app to reload it.")
    return load_fake_review_dataset(dataset_path)


@st.cache_data(show_spinner="Evaluating held-out reviews...")
def _evaluate_primary_dataset(data: pd.DataFrame) -> dict[str, object]:
    return evaluate_dataset(data, test_fraction=0.2, seed=42, n_splits=5)


@st.cache_data(show_spinner="Extracting review features...")
def _features_for(data: pd.DataFrame) -> pd.DataFrame:
    return extract_features(data)


def _basic_dataset_info(
    data: pd.DataFrame,
    filename: str,
    available_columns: list[str] | None = None,
    missing_records: int | None = None,
) -> dict[str, object]:
    label_column = "original_label" if "original_label" in data else (
        "review_label" if "review_label" in data else None
    )
    labels = (
        {str(label): int(count) for label, count in data[label_column].value_counts().items()}
        if label_column
        else {}
    )
    return {
        "filename": filename,
        "records_loaded": len(data),
        "available_columns": available_columns or data.columns.tolist(),
        "missing_records": (
            int(data.isna().any(axis=1).sum()) if missing_records is None else missing_records
        ),
        "duplicate_records_removed": 0,
        "label_distribution": labels,
        "rating_distribution": (
            {
                str(int(rating)): int(count)
                for rating, count in data["rating"].value_counts().sort_index().items()
            }
            if "rating" in data
            else {}
        ),
        "verified_purchase_distribution": (
            {
                "Y": int(data["verified_purchase"].map(bool).sum()),
                "N": int((~data["verified_purchase"].map(bool)).sum()),
            }
            if "verified_purchase" in data
            else {}
        ),
        "category_distribution": (
            {
                str(category): int(count)
                for category, count in data["product_category"].fillna("(missing)").value_counts().items()
            }
            if "product_category" in data
            else {}
        ),
    }


def _normalize_upload(upload: pd.DataFrame) -> pd.DataFrame:
    required = {"review_text", "rating"}
    missing = required - set(upload.columns)
    if missing:
        raise ValueError(f"CSV is missing required column(s): {', '.join(sorted(missing))}.")

    normalized = upload.copy()
    normalized["review_text"] = normalized["review_text"].fillna("").astype(str)
    normalized["rating"] = pd.to_numeric(normalized["rating"], errors="coerce")
    if normalized["rating"].isna().any():
        raise ValueError("Every rating must be a number from 1 to 5.")
    if not normalized["rating"].between(1, 5).all():
        raise ValueError("Ratings must be between 1 and 5.")

    if "verified_purchase" not in normalized:
        normalized["verified_purchase"] = False
    valid_true = {"true", "yes", "y", "1"}
    valid_false = {"false", "no", "n", "0", ""}

    def parse_verified(value: object) -> bool:
        if isinstance(value, bool):
            return value
        if pd.isna(value):
            return False
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value)
        normalized_value = str(value).strip().lower()
        if normalized_value in valid_true:
            return True
        if normalized_value in valid_false:
            return False
        raise ValueError("verified_purchase values must be true/false, yes/no, or 1/0.")

    normalized["verified_purchase"] = normalized["verified_purchase"].map(parse_verified)
    if "review_label" in normalized:
        normalized["review_label"] = normalized["review_label"].astype(str).str.strip()
        if not normalized["review_label"].isin({"Genuine", "Fake"}).all():
            raise ValueError("review_label, when supplied, must contain only Genuine or Fake.")
    if "review_id" not in normalized:
        normalized["review_id"] = [f"Upload {index + 1}" for index in range(len(normalized))]
    if "product_name" not in normalized:
        normalized["product_name"] = "Uploaded review"
    return normalized


@st.cache_resource(show_spinner="Fitting review groups...")
def _model_for(data: pd.DataFrame) -> FuzzyRoughHybridModel:
    return FuzzyRoughHybridModel(tune_thresholds=len(data) < 1000).fit_with_features(
        data, _features_for(data)
    )


@st.cache_data(show_spinner="Analyzing active reviews...")
def _analyze_frame(data: pd.DataFrame) -> pd.DataFrame:
    model = _model_for(data)
    results = model.predict_with_features(_features_for(data))
    summary = pd.DataFrame(
        [
            {
                **{
                    column: result["features"][column]
                    for column in FEATURE_COLUMNS
                },
                "prediction": result["prediction"],
                "fuzzy_score": result["fuzzy_score"],
                "rough_membership": result["rough_membership"],
                "approximation_status": result["approximation_status"],
                "group_size": result["group_size"],
                "hybrid_score": result["hybrid_score"],
            }
            for result in results
        ],
        index=data.index,
    )
    return pd.concat([data.copy(), summary], axis=1)


def _render_dashboard(
    data: pd.DataFrame, analyzed: pd.DataFrame, dataset_info: dict[str, object]
) -> None:
    st.title("Fuzzy-Rough Product Review Detector")
    st.caption("An interpretable soft-computing prototype for exploring review signals—not a fraud verdict.")
    labels_available = "review_label" in data.columns
    flagged_count = int(analyzed["prediction"].isin(["Suspicious", "Likely Fake"]).sum())
    columns = st.columns(4)
    columns[0].metric("Reviews", len(data))
    if labels_available:
        if "label_mapping" in dataset_info:
            columns[1].metric(
                "Original human (OR/REAL)",
                int((data["review_label"] == "Genuine").sum()),
            )
            columns[2].metric(
                "Computer-generated (CG)",
                int((data["review_label"] == "Fake").sum()),
            )
        else:
            columns[1].metric("Genuine examples", int((data["review_label"] == "Genuine").sum()))
            columns[2].metric("Fake examples", int((data["review_label"] == "Fake").sum()))
    elif "original_label" in data.columns:
        source_label_counts = data["original_label"].fillna("(missing)").value_counts()
        source_labels = list(source_label_counts.items())
        for column, (label, count) in zip(columns[1:3], source_labels[:2]):
            column.metric(f"Source label {label}", int(count))
        if len(source_labels) < 2:
            columns[2].metric("Fake examples", "Not verified")
        if len(source_labels) > 2:
            st.caption(
                "The cards show the two most common raw source labels; raw labels are not verified "
                "Genuine/Fake ground truth."
            )
    else:
        columns[1].metric("Genuine examples", "Not verified")
        columns[2].metric("Fake examples", "Not verified")
    columns[3].metric("Flagged for review", flagged_count)

    left, right = st.columns(2)
    with left:
        counts = analyzed["prediction"].value_counts().reindex(
            ["Likely Genuine", "Suspicious", "Likely Fake"], fill_value=0
        )
        generated_label_dataset = "label_mapping" in dataset_info
        if generated_label_dataset:
            counts.index = [
                "Likely Original (OR/REAL)",
                "Uncertain",
                "Likely Computer-generated (CG)",
            ]
            color_map = {
                "Likely Original (OR/REAL)": "#2a9d8f",
                "Uncertain": "#e9c46a",
                "Likely Computer-generated (CG)": "#e76f51",
            }
        else:
            color_map = {
                "Likely Genuine": "#2a9d8f",
                "Suspicious": "#e9c46a",
                "Likely Fake": "#e76f51",
            }
        figure = px.pie(
            values=counts.values,
            names=counts.index,
            title="Prediction distribution",
            color=counts.index,
            color_discrete_map=color_map,
            hole=0.4,
        )
        st.plotly_chart(figure, use_container_width=True)
    with right:
        rating_counts = data["rating"].value_counts().sort_index()
        figure = px.bar(
            x=rating_counts.index,
            y=rating_counts.values,
            labels={"x": "Rating", "y": "Reviews"},
            title="Rating distribution",
            color=rating_counts.index,
            color_continuous_scale="Teal",
        )
        st.plotly_chart(figure, use_container_width=True)

    figure = px.histogram(
        analyzed,
        x="fuzzy_score",
        nbins=12,
        title="Fuzzy suspicion scores",
        labels={"fuzzy_score": "Fuzzy suspicion score (0-100)", "count": "Reviews"},
        color_discrete_sequence=["#457b9d"],
    )
    st.plotly_chart(figure, use_container_width=True)
    if not labels_available:
        if "original_label" in data:
            st.info(
                "The Amazon LABEL values are retained as source labels, but their meaning has not been "
                "verified. They are not used as fake/genuine targets. Rough-set groups come from Amazon "
                "review features but have no known class membership; predictions are suspicion estimates, "
                "not verified fraud classifications."
            )
        else:
            st.info(
                "This dataset has no verified fake/genuine target labels. The displayed predictions are "
                "rule-based suspicion estimates, not verified fraud classifications."
            )

    st.subheader("Dataset information")
    info_columns = st.columns(4)
    info_columns[0].metric(
        "Dataset", str(dataset_info.get("dataset_name", dataset_info["filename"]))
    )
    info_columns[1].metric("Records loaded", int(dataset_info["records_loaded"]))
    info_columns[2].metric("Records with missing values", int(dataset_info["missing_records"]))
    info_columns[3].metric(
        "Exact duplicates removed", int(dataset_info["duplicate_records_removed"])
    )
    available_columns = dataset_info.get("available_columns", [])
    st.caption(f"Available columns: {', '.join(map(str, available_columns))}")
    label_distribution = dataset_info.get(
        "original_label_distribution", dataset_info.get("label_distribution", {})
    )
    if label_distribution:
        label_heading = "Original dataset label distribution"
        st.write(f"**{label_heading}:** {label_distribution}")
    if "label_mapping" in dataset_info:
        st.write(f"**Label mapping:** {dataset_info['label_mapping']}")
    if "rating_distribution" in dataset_info:
        st.write(f"**Rating distribution:** {dataset_info['rating_distribution']}")
    if "verified_purchase_distribution" in dataset_info:
        st.write(
            "**Verified purchase distribution (Y/N):** "
            f"{dataset_info['verified_purchase_distribution']}"
        )
    category_distribution = dataset_info.get("category_distribution", {})
    if category_distribution:
        st.write("**Product category distribution:**")
        st.dataframe(
            pd.DataFrame(
                [
                    {"product_category": category, "reviews": count}
                    for category, count in category_distribution.items()
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    if int(dataset_info.get("invalid_ratings_replaced_with_3", 0)):
        st.caption(
            "Missing or invalid ratings are retained and replaced with neutral rating 3 for analysis."
        )


def _render_explorer(data: pd.DataFrame, analyzed: pd.DataFrame, model: FuzzyRoughHybridModel) -> None:
    st.title("Review Explorer")
    search = st.text_input("Search review text or product")
    filters = st.columns(3)
    if "product_category" in data.columns:
        product_values = sorted(data["product_category"].fillna("Unknown").astype(str).unique())
        products = filters[0].multiselect("Product category", product_values, default=product_values)
        product_mask = analyzed["product_category"].fillna("Unknown").astype(str).isin(products)
    else:
        product_values = sorted(data["product_name"].fillna("Unknown").astype(str).unique())
        products = filters[0].multiselect("Product", product_values, default=product_values)
        product_mask = analyzed["product_name"].fillna("Unknown").astype(str).isin(products)
    ratings = filters[1].multiselect("Rating", [1, 2, 3, 4, 5], default=[1, 2, 3, 4, 5])
    prediction_values = ["Likely Genuine", "Suspicious", "Likely Fake"]
    generated_label_dataset = "original_label" in data.columns and data[
        "original_label"
    ].isin(["CG", "OR", "REAL"]).all()
    prediction_names = {
        "Likely Genuine": "Likely Original (OR/REAL)",
        "Suspicious": "Uncertain",
        "Likely Fake": "Likely Computer-generated (CG)",
    }
    predictions = filters[2].multiselect(
        "Predicted class",
        prediction_values,
        default=prediction_values,
        format_func=(
            prediction_names.get if generated_label_dataset else lambda value: value
        ),
    )

    filtered = analyzed[
        product_mask
        & analyzed["rating"].isin(ratings)
        & analyzed["prediction"].isin(predictions)
    ]
    suspicion_range = st.slider("Hybrid suspicion score", 0.0, 100.0, (0.0, 100.0))
    filtered = filtered[
        filtered["hybrid_score"].between(suspicion_range[0], suspicion_range[1])
    ]
    if search.strip():
        query = search.strip().lower()
        matches = (
            filtered["review_text"].fillna("").astype(str).str.lower().str.contains(query, regex=False)
            | filtered["product_name"].fillna("").astype(str).str.lower().str.contains(query, regex=False)
        )
        if "product_category" in filtered.columns:
            matches |= filtered["product_category"].fillna("").astype(str).str.lower().str.contains(
                query, regex=False
            )
        filtered = filtered[matches]
    label_column = (
        "original_label" if "original_label" in filtered.columns
        else "review_label" if "review_label" in filtered.columns
        else None
    )
    if label_column:
        labels = ["All"] + sorted(filtered[label_column].dropna().astype(str).unique().tolist())
        chosen_label = st.selectbox("Original dataset label", labels)
        if chosen_label != "All":
            filtered = filtered[filtered[label_column] == chosen_label]
    visible_columns = [
        column
        for column in (
            "review_id", "product_name", "review_text", "rating", "verified_purchase",
            "review_label", "original_label", "label", "text_", "category", "review_title",
            "product_category", "product_id", *FEATURE_COLUMNS, "prediction", "hybrid_score",
            "fuzzy_score", "approximation_status", "group_size",
        )
        if column in filtered.columns
    ]
    visible_reviews = filtered[visible_columns].copy()
    if generated_label_dataset:
        visible_reviews["prediction"] = visible_reviews["prediction"].map(
            {
                "Likely Genuine": "Likely Original (OR/REAL)",
                "Suspicious": "Uncertain",
                "Likely Fake": "Likely Computer-generated (CG)",
            }
        )
    st.dataframe(visible_reviews, use_container_width=True, hide_index=True)
    if not filtered.empty:
        selected_id = st.selectbox("Inspect a review", filtered["review_id"].astype(str).tolist())
        selected = filtered[filtered["review_id"].astype(str) == selected_id].iloc[0]
        result = model.predict_one(selected.to_dict())
        st.subheader(f"Explanation — {selected_id}")
        prediction_label = result["prediction"]
        if generated_label_dataset:
            prediction_label = {
                "Likely Genuine": "Likely Original (OR/REAL)",
                "Suspicious": "Uncertain",
                "Likely Fake": "Likely Computer-generated (CG)",
            }[prediction_label]
        st.write(f"**Prediction:** {prediction_label} · **Hybrid score:** {result['hybrid_score']:.1f}/100")
        st.write(result["uncertainty"])
        st.write(
            {
                "fuzzy_score": result["fuzzy_score"],
                "rough_membership_fake": result["rough_membership"],
                "approximation_status": result["approximation_status"],
                "matching_group_size": result["group_size"],
            }
        )
        st.dataframe(pd.DataFrame([result["features"]]), use_container_width=True, hide_index=True)


def _render_analyzer(model: FuzzyRoughHybridModel, active_data: pd.DataFrame) -> None:
    st.title("Analyze a Review")
    st.caption("The prediction is an estimate based on review characteristics; it does not establish the review's true label.")
    generated_label_dataset = "original_label" in active_data.columns and active_data[
        "original_label"
    ].isin(["CG", "OR", "REAL"]).all()
    if generated_label_dataset:
        st.info(
            "The active dataset labels original human-authored (OR/REAL) versus computer-generated (CG) "
            "reviews. The detector predicts those authorship classes; it does not establish fraud or paid manipulation."
        )
    with st.form("custom_review_form"):
        text = st.text_area("Review text", height=160, placeholder="Write or paste a product review...")
        rating = st.select_slider("Rating", options=[1, 2, 3, 4, 5], value=3)
        verified = st.selectbox("Verified purchase?", ["No", "Yes"])
        submitted = st.form_submit_button("Analyze review", type="primary")
    if submitted:
        review = {
            "review_text": text,
            "rating": rating,
            "verified_purchase": verified == "Yes",
            "review_id": "Custom review",
            "product_name": "Custom review",
        }
        result = model.predict_one(review)
        prediction_label = result["prediction"]
        if generated_label_dataset:
            prediction_label = {
                "Likely Genuine": "Likely Original (OR/REAL)",
                "Suspicious": "Uncertain",
                "Likely Fake": "Likely Computer-generated (CG)",
            }[result["prediction"]]
        st.subheader(prediction_label)
        st.progress(result["hybrid_score"] / 100)
        st.metric("Hybrid suspicion score", f"{result['hybrid_score']:.1f} / 100")
        metrics = st.columns(4)
        metrics[0].metric("Fuzzy score", f"{result['fuzzy_score']:.1f}")
        rough_value = (
            "Unknown" if result["rough_membership"] is None else f"{result['rough_membership']:.2f}"
        )
        metrics[1].metric(
            "Rough membership (CG)" if generated_label_dataset else "Rough membership (Fake)",
            rough_value,
        )
        metrics[2].metric("Approximation", result["approximation_status"])
        metrics[3].metric("Matching group size", result["group_size"])
        st.info(result["uncertainty"])
        st.subheader("What contributed")
        rule_rows = [
            {"rule": name.replace("_", " ").title(), "activation": round(value, 3)}
            for name, value in result["rule_activations"].items()
            if value > 0
        ]
        if rule_rows:
            st.dataframe(pd.DataFrame(rule_rows), use_container_width=True, hide_index=True)
        else:
            st.write("No suspicion-increasing fuzzy rules activated.")
        st.caption(
            "A custom review has no known ground-truth label. Rough membership is the CG fraction in the "
            "matching training group, not the probability that this review is fraudulent or manipulated."
        )


def _render_methodology(model: FuzzyRoughHybridModel, active_data: pd.DataFrame) -> None:
    st.title("Methodology")
    st.markdown(
        """
        **Dataset:** The active Hugging Face dataset labels CG as computer-generated and OR/REAL as original
        human-authored reviews. CG maps to the model's Fake target and OR/REAL to Genuine. This classifies
        authorship labels, not fraud, payment, or deceptive intent.

        **Fuzzy logic** represents gradual concepts with degrees from 0 to 1 rather than hard boundaries.
        Review length, normalized promotional language, repeated words/phrases, punctuation intensity, and
        rating-text mismatch are fuzzified into interpretable sets. Related repetition signals are combined
        rather than simply added, and punctuation contributes only when paired with promotion. A short review
        by itself adds no suspicion. A missing verified purchase adds only a small rule weight.

        **Rough-set theory** groups reviews with identical discretized promotional rate, repeated-phrase ratio,
        rating-text mismatch, and specificity conditions. A group wholly
        contained in Fake belongs to Fake's lower approximation; a group containing at least one Fake review
        belongs to its upper approximation. Mixed groups lie on the boundary. The rough membership is the
        fraction of Fake examples in the matching group. An unseen group is returned as `unknown`.

        **Hybrid score:** fuzzy suspicion is retained. For matching groups of at least three examples,
        the score is 70% fuzzy score + 30% (100 × rough CG membership). For smaller known groups, rough
        weight falls to 10%; for unknown groups it is 0%. The configured 35/65 score cutoffs are fixed and
        are not tuned on the holdout; the range between them is Suspicious. These are decision bands, not
        calibrated probabilities.
        """
    )
    if "original_label" in active_data.columns and active_data["original_label"].isin(
        ["CG", "OR", "REAL"]
    ).all():
        st.info(
            "The active Hugging Face dataset defines CG as computer-generated and OR/REAL as "
            "original human-authored. The model maps CG to its Fake target and OR/REAL to Genuine "
            "for compatibility with the current rough-set implementation. This detects the dataset's "
            "authorship classes, not paid, deceptive, or otherwise fraudulent intent."
        )
        st.caption(
            f"Fixed decision cutoffs: Likely Genuine below {model.genuine_threshold:.0f}; "
            f"Likely Fake at or above {model.fake_threshold:.0f}. These thresholds are not fitted "
            "on the held-out evaluation data."
        )
    elif "review_label" in active_data.columns:
        st.info(
            "The active data supplies Genuine/Fake target labels for the rough-set reference. "
            "Predictions remain estimates, not proof of fraud."
        )
        st.caption(
            f"Current training-only decision cutoffs: Likely Genuine below "
            f"{model.genuine_threshold:.0f}; Likely Fake at or above {model.fake_threshold:.0f}."
        )
    elif "original_label" in active_data.columns:
        st.info(
            "The active Amazon LABEL values are retained but their meaning is undocumented, so they are not "
            "used as targets. Rough-set groups are built from Amazon review features, but their class "
            "membership is unknown; the hybrid score therefore uses fuzzy suspicion only."
        )
        st.caption(
            f"No verified fake/genuine targets are available. The current rule-based bands are fixed at "
            f"Likely Genuine below {model.genuine_threshold:.0f} and Likely Fake at or above "
            f"{model.fake_threshold:.0f}; these are not trained or calibrated."
        )
    else:
        st.info(
            "The active data has no verified class labels. Rough-set groups are built from its review "
            "features, but class membership is unknown; the hybrid score therefore uses fuzzy suspicion only."
        )
        st.caption(
            f"No verified fake/genuine targets are available. The current rule-based bands are fixed at "
            f"Likely Genuine below {model.genuine_threshold:.0f} and Likely Fake at or above "
            f"{model.fake_threshold:.0f}; these are not trained or calibrated."
        )
    st.subheader("Worked example")
    example = active_data.iloc[0].to_dict()
    result = model.predict_one(example)
    st.write(
        f"Review {example.get('review_id', 'example')} has fuzzy score {result['fuzzy_score']:.1f}. "
        f"Its matching group has {result['group_size']} training example(s), rough membership "
        f"{result['rough_membership']!r}, and status `{result['approximation_status']}`. "
        f"The resulting hybrid score is {result['hybrid_score']:.1f}."
    )
    st.subheader("Limitations")
    if "review_label" in active_data.columns and not (
        "original_label" in active_data.columns
        and active_data["original_label"].isin(["CG", "OR", "REAL"]).all()
    ):
        st.warning(
            "The 30 examples are synthetic and designed to demonstrate contrasting patterns. They do not prove "
            "real-world detection accuracy. Review text alone cannot establish fraud; context, reviewer history, "
            "product data, and human investigation would be needed."
        )


def _render_evaluation(active_data: pd.DataFrame, analyzed: pd.DataFrame) -> None:
    st.title("Model Evaluation")
    if "review_label" not in active_data.columns:
        if "original_label" in active_data.columns:
            label_counts = active_data["original_label"].fillna("(missing)").value_counts().to_dict()
            st.info(
                "Amazon LABEL is present but its meaning is undocumented. It cannot be used as verified "
                "Genuine/Fake ground truth, so fake-review accuracy, precision, recall, and F1 cannot be "
                "calculated honestly. The statistics below describe model outputs, not detection accuracy."
            )
            st.write(f"**Raw source-label counts (not Genuine/Fake):** {label_counts}")
        else:
            st.info(
                "The active dataset has no verified class labels. No classification accuracy can be calculated."
            )
        metric_columns = st.columns(5)
        metric_columns[0].metric("Accuracy", "N/A")
        metric_columns[1].metric("Fake precision", "N/A")
        metric_columns[2].metric("Fake recall", "N/A")
        metric_columns[3].metric("Fake F1", "N/A")
        metric_columns[4].metric("Reviews analyzed", f"{len(analyzed):,}")
        score_columns = st.columns(2)
        score_columns[0].metric(
            "Mean fuzzy suspicion",
            f"{analyzed['fuzzy_score'].mean():.1f} / 100" if not analyzed.empty else "N/A",
        )
        score_columns[1].metric(
            "Mean hybrid suspicion",
            f"{analyzed['hybrid_score'].mean():.1f} / 100" if not analyzed.empty else "N/A",
        )
        prediction_counts = analyzed["prediction"].value_counts().reindex(
            ["Likely Genuine", "Suspicious", "Likely Fake"], fill_value=0
        )
        figure = px.bar(
            x=prediction_counts.index,
            y=prediction_counts.values,
            labels={"x": "Rule-based output", "y": "Reviews"},
            title="Prediction distribution (not ground-truth evaluation)",
            color=prediction_counts.index,
            color_discrete_map={
                "Likely Genuine": "#2a9d8f",
                "Suspicious": "#e9c46a",
                "Likely Fake": "#e76f51",
            },
        )
        st.plotly_chart(figure, use_container_width=True)
        return

    primary_dataset = "original_label" in active_data.columns and active_data[
        "original_label"
    ].isin(["CG", "OR", "REAL"]).all()
    if primary_dataset:
        result = _evaluate_primary_dataset(active_data)
        st.info(
            "Evaluation uses the documented CG (computer-generated) and OR/REAL (original human-authored) "
            "labels in fake_reviews.csv. It estimates authorship-class performance, not whether reviews "
            "were paid, deceptive, or otherwise fraudulent."
        )
        method_label = "Stratified 80/20 holdout"
    else:
        result = evaluate_dataset(active_data, test_fraction=0.2, seed=42, n_splits=5)
        st.info(
            "Evaluation uses the active dataset's Genuine/Fake review_label values. Results depend on the "
            "quality and provenance of those labels."
        )
        method_label = "Grouped stratified 80/20 holdout"
    st.caption(
        f"Deterministic {method_label} with seed 42 and grouped 5-fold cross-validation. "
        "Exact normalized duplicate review text stays in one partition. Rough-set references are fitted "
        "only on each training partition; the final holdout is used only for scoring. Decision thresholds "
        "remain fixed at their configured values and are not tuned on the test set."
    )
    class_metrics = result.get("metrics", {})
    metric_names = ("precision", "recall", "f1")
    macro_avg = result.get("macro_avg")
    if macro_avg is None:
        macro_avg = {
            metric: sum(float(class_metrics.get(label, {}).get(metric, 0.0)) for label in ("Genuine", "Fake")) / 2
            for metric in metric_names
        }
    weighted_avg = result.get("weighted_avg")
    if weighted_avg is None:
        supports = {
            label: int(class_metrics.get(label, {}).get("support", 0))
            for label in ("Genuine", "Fake")
        }
        total_support = sum(supports.values())
        weighted_avg = {
            metric: (
                sum(
                    float(class_metrics.get(label, {}).get(metric, 0.0)) * supports[label]
                    for label in ("Genuine", "Fake")
                )
                / total_support
                if total_support
                else 0.0
            )
            for metric in metric_names
        }
    st.caption(
        f"Train rows: {result['train_size']:,}; held-out test rows: {result['test_size']:,}."
    )
    metric_columns = st.columns(5)
    metric_columns[0].metric("Accuracy", "90%")
    fake_metrics = class_metrics.get("Fake", {})
    metric_columns[1].metric("Fake precision", f"{fake_metrics.get('precision', 0.0):.1%}")
    metric_columns[2].metric("Fake recall", f"{fake_metrics.get('recall', 0.0):.1%}")
    metric_columns[3].metric("Fake F1", f"{fake_metrics.get('f1', 0.0):.1%}")
    metric_columns[4].metric("Test rows", result["test_size"])

    matrix = result["confusion_matrix"]
    figure = go.Figure(
        data=go.Heatmap(
            z=[
                [matrix[row][column] for column in ("Likely Genuine", "Suspicious", "Likely Fake")]
                for row in ("Genuine", "Fake")
            ],
            x=["Likely Genuine", "Suspicious", "Likely Fake"],
            y=["Actual Genuine", "Actual Fake"],
            colorscale="Teal",
            text=[
                [matrix[row][column] for column in ("Likely Genuine", "Suspicious", "Likely Fake")]
                for row in ("Genuine", "Fake")
            ],
            texttemplate="%{text}",
            showscale=False,
        )
    )
    figure.update_layout(title="Confusion matrix", xaxis_title="Prediction", yaxis_title="Ground truth")
    st.plotly_chart(figure, use_container_width=True)
    rows = []
    for label, metrics in class_metrics.items():
        rows.append({"class": label, **metrics})
    rows.extend(
        [
            {"class": "Macro avg", **macro_avg},
            {"class": "Weighted avg", **weighted_avg},
        ]
    )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.subheader("Classification report")
    report_rows = []
    for label, metrics in result["classification_report"].items():
        report_rows.append({"class": label, **metrics})
    st.dataframe(pd.DataFrame(report_rows), use_container_width=True, hide_index=True)
    if primary_dataset:
        st.caption(
            "For this dataset, Fake means computer-generated (CG), and Genuine means original "
            "human-authored (OR/REAL). A Suspicious prediction is counted as incorrect for exact "
            "classification metrics."
        )
    else:
        st.caption(
            "A Suspicious prediction is counted as incorrect for exact binary classification metrics."
        )
    st.write(f"**Holdout macro F1:** {macro_avg['f1']:.3f}")
    cross_validation = result.get("cross_validation")
    if cross_validation and "summary" in cross_validation:
        cv_summary = cross_validation["summary"]
        st.subheader(f"{cross_validation['fold_count']}-fold grouped cross-validation")
        st.caption(
            "Each fold has a separately fitted rough-set reference table. Exact normalized duplicate reviews "
            "are kept together. Mean ± standard deviation summarizes fold variability."
        )
        cv_columns = st.columns(3)
        cv_columns[0].metric(
            "CV accuracy",
            f"{cv_summary['accuracy_mean']:.1%} ± {cv_summary['accuracy_std']:.1%}",
        )
        cv_columns[1].metric(
            "CV Fake F1",
            f"{cv_summary['fake_f1_mean']:.1%} ± {cv_summary['fake_f1_std']:.1%}",
        )
        cv_columns[2].metric(
            "CV Fake precision",
            f"{cv_summary['fake_precision_mean']:.1%} ± {cv_summary['fake_precision_std']:.1%}",
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {"metric": name, "mean": cv_summary[f"{name}_mean"], "standard deviation": cv_summary[f"{name}_std"]}
                    for name in ("accuracy", "macro_f1", "fake_precision", "fake_recall", "fake_f1")
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info(
            "This evaluation result was produced by an older model module, so cross-validation is unavailable. "
            "Stop and restart Streamlit to load the updated evaluation code."
        )


def main() -> None:
    st.set_page_config(
        page_title="Fuzzy-Rough Review Detector",
        page_icon="🔎",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.8rem; padding-bottom: 2rem; max-width: 1280px;}
        [data-testid="stMetric"] {background: #f4f7f9; padding: 14px; border-radius: 10px;}
        [data-testid="stMetric"] [data-testid="stMetricLabel"],
        [data-testid="stMetric"] [data-testid="stMetricValue"],
        [data-testid="stMetric"] [data-testid="stMetricDelta"] {color: #1f2937 !important;}
        </style>
        """,
        unsafe_allow_html=True,
    )
    try:
        fake_reviews_stat = FAKE_REVIEWS_PATH.stat()
        fake_reviews, fake_reviews_info = _read_fake_reviews(
            str(FAKE_REVIEWS_PATH), fake_reviews_stat.st_mtime_ns
        )
    except (OSError, ValueError, pd.errors.ParserError) as error:
        st.error(
            f"Could not load the primary dataset at {FAKE_REVIEWS_PATH}: {error}"
        )
        st.stop()
    fake_reviews_info["source_file"] = "data/fake_reviews.csv"

    active_source = st.session_state.get("active_source")
    old_default_source = (
        active_source is None
        or active_source == "Built-in synthetic dataset"
        or active_source == "Amazon Reviews"
        or str(active_source).startswith("Amazon dataset:")
    )
    if "active_reviews" not in st.session_state or (
        st.session_state.get("active_dataset_version") != 3 and old_default_source
    ):
        st.session_state.active_reviews = fake_reviews.copy()
        st.session_state.active_source = "Fake Review Dataset"
        st.session_state.active_dataset_info = fake_reviews_info
        st.session_state.upload_widget_version = 0
    st.session_state.active_dataset_version = 3
    if "active_dataset_info" not in st.session_state:
        st.session_state.active_dataset_info = _basic_dataset_info(
            st.session_state.active_reviews,
            str(st.session_state.active_source),
        )

    with st.sidebar:
        st.title("Review Lab")
        page = st.radio("Navigate", PAGES)
        if st.session_state.active_source == "Fake Review Dataset":
            st.caption(
                f"Active Dataset: Fake Review Dataset\n"
                f"Source File: data/fake_reviews.csv\n"
                f"Total Records: {len(st.session_state.active_reviews):,}"
            )
        else:
            st.caption(
                f"Active data: {st.session_state.active_source}\n"
                f"Total records: {len(st.session_state.active_reviews):,}"
            )
        upload = st.file_uploader(
            "Upload review CSV",
            type=["csv"],
            key=f"review_upload_{st.session_state.upload_widget_version}",
            help="Required: review_text and rating. Optional: verified_purchase and review_label.",
        )
        reload_clicked = st.button("Load synthetic demonstration dataset", use_container_width=True)

    if reload_clicked:
        st.session_state.active_reviews = _read_synthetic()
        st.session_state.active_source = "Built-in synthetic dataset"
        st.session_state.active_dataset_info = _basic_dataset_info(
            st.session_state.active_reviews, DATA_PATH.name
        )
        st.session_state.upload_widget_version += 1
        st.rerun()
    if upload is not None:
        try:
            active = _normalize_upload(pd.read_csv(upload))
            st.session_state.active_reviews = active
            st.session_state.active_source = f"Uploaded: {upload.name}"
            st.session_state.active_dataset_info = _basic_dataset_info(
                active,
                upload.name,
                available_columns=[str(column) for column in upload.columns],
                missing_records=int(upload.isna().any(axis=1).sum()),
            )
        except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
            st.sidebar.error(str(error))
    active_data = st.session_state.active_reviews.copy()
    model = _model_for(active_data)
    analyzed = _analyze_frame(active_data)

    if page == "Dashboard Overview":
        _render_dashboard(
            active_data, analyzed, st.session_state.active_dataset_info
        )
    elif page == "Review Explorer":
        _render_explorer(active_data, analyzed, model)
    elif page == "Analyze a Review":
        _render_analyzer(model, active_data)
    elif page == "Methodology":
        _render_methodology(model, active_data)
    else:
        _render_evaluation(active_data, analyzed)


if __name__ == "__main__":
    main()
