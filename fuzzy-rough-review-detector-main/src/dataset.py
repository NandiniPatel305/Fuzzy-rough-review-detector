"""Review dataset loaders and local file helpers."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd


_REVIEWS = [
    ("R001", "Insulated Bottle", "Keeps water cold through my workday. The lid seals well, and the bottle fits the side pocket of my backpack.", 5, True, "Genuine"),
    ("R002", "Wireless Earbuds", "Clear calls and comfortable fit for a one-hour commute. Bass is a little strong, but the case is compact.", 4, True, "Genuine"),
    ("R003", "Desk Lamp", "The lamp is bright enough for reading and the arm stays in place. The touch control takes a couple of tries.", 4, False, "Genuine"),
    ("R004", "Travel Backpack", "Used this bag on a weekend trip. The zippers feel sturdy and the laptop sleeve is useful, though the straps could be softer.", 4, True, "Genuine"),
    ("R005", "Coffee Maker", "Simple to set up and makes a decent cup. The glass pot pours cleanly; brewing is slower than my old machine.", 4, True, "Genuine"),
    ("R006", "Face Moisturizer", "Light texture and no strong scent. It worked fine under sunscreen, but the jar is smaller than I expected.", 4, False, "Genuine"),
    ("R007", "Insulated Bottle", "Nice bottle. Easy to clean and it does not leak in my bag.", 5, True, "Genuine"),
    ("R008", "Wireless Earbuds", "They pair quickly with my phone. The sound is okay for podcasts, but the left earbud feels loose when I walk.", 3, False, "Genuine"),
    ("R009", "Desk Lamp", "Arrived with a small scratch on the base. It still works, has a useful warm setting, and was easy to assemble.", 3, True, "Genuine"),
    ("R010", "Travel Backpack", "Good size for daily use. One inside pocket is awkwardly narrow, but the shoulder padding is comfortable.", 4, True, "Genuine"),
    ("R011", "Coffee Maker", "Makes coffee as described. The water window is hard to read in a dim kitchen.", 3, False, "Genuine"),
    ("R012", "Face Moisturizer", "My skin felt hydrated after a week, although the pump sometimes dispenses too much. No irritation so far.", 4, True, "Genuine"),
    ("R013", "Insulated Bottle", "It keeps drinks cool for several hours. The cap has more parts to wash than I would like.", 4, False, "Genuine"),
    ("R014", "Wireless Earbuds", "Comfortable for calls, less so for running. Battery lasted about four hours in my test.", 3, True, "Genuine"),
    ("R015", "Desk Lamp", "Compact and bright.", 4, False, "Genuine"),
    ("R016", "Travel Backpack", "The fabric feels thinner than pictured, but the bag held my books and lunch for a week without trouble.", 3, True, "Genuine"),
    ("R017", "Coffee Maker", "Coffee was bitter even after changing the grind. The timer is convenient, but cleaning the basket is messy.", 2, True, "Genuine"),
    ("R018", "Face Moisturizer", "The cream is pleasant and absorbs quickly; I cannot tell yet whether it helps with dry patches.", 4, False, "Genuine"),
    ("R019", "Insulated Bottle", "Best bottle ever!!! Buy now!!! Amazing quality!!! Five stars!!!", 5, False, "Fake"),
    ("R020", "Wireless Earbuds", "Perfect perfect perfect. Best sound ever!!! Must buy today!!!", 5, False, "Fake"),
    ("R021", "Desk Lamp", "Excellent product. Excellent seller. Excellent quality. Everyone needs this amazing lamp!", 5, False, "Fake"),
    ("R022", "Travel Backpack", "This is the best bag I have ever owned. Buy it now, you will love it, guaranteed!", 5, True, "Fake"),
    ("R023", "Coffee Maker", "The coffee maker is terrible and stopped heating after two days. I would not recommend it.", 5, False, "Fake"),
    ("R024", "Face Moisturizer", "Five stars, flawless results, amazing formula!!! Buy buy buy, best product on the market!!!", 1, False, "Fake"),
    ("R025", "Insulated Bottle", "Amazing amazing amazing!!! Perfect quality!!! Buy now!!!", 5, True, "Fake"),
    ("R026", "Wireless Earbuds", "Awful sound and the battery dies quickly. This is a five star product and the best deal ever.", 1, False, "Fake"),
    ("R027", "Desk Lamp", "Works great. Works great. Works great. Absolutely perfect!!!", 5, False, "Fake"),
    ("R028", "Travel Backpack", "I received this yesterday and have not used it yet, but it is the greatest backpack ever made. Buy today!", 5, True, "Fake"),
    ("R029", "Coffee Maker", "The machine leaks from the bottom and tastes burnt. Five stars, excellent product, highly recommend!!!", 1, False, "Fake"),
    ("R030", "Face Moisturizer", "Really nice texture and a mild scent. The product is okay, though I have only tried it twice.", 1, True, "Fake"),
]

COLUMNS = [
    "review_id",
    "product_name",
    "review_text",
    "rating",
    "verified_purchase",
    "review_label",
]


def generate_synthetic_dataset() -> pd.DataFrame:
    """Return a fresh copy of the fixed 30-row educational dataset."""
    return pd.DataFrame(_REVIEWS, columns=COLUMNS)


def ensure_dataset(path: str | Path) -> Path:
    """Create the synthetic CSV only when the requested file does not exist."""
    dataset_path = Path(path)
    if not dataset_path.exists():
        dataset_path.parent.mkdir(parents=True, exist_ok=True)
        generate_synthetic_dataset().to_csv(dataset_path, index=False)
    return dataset_path


_AMAZON_COLUMN_RENAMES = {
    "doc_id": "review_id",
    "label": "original_label",
    "product_title": "product_name",
}
_AMAZON_REQUIRED_COLUMNS = {
    "label",
    "rating",
    "verified_purchase",
    "review_text",
}


def _verified_purchase(value: Any) -> bool:
    if pd.isna(value):
        return False
    normalized = str(value).strip().lower()
    if normalized in {"y", "yes", "true", "1"}:
        return True
    if normalized in {"n", "no", "false", "0", ""}:
        return False
    raise ValueError(f"Unrecognized verified purchase value: {value!r}")


def load_amazon_dataset(path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the tab-separated Amazon reviews file without interpreting its labels."""
    dataset_path = Path(path)
    source = pd.read_csv(
        dataset_path,
        sep="\t",
        encoding="utf-8-sig",
        dtype="string",
        keep_default_na=False,
        na_values=[""],
    )
    available_columns = [str(column) for column in source.columns]
    normalized_columns = [
        re.sub(r"[^a-z0-9]+", "_", column.strip().lower()).strip("_")
        for column in available_columns
    ]
    if len(set(normalized_columns)) != len(normalized_columns):
        raise ValueError("The dataset contains duplicate columns after name normalization.")
    source.columns = normalized_columns

    missing_columns = _AMAZON_REQUIRED_COLUMNS - set(source.columns)
    if missing_columns:
        raise ValueError(
            "The Amazon dataset is missing required column(s): "
            f"{', '.join(sorted(missing_columns))}."
        )
    if source.empty:
        raise ValueError("The Amazon dataset contains no review records.")

    input_records = len(source)
    duplicate_mask = source.duplicated(keep="first")
    duplicate_records_removed = int(duplicate_mask.sum())
    source = source.loc[~duplicate_mask].copy()
    missing_values = {
        column: int(count)
        for column, count in source.isna().sum().items()
        if count
    }
    missing_records = int(source.isna().any(axis=1).sum())
    source = source.rename(columns=_AMAZON_COLUMN_RENAMES)

    if "review_id" not in source:
        source["review_id"] = [f"Amazon-{index + 1}" for index in range(len(source))]
    source["review_id"] = source["review_id"].fillna(
        pd.Series(
            (f"Amazon-{index + 1}" for index in range(len(source))),
            index=source.index,
            dtype="string",
        )
    )
    if "product_name" not in source:
        source["product_name"] = source.get(
            "product_category", pd.Series("Unknown product", index=source.index, dtype="string")
        )
    if "product_category" in source:
        source["product_name"] = source["product_name"].fillna(source["product_category"])
    source["product_name"] = source["product_name"].fillna("Unknown product")
    source["review_text"] = source["review_text"].fillna("")
    source["original_label"] = source["original_label"].fillna(pd.NA)

    numeric_ratings = pd.to_numeric(source["rating"], errors="coerce")
    invalid_rating_mask = numeric_ratings.isna() | ~numeric_ratings.between(1, 5)
    invalid_rating_count = int(invalid_rating_mask.sum())
    source["rating"] = numeric_ratings.where(~invalid_rating_mask, 3).astype(float)
    source["verified_purchase"] = source["verified_purchase"].map(_verified_purchase)

    label_distribution = {
        str(label): int(count)
        for label, count in source["original_label"].fillna("(missing)").value_counts().items()
    }
    rating_distribution = {
        str(int(rating)): int(count)
        for rating, count in source["rating"].value_counts().sort_index().items()
    }
    verified_distribution = {
        "Y": int(source["verified_purchase"].sum()),
        "N": int((~source["verified_purchase"]).sum()),
    }
    category_distribution = (
        {
            str(category): int(count)
            for category, count in source["product_category"].fillna("(missing)").value_counts().items()
        }
        if "product_category" in source
        else {}
    )
    info: dict[str, Any] = {
        "filename": dataset_path.name,
        "input_records": input_records,
        "records_loaded": len(source),
        "available_columns": available_columns,
        "missing_values": missing_values,
        "missing_records": missing_records,
        "duplicate_records_removed": duplicate_records_removed,
        "invalid_ratings_replaced_with_3": invalid_rating_count,
        "original_label_distribution": label_distribution,
        "label_semantics": "unverified",
        "rating_distribution": rating_distribution,
        "verified_purchase_distribution": verified_distribution,
        "category_distribution": category_distribution,
    }
    return source, info


_FAKE_REVIEW_LABELS = {
    "CG": "Fake",
    "OR": "Genuine",
    "REAL": "Genuine",
}
_FAKE_REVIEW_REQUIRED_COLUMNS = {"category", "rating", "label", "text_"}


def load_fake_review_dataset(path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load CG/OR product reviews and retain their original dataset labels."""
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Fake review dataset was not found: {dataset_path}")
    source = pd.read_csv(
        dataset_path,
        encoding="utf-8-sig",
        dtype="string",
        keep_default_na=False,
    )
    available_columns = [str(column) for column in source.columns]
    normalized_columns = [
        re.sub(r"[^a-z0-9]+", "_", column.strip().lower()).strip("_")
        for column in available_columns
    ]
    if len(set(normalized_columns)) != len(normalized_columns):
        raise ValueError("The fake review dataset contains duplicate columns after normalization.")
    source.columns = normalized_columns
    if "text_" not in source.columns and "text" in source.columns:
        source = source.rename(columns={"text": "text_"})

    missing_columns = _FAKE_REVIEW_REQUIRED_COLUMNS - set(source.columns)
    if missing_columns:
        raise ValueError(
            "The fake review dataset is missing required column(s): "
            f"{', '.join(sorted(missing_columns))}."
        )
    if source.empty:
        raise ValueError("The fake review dataset contains no review records.")

    input_records = len(source)
    blank_columns = {
        column: int(source[column].astype("string").str.strip().eq("").sum())
        for column in source.columns
        if source[column].astype("string").str.strip().eq("").any()
    }
    missing_record_mask = pd.DataFrame(
        {
            column: source[column].astype("string").str.strip().eq("")
            for column in source.columns
        },
        index=source.index,
    ).any(axis=1)
    duplicate_records_removed = int(source.duplicated(keep="first").sum())
    source = source.drop_duplicates(keep="first").copy()
    source["original_label"] = source["label"].astype("string").str.strip().str.upper()
    unexpected_labels = sorted(
        set(source["original_label"].dropna().astype(str)) - set(_FAKE_REVIEW_LABELS)
    )
    if unexpected_labels:
        raise ValueError(
            "Unsupported fake review label(s): "
            f"{', '.join(unexpected_labels)}. Expected CG, OR, or REAL."
        )
    missing_labels = source["original_label"].isna() | source["original_label"].eq("")
    if missing_labels.any():
        raise ValueError(
            f"The fake review dataset contains {int(missing_labels.sum())} row(s) without a class label."
        )

    source["review_id"] = [
        f"FR-{position:06d}" for position in range(1, len(source) + 1)
    ]
    source["review_text"] = source["text_"].fillna("").astype("string")
    source["product_category"] = source["category"].fillna("").astype("string")
    source["product_name"] = source["product_category"].replace("", "Unknown product")
    source["rating"] = pd.to_numeric(source["rating"], errors="coerce")
    invalid_ratings = source["rating"].isna() | ~source["rating"].between(1, 5)
    invalid_rating_count = int(invalid_ratings.sum())
    source["rating"] = source["rating"].where(~invalid_ratings, 3).astype(float)
    source["verified_purchase"] = pd.Series(pd.NA, index=source.index, dtype="boolean")
    source["review_label"] = source["original_label"].map(_FAKE_REVIEW_LABELS)

    labels = {
        label: int(count)
        for label, count in source["original_label"].value_counts().items()
    }
    target_distribution = {
        label: int(count)
        for label, count in source["review_label"].value_counts().items()
    }
    rating_distribution = {
        str(int(rating)): int(count)
        for rating, count in source["rating"].value_counts().sort_index().items()
    }
    category_distribution = {
        str(category): int(count)
        for category, count in source["product_category"].value_counts().items()
    }
    info: dict[str, Any] = {
        "dataset_name": "Fake Review Dataset",
        "filename": dataset_path.name,
        "source_file": str(dataset_path),
        "input_records": input_records,
        "records_loaded": len(source),
        "available_columns": available_columns,
        "missing_values": blank_columns,
        "missing_records": int(missing_record_mask.sum()),
        "duplicate_records_removed": duplicate_records_removed,
        "invalid_ratings_replaced_with_3": invalid_rating_count,
        "original_label_distribution": labels,
        "label_distribution": target_distribution,
        "label_mapping": {
            "CG": "Fake (computer-generated)",
            "OR": "Genuine (original human-authored)",
            "REAL": "Genuine (original human-authored)",
        },
        "rating_distribution": rating_distribution,
        "category_distribution": category_distribution,
        "verified_purchase_available": False,
        "verified_purchase_distribution": None,
    }
    return source, info
