"""Deterministic rough-set approximations over discretized review conditions."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import pandas as pd


CONDITION_ATTRIBUTES = (
    "promotional_keyword_rate",
    "repeated_phrase_ratio",
    "sentiment_rating_mismatch",
    "specificity_count",
)


def _discretize(attribute: str, value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = 0.0
    if attribute == "promotional_keyword_rate":
        return "low" if number < 0.04 else "medium" if number < 0.15 else "high"
    if attribute == "repeated_phrase_ratio":
        return "low" if number < 0.02 else "medium" if number < 0.15 else "high"
    if attribute == "sentiment_rating_mismatch":
        return "high" if number >= 1 else "low"
    if attribute == "specificity_count":
        return "low" if number == 0 else "high"
    raise ValueError(f"Unsupported rough-set condition attribute: {attribute}")


class RoughSetApproximator:
    """Compute Pawlak approximations or unlabeled equivalence groups."""

    def __init__(self, condition_attributes: tuple[str, ...] = CONDITION_ATTRIBUTES) -> None:
        if "review_label" in condition_attributes:
            raise ValueError("The target label cannot be a rough-set condition attribute.")
        self.condition_attributes = condition_attributes
        self.reference_groups: dict[tuple[str, ...], list[tuple[int, str | None]]] = {}
        self.reference_group_stats: dict[
            tuple[str, ...], tuple[int, int, frozenset[str]]
        ] = {}
        self.lower_approximations: dict[str, set[int]] = {}
        self.upper_approximations: dict[str, set[int]] = {}
        self.classes: tuple[str, ...] = ()
        self._labels_available = False
        self._fitted = False

    def _key(self, row: dict[str, Any]) -> tuple[str, ...]:
        missing = [name for name in self.condition_attributes if name not in row]
        if missing:
            raise ValueError(f"Missing rough-set condition attributes: {', '.join(missing)}")
        return self._key_from_values(tuple(row[name] for name in self.condition_attributes))

    def _key_from_values(self, values: tuple[Any, ...]) -> tuple[str, ...]:
        return tuple(
            _discretize(attribute, value)
            for attribute, value in zip(self.condition_attributes, values)
        )

    def fit(self, data: pd.DataFrame, label_column: str = "review_label") -> "RoughSetApproximator":
        if label_column not in data.columns:
            raise ValueError(f"Training data must include '{label_column}'.")
        missing = [name for name in self.condition_attributes if name not in data.columns]
        if missing:
            raise ValueError(f"Training data is missing condition attributes: {', '.join(missing)}")
        groups: dict[tuple[str, ...], list[tuple[int, str | None]]] = defaultdict(list)
        labels: set[str] = set()
        conditions = data.loc[:, list(self.condition_attributes)].itertuples(index=False, name=None)
        for position, (values, label) in enumerate(zip(conditions, data[label_column].astype(str))):
            labels.add(label)
            groups[self._key_from_values(values)].append((position, label))

        self.reference_groups = dict(groups)
        self.classes = tuple(sorted(labels))
        self.lower_approximations = {label: set() for label in self.classes}
        self.upper_approximations = {label: set() for label in self.classes}
        self.reference_group_stats = {}
        for key, members in self.reference_groups.items():
            member_positions = {position for position, _ in members}
            member_labels = {label for _, label in members}
            fake_count = sum(label == "Fake" for _, label in members)
            self.reference_group_stats[key] = (
                len(members),
                fake_count,
                frozenset(member_labels),
            )
            for label in member_labels:
                self.upper_approximations[label].update(member_positions)
            if len(member_labels) == 1:
                label = next(iter(member_labels))
                self.lower_approximations[label].update(member_positions)
        self._labels_available = True
        self._fitted = True
        return self

    def fit_unlabeled(self, data: pd.DataFrame) -> "RoughSetApproximator":
        """Build Amazon-style equivalence groups without inventing target labels."""
        missing = [name for name in self.condition_attributes if name not in data.columns]
        if missing:
            raise ValueError(f"Training data is missing condition attributes: {', '.join(missing)}")
        groups: dict[tuple[str, ...], list[tuple[int, str | None]]] = defaultdict(list)
        conditions = data.loc[:, list(self.condition_attributes)].itertuples(index=False, name=None)
        for position, values in enumerate(conditions):
            groups[self._key_from_values(values)].append((position, None))

        self.reference_groups = dict(groups)
        self.reference_group_stats = {
            key: (len(members), 0, frozenset())
            for key, members in self.reference_groups.items()
        }
        self.classes = ()
        self.lower_approximations = {}
        self.upper_approximations = {}
        self._labels_available = False
        self._fitted = True
        return self

    def predict(self, row: dict[str, Any]) -> dict[str, Any]:
        if not self._fitted:
            raise RuntimeError("Fit the rough-set approximator before prediction.")
        key = self._key(row)
        group_stats = self.reference_group_stats.get(key)
        if group_stats is None:
            return {
                "rough_membership": None,
                "approximation_status": "unknown",
                "group_size": 0,
                "lower_fake": False,
                "upper_fake": False,
                "lower_genuine": False,
                "upper_genuine": False,
            }

        group_size, fake_count, member_labels = group_stats
        if not self._labels_available:
            return {
                "rough_membership": None,
                "approximation_status": "unlabeled",
                "group_size": group_size,
                "lower_fake": False,
                "upper_fake": False,
                "lower_genuine": False,
                "upper_genuine": False,
            }

        status = (
            "lower_fake"
            if member_labels == {"Fake"}
            else "lower_genuine"
            if member_labels == {"Genuine"}
            else "boundary"
        )
        return {
            "rough_membership": fake_count / group_size,
            "approximation_status": status,
            "group_size": group_size,
            "lower_fake": status == "lower_fake",
            "upper_fake": fake_count > 0,
            "lower_genuine": status == "lower_genuine",
            "upper_genuine": "Genuine" in member_labels,
        }
