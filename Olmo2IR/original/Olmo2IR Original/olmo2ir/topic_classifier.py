"""Topic classification wrappers for fastText production runs and tiny smoke tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class TopicClassifier:
    def predict(self, text: str, top_k: int, min_score: float) -> list[dict[str, float | str]]:
        raise NotImplementedError


class KeywordTopicClassifier(TopicClassifier):
    def __init__(self, mapping: dict[str, list[str]]) -> None:
        self.mapping = {topic: [keyword.casefold() for keyword in keywords] for topic, keywords in mapping.items()}

    def predict(self, text: str, top_k: int, min_score: float) -> list[dict[str, float | str]]:
        lowered = text.casefold()
        rows = []
        for topic, keywords in self.mapping.items():
            hits = sum(1 for keyword in keywords if keyword and keyword in lowered)
            if hits:
                score = min(1.0, hits / max(1, len(keywords)))
                if score >= min_score:
                    rows.append({"label": topic, "score": score})
        return sorted(rows, key=lambda row: (-float(row["score"]), str(row["label"])))[:top_k]


class FastTextTopicClassifier(TopicClassifier):
    def __init__(self, model_path: Path) -> None:
        try:
            import fasttext
        except ImportError as exc:
            raise SystemExit("Install fasttext or fasttext-wheel to use --fasttext-model.") from exc
        self.model = fasttext.load_model(str(model_path))

    def predict(self, text: str, top_k: int, min_score: float) -> list[dict[str, float | str]]:
        labels, scores = self.model.predict(text.replace("\n", " "), k=top_k)
        rows = []
        for label, score in zip(labels, scores):
            clean_label = str(label).removeprefix("__label__")
            if float(score) >= min_score:
                rows.append({"label": clean_label, "score": float(score)})
        return rows


def load_keyword_mapping(path: Path) -> dict[str, list[str]]:
    payload: Any = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        return {str(topic): [str(item) for item in keywords] for topic, keywords in payload.items()}
    if isinstance(payload, list):
        mapping: dict[str, list[str]] = {}
        for row in payload:
            if isinstance(row, dict) and "topic" in row and isinstance(row.get("keywords"), list):
                mapping[str(row["topic"])] = [str(item) for item in row["keywords"]]
        return mapping
    raise ValueError(f"Unsupported keyword topic map format: {path}")


def build_topic_classifier(
    fasttext_model: str | None,
    keyword_topic_map: str | None,
) -> TopicClassifier:
    if keyword_topic_map:
        return KeywordTopicClassifier(load_keyword_mapping(Path(keyword_topic_map).expanduser().resolve()))
    if fasttext_model:
        return FastTextTopicClassifier(Path(fasttext_model).expanduser().resolve())
    raise SystemExit("Pass --fasttext-model for production or --keyword-topic-map for smoke tests.")
