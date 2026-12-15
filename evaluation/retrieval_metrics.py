import json
import math
import sqlite3

from pathlib import Path
from contextlib import closing
from statistics import mean

import numpy as np


class RetrievalMetrics:
    """Mathematical evaluation metrics for RAG retrieval."""

    @staticmethod
    def precision_at_k(
        retrieved_ids,
        relevant_ids,
        k
    ):

        if k <= 0:
            raise ValueError("k must be positive.")

        retrieved = set(retrieved_ids[:k])
        relevant = set(relevant_ids)

        hits = len(retrieved.intersection(relevant))

        return hits / k

    @staticmethod
    def recall_at_k(
        retrieved_ids,
        relevant_ids,
        k
    ):

        if k <= 0:
            raise ValueError("k must be positive.")

        relevant = set(relevant_ids)

        if not relevant:
            return 0.0

        retrieved = set(retrieved_ids[:k])

        hits = len(retrieved.intersection(relevant))

        return hits / len(relevant)

    @staticmethod
    def hit_rate_at_k(
        retrieved_ids,
        relevant_ids,
        k
    ):

        if k <= 0:
            raise ValueError("k must be positive.")

        relevant = set(relevant_ids)

        return float(
            any(
                doc_id in relevant
                for doc_id in retrieved_ids[:k]
            )
        )

    @staticmethod
    def reciprocal_rank(
        retrieved_ids,
        relevant_ids,
        k=None
    ):

        if k is not None and k <= 0:
            raise ValueError("k must be positive.")

        relevant = set(relevant_ids)

        for rank, doc_id in enumerate(
            retrieved_ids[:k],
            start=1
        ):

            if doc_id in relevant:
                return 1 / rank

        return 0.0

    @staticmethod
    def ndcg_at_k(
        retrieved_ids,
        relevance_grades,
        k
    ):

        if k <= 0:
            raise ValueError("k must be positive.")

        if any(
            grade < 0
            for grade in relevance_grades.values()
        ):
            raise ValueError(
                "Relevance grades must be non-negative."
            )

        dcg = 0.0
        seen = set()

        for rank, doc_id in enumerate(
            retrieved_ids[:k],
            start=1
        ):

            if doc_id in seen:
                continue

            seen.add(doc_id)

            grade = relevance_grades.get(
                doc_id,
                0
            )

            gain = (2 ** grade) - 1

            dcg += gain / math.log2(rank + 1)

        ideal_grades = sorted(
            relevance_grades.values(),
            reverse=True
        )[:k]

        idcg = sum(
            ((2 ** grade) - 1)
            / math.log2(rank + 1)
            for rank, grade in enumerate(
                ideal_grades,
                start=1
            )
        )

        if idcg == 0:
            return 0.0

        return dcg / idcg

    @staticmethod
    def latency_statistics(latencies):

        if not latencies:
            return {
                "mean_ms": 0.0,
                "p50_ms": 0.0,
                "p95_ms": 0.0,
                "max_ms": 0.0
            }

        return {
            "mean_ms": float(mean(latencies)),
            "p50_ms": float(
                np.percentile(latencies, 50)
            ),
            "p95_ms": float(
                np.percentile(latencies, 95)
            ),
            "max_ms": float(max(latencies))
        }


class FinancialGroundTruth:
    """
    Build relevance labels using structured
    financial evidence from the vector database.
    """

    def __init__(
        self,
        database_path="data/faiss_store/vectors.sqlite3",
        dataset_path="evaluation/ground_truth.json",
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ):

        self.database_path = Path(database_path)
        self.dataset_path = Path(dataset_path)
        self.model_name = model_name

        if not self.database_path.is_file():
            raise FileNotFoundError(
                "Vector database not found."
            )

        if not self.dataset_path.is_file():
            raise FileNotFoundError(
                "Ground truth dataset not found."
            )

        with self.dataset_path.open(
            "r",
            encoding="utf-8-sig"
        ) as file:

            self.questions = json.load(file)

        question_ids = [
            item["id"]
            for item in self.questions
        ]

        if len(question_ids) != len(set(question_ids)):
            raise ValueError(
                "Duplicate question IDs detected."
            )

    @staticmethod
    def matches_financial_value(
        metadata,
        question
    ):

        values = metadata.get(
            "financial_values",
            {}
        )

        return (
            metadata.get("company")
            == question["company"]

            and str(metadata.get("year"))
            == str(question["report_year"])

            and metadata.get("metric")
            == question["metric"]

            and values.get(
                str(question["target_year"])
            )
            == question["expected_value"]
        )

    def get_relevance_labels(self, question):

        sql = """
            SELECT id, metadata
            FROM chunks
            WHERE company = ?
            AND year = ?
            AND model = ?
        """

        with closing(
            sqlite3.connect(
                self.database_path.resolve().as_uri()
                + "?mode=ro",
                uri=True
            )
        ) as conn:

            rows = conn.execute(
                sql,
                (
                    question["company"],
                    str(question["report_year"]),
                    self.model_name
                )
            ).fetchall()

        relevant_ids = set()
        reference_ids = set()
        relevance_grades = {}

        for doc_id, metadata_json in rows:

            metadata = json.loads(metadata_json)

            if not self.matches_financial_value(
                metadata,
                question
            ):
                continue

            relevant_ids.add(doc_id)

            if (
                metadata.get("page")
                == question["reference_page"]
            ):

                reference_ids.add(doc_id)

                # Primary financial statement
                relevance_grades[doc_id] = 2

            else:

                # Alternative supporting evidence
                relevance_grades[doc_id] = 1

        return {
            "relevant_ids": relevant_ids,
            "reference_ids": reference_ids,
            "relevance_grades": relevance_grades
        }


if __name__ == "__main__":

    print("\nTESTING RETRIEVAL METRICS\n")

    metrics = RetrievalMetrics()

    retrieved = ["A", "B", "C", "D", "E"]
    relevant = {"B", "D"}

    precision = metrics.precision_at_k(
        retrieved,
        relevant,
        3
    )

    assert math.isclose(
        precision,
        1 / 3
    )

    print("Precision@3 test passed.")

    recall = metrics.recall_at_k(
        retrieved,
        relevant,
        3
    )

    assert math.isclose(
        recall,
        0.5
    )

    print("Recall@3 test passed.")

    hit = metrics.hit_rate_at_k(
        retrieved,
        relevant,
        3
    )

    assert hit == 1.0

    print("Hit Rate@3 test passed.")

    rr = metrics.reciprocal_rank(
        retrieved,
        relevant
    )

    assert math.isclose(
        rr,
        0.5
    )

    print("Reciprocal Rank test passed.")

    grades = {
        "B": 2,
        "D": 1
    }

    ndcg = metrics.ndcg_at_k(
        ["B", "D", "A"],
        grades,
        3
    )

    assert math.isclose(
        ndcg,
        1.0
    )

    print("NDCG test passed.")

    assert metrics.hit_rate_at_k(
        [],
        relevant,
        3
    ) == 0.0

    print("Empty retrieval test passed.")

    assert metrics.recall_at_k(
        retrieved,
        set(),
        3
    ) == 0.0

    print("Empty relevance test passed.")

    assert metrics.precision_at_k(
        ["B", "B", "B"],
        relevant,
        3
    ) == 1 / 3

    print("Duplicate retrieval test passed.")

    latency = metrics.latency_statistics(
        [10, 20, 30, 40, 50]
    )

    assert latency["mean_ms"] == 30.0
    assert latency["p50_ms"] == 30.0

    print("Latency statistics test passed.")

    print("\nAll mathematical tests passed.")

    print("\n" + "=" * 60)
    print("GROUND TRUTH VALIDATION")
    print("=" * 60)

    ground_truth = FinancialGroundTruth()

    print(
        "Total questions:",
        len(ground_truth.questions)
    )

    supported_questions = 0
    reference_questions = 0

    for question in ground_truth.questions:

        labels = ground_truth.get_relevance_labels(
            question
        )

        relevant_count = len(
            labels["relevant_ids"]
        )

        reference_count = len(
            labels["reference_ids"]
        )

        if relevant_count > 0:
            supported_questions += 1

        if reference_count > 0:
            reference_questions += 1

        print(
            f"{question['id']} | "
            f"Relevant chunks: {relevant_count} | "
            f"Reference chunks: {reference_count}"
        )

    total = len(ground_truth.questions)

    print("\n" + "=" * 60)
    print("GROUND TRUTH SUMMARY")
    print("=" * 60)

    print("Total questions:", total)

    print(
        "Questions with supporting evidence:",
        supported_questions
    )

    print(
        "Questions with reference-page evidence:",
        reference_questions
    )

    print(
        "Questions missing evidence:",
        total - supported_questions
    )

    assert total == 18, (
        "Expected 18 evaluation questions."
    )

    assert supported_questions == total, (
        "Some questions have no matching evidence."
    )

    assert reference_questions == total, (
        "Some reference pages require investigation."
    )

    print("\nGround truth validation passed.")