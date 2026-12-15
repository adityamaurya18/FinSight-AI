import csv
import json
import sqlite3

from pathlib import Path
from time import perf_counter
from statistics import mean
from contextlib import closing

import numpy as np

from rag.financial_retriever import FinancialRetriever


class HoldoutEvaluation:
    """
    Evaluate financial retrieval on previously
    unbenchmarked financial metrics.

    Expected values are used exclusively for evaluation.
    """

    def __init__(self):

        self.dataset_path = Path(
            "evaluation/holdout_ground_truth.json"
        )

        self.database_path = Path(
            "data/faiss_store/vectors.sqlite3"
        )

        self.output_directory = Path(
            "evaluation/holdout_results"
        )

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        if not self.dataset_path.exists():
            raise FileNotFoundError(
                "Holdout dataset missing."
            )

        if not self.database_path.exists():
            raise FileNotFoundError(
                "Vector database missing."
            )

        with self.dataset_path.open(
            "r",
            encoding="utf-8-sig"
        ) as file:

            self.questions = json.load(file)

        ids = [
            item["id"]
            for item in self.questions
        ]

        if len(ids) != len(set(ids)):
            raise ValueError(
                "Duplicate evaluation question IDs."
            )

        if len(self.questions) != 18:
            raise ValueError(
                "Expected 18 holdout questions."
            )

        self.retriever = FinancialRetriever(
            candidate_k=20,
            rerank_k=10,
            rrf_k=60
        )

    @staticmethod
    def is_relevant(metadata, question):

        values = metadata.get(
            "financial_values",
            {}
        )

        return (
            metadata.get("company")
            == question["company"]

            and metadata.get("metric")
            == question["metric"]

            and values.get(
                str(question["target_year"])
            )
            == question["expected_value"]
        )

    def verify_evidence_availability(self):

        print("\n" + "=" * 70)
        print("HOLDOUT EVIDENCE AVAILABILITY")
        print("=" * 70)

        availability = {}

        uri = (
            self.database_path.resolve().as_uri()
            + "?mode=ro"
        )

        with closing(
            sqlite3.connect(uri, uri=True)
        ) as conn:

            rows = conn.execute(
                """
                SELECT id, metadata
                FROM chunks
                WHERE model = ?
                """,
                (
                    self.retriever.hybrid
                    .vector_store.embeddings.model_name,
                )
            ).fetchall()

        metadata_list = [
            (doc_id, json.loads(metadata))
            for doc_id, metadata in rows
        ]

        for question in self.questions:

            relevant_ids = set()
            reference_ids = set()

            for doc_id, metadata in metadata_list:

                if self.is_relevant(
                    metadata,
                    question
                ):

                    relevant_ids.add(doc_id)

                    if (
                        metadata.get("page")
                        == question["reference_page"]
                    ):
                        reference_ids.add(doc_id)

            availability[question["id"]] = {
                "relevant_ids": relevant_ids,
                "reference_ids": reference_ids
            }

            print(
                f"{question['id']} | "
                f"{question['company']:<10} | "
                f"Evidence: {len(relevant_ids)} | "
                f"Reference: {len(reference_ids)}"
            )

        return availability

    def evaluate_question(
        self,
        question,
        labels
    ):

        query = question["question"]

        parsed = self.retriever.parser.parse(
            query
        )

        start_time = perf_counter()

        # No company or report-year filter supplied
        documents = self.retriever.search(
            query=query,
            top_k=5
        )

        latency = (
            perf_counter() - start_time
        ) * 1000

        relevant_ids = labels["relevant_ids"]
        reference_ids = labels["reference_ids"]

        retrieved_ids = [
            doc.metadata["id"]
            for doc in documents
        ]

        relevant_positions = [
            rank
            for rank, doc_id in enumerate(
                retrieved_ids,
                start=1
            )
            if doc_id in relevant_ids
        ]

        first_rank = (
            relevant_positions[0]
            if relevant_positions
            else None
        )

        result = {

            "question_id": question["id"],

            "question": query,

            "company": question["company"],

            "metric": question["metric"],

            "target_year": question["target_year"],

            "expected_value": question["expected_value"],

            "parsed_company": parsed.company,

            "parsed_metric": parsed.metric,

            "parsed_year": parsed.target_year,

            "query_type": parsed.query_type,

            "company_correct": int(
                parsed.company
                == question["company"]
            ),

            "metric_correct": int(
                parsed.metric
                == question["metric"]
            ),

            "year_correct": int(
                parsed.target_year
                == question["target_year"]
            ),

            "evidence_available": int(
                bool(relevant_ids)
            ),

            "relevant_count": len(relevant_ids),

            "first_relevant_rank": first_rank,

            "rr@5": (
                1 / first_rank
                if first_rank
                else 0.0
            ),

            "latency_ms": round(latency, 3)
        }

        for k in [1, 3, 5]:

            retrieved = set(
                retrieved_ids[:k]
            )

            hits = len(
                retrieved.intersection(
                    relevant_ids
                )
            )

            reference_hits = len(
                retrieved.intersection(
                    reference_ids
                )
            )

            result[f"hit@{k}"] = int(
                hits > 0
            )

            result[f"reference_hit@{k}"] = int(
                reference_hits > 0
            )

            result[f"precision@{k}"] = (
                hits / k
            )

            result[f"recall@{k}"] = (
                hits / len(relevant_ids)
                if relevant_ids
                else None
            )

        # Investigate conflicting structured values
        candidate_values = set()

        for document in documents:

            metadata = document.metadata

            if (
                metadata.get("company")
                != question["company"]
            ):
                continue

            if (
                metadata.get("metric")
                != question["metric"]
            ):
                continue

            value = metadata.get(
                "financial_values",
                {}
            ).get(
                str(question["target_year"])
            )

            if value is not None:
                candidate_values.add(value)

        result["candidate_values"] = json.dumps(
            sorted(candidate_values)
        )

        result["potential_conflict"] = int(
            len(candidate_values) > 1
        )

        result["retrieved_pages"] = ",".join(
            str(doc.metadata.get("page"))
            for doc in documents
        )

        if not relevant_ids:

            result["status"] = (
                "NO_STRUCTURED_EVIDENCE"
            )

        elif not result["hit@5"]:

            result["status"] = (
                "RETRIEVAL_MISS"
            )

        elif result["potential_conflict"]:

            result["status"] = (
                "HIT_WITH_POTENTIAL_CONFLICT"
            )

        else:

            result["status"] = "PASS"

        return result

    @staticmethod
    def print_summary(results):

        print("\n" + "=" * 75)
        print("HOLDOUT EVALUATION SUMMARY")
        print("=" * 75)

        total = len(results)

        supported = [
            row for row in results
            if row["evidence_available"]
        ]

        print("Total questions:", total)

        print(
            "Questions with structured evidence:",
            len(supported)
        )

        print(
            "Missing structured evidence:",
            total - len(supported)
        )

        print("\nQUERY PARSING ACCURACY")

        for metric in [
            "company_correct",
            "metric_correct",
            "year_correct"
        ]:

            score = mean(
                row[metric]
                for row in results
            )

            print(
                f"{metric:<25}: {score:.2%}"
            )

        print("\nEND-TO-END STRUCTURED EVIDENCE RETRIEVAL")

        for metric in [
            "precision@1",
            "precision@3",
            "precision@5",
            "hit@1",
            "hit@3",
            "hit@5",
            "reference_hit@1",
            "reference_hit@3",
            "reference_hit@5",
            "rr@5"
        ]:

            score = mean(
                row[metric]
                for row in results
            )

            name = (
                "MRR@5"
                if metric == "rr@5"
                else metric
            )

            print(
                f"{name:<25}: {score:.4f}"
            )

        if supported:

            print("\nSUPPORTED QUESTIONS ONLY")

            for metric in [
                "recall@1",
                "recall@3",
                "recall@5",
                "hit@1",
                "hit@3",
                "hit@5"
            ]:

                value = mean(
                    row[metric]
                    for row in supported
                )

                print(
                    f"{metric:<25}: {value:.4f}"
                )

        latencies = [
            row["latency_ms"]
            for row in results
        ]

        print("\nLATENCY ANALYSIS")

        print(
            f"Mean latency: "
            f"{mean(latencies):.2f} ms"
        )

        print(
            f"P50 latency: "
            f"{np.percentile(latencies, 50):.2f} ms"
        )

        print(
            f"P95 latency: "
            f"{np.percentile(latencies, 95):.2f} ms"
        )

        print("\nFINANCIAL METRIC-WISE ANALYSIS")

        metrics = sorted({
            row["metric"]
            for row in results
        })

        for metric in metrics:

            subset = [
                row for row in results
                if row["metric"] == metric
            ]

            hits = sum(
                row["hit@5"]
                for row in subset
            )

            print(
                f"{metric:<30}: "
                f"{hits}/{len(subset)}"
            )

        print("\nCOMPANY-WISE ANALYSIS")

        companies = sorted({
            row["company"]
            for row in results
        })

        for company in companies:

            subset = [
                row for row in results
                if row["company"] == company
            ]

            hits = sum(
                row["hit@5"]
                for row in subset
            )

            print(
                f"{company:<20}: "
                f"{hits}/{len(subset)}"
            )

        print("\nPOTENTIAL NUMERICAL CONFLICTS")

        conflicts = [
            row for row in results
            if row["potential_conflict"]
        ]

        print(
            "Questions with multiple candidate values:",
            len(conflicts)
        )

        for row in conflicts:

            print(
                f"{row['question_id']} | "
                f"{row['company']} | "
                f"{row['metric']} | "
                f"{row['candidate_values']}"
            )

        print("\nFAILURE ANALYSIS")

        failures = [
            row for row in results
            if not row["hit@5"]
        ]

        print(
            "Total unsuccessful questions:",
            len(failures)
        )

        for row in failures:

            print(
                f"\n{row['question_id']} | "
                f"{row['status']}"
            )

            print(
                "Question:",
                row["question"]
            )

            print(
                "Parsed metric:",
                row["parsed_metric"]
            )

            print(
                "Expected value:",
                row["expected_value"]
            )

            print(
                "Retrieved candidate values:",
                row["candidate_values"]
            )

    def challenge_tests(self):

        print("\n" + "=" * 75)
        print("CHALLENGE QUERY DIAGNOSTICS")
        print("=" * 75)

        challenges = [
            {
                "question": (
                    "What was Google's revenue in 2024?"
                ),
                "category": "Unsupported company"
            },
            {
                "question": (
                    "What was Apple's revenue in 2030?"
                ),
                "category": "Unavailable year"
            },
            {
                "question": (
                    "What was Tesla's revenue in 2015?"
                ),
                "category": "Unavailable year"
            },
            {
                "question": (
                    "Compare Apple and Microsoft "
                    "operating income in 2024."
                ),
                "category": "Multi-company comparison"
            },
            {
                "question": (
                    "What was Tesla's automotive "
                    "revenue in 2024?"
                ),
                "category": "Segment-specific metric"
            },
            {
                "question": (
                    "Why did Microsoft's operating "
                    "income increase in 2024?"
                ),
                "category": "Explanatory reasoning"
            }
        ]

        diagnostics = []

        for challenge in challenges:

            query = challenge["question"]

            parsed = self.retriever.parser.parse(
                query
            )

            results = self.retriever.search(
                query=query,
                top_k=3
            )

            companies = sorted({
                doc.metadata.get("company", "")
                for doc in results
            })

            print("\nQuestion:", query)
            print("Category:", challenge["category"])
            print("Parsed company:", parsed.company)
            print("Parsed year:", parsed.target_year)
            print("Parsed metric:", parsed.metric)
            print("Query type:", parsed.query_type)
            print("Documents returned:", len(results))
            print("Retrieved companies:", companies)

            diagnostics.append({
                "question": query,
                "category": challenge["category"],
                "parsed_company": parsed.company,
                "parsed_year": parsed.target_year,
                "parsed_metric": parsed.metric,
                "query_type": parsed.query_type,
                "returned_documents": len(results),
                "retrieved_companies": companies,
                "evidence": [
                    {
                        "company": doc.metadata.get(
                            "company"
                        ),
                        "page": doc.metadata.get(
                            "page"
                        ),
                        "content": doc.page_content
                    }
                    for doc in results
                ]
            })

        return diagnostics

    def save_results(
        self,
        results,
        diagnostics
    ):

        csv_path = (
            self.output_directory
            / "holdout_results.csv"
        )

        json_path = (
            self.output_directory
            / "challenge_diagnostics.json"
        )

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=results[0].keys()
            )

            writer.writeheader()
            writer.writerows(results)

        with json_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                diagnostics,
                file,
                indent=2,
                ensure_ascii=False
            )

        print("\nSaved:", csv_path)
        print("Saved:", json_path)

    def run(self):

        labels = self.verify_evidence_availability()

        print("\nWarming up retrieval system...")

        self.retriever.search(
            query="What was Apple's revenue in 2024?",
            top_k=5
        )

        results = []

        print("\nRUNNING HOLDOUT EXPERIMENTS\n")

        for index, question in enumerate(
            self.questions,
            start=1
        ):

            result = self.evaluate_question(
                question=question,
                labels=labels[question["id"]]
            )

            results.append(result)

            print(
                f"[{index:02d}/{len(self.questions)}] "
                f"{question['id']} | "
                f"{question['company']:<10} | "
                f"Hit@5: {result['hit@5']} | "
                f"RR@5: {result['rr@5']:.3f} | "
                f"{result['status']}"
            )

        self.print_summary(results)

        diagnostics = self.challenge_tests()

        self.save_results(
            results,
            diagnostics
        )

        assert len(results) == 18
        assert len(diagnostics) == 6

        print("\nHoldout evaluation execution completed.")


if __name__ == "__main__":

    evaluation = HoldoutEvaluation()

    evaluation.run()