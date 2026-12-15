import csv
import json
import random

from pathlib import Path
from time import perf_counter

from evaluation.retrieval_metrics import (
    RetrievalMetrics,
    FinancialGroundTruth
)

from rag.hybrid_retriever import HybridRetriever
from rag.reranker import FinancialReranker


class RetrievalBenchmark:
    """
    Compare four retrieval strategies using
    financial ground truth questions.
    """

    def __init__(
        self,
        storage_path="data/faiss_store",
        candidate_k=20,
        rerank_k=10,
        final_k=5
    ):

        if not candidate_k >= rerank_k >= final_k >= 5:
            raise ValueError(
                "Expected candidate_k >= rerank_k "
                ">= final_k >= 5."
            )

        self.final_k = final_k
        self.rerank_k = rerank_k

        self.hybrid = HybridRetriever(
            storage_path=storage_path,
            candidate_k=candidate_k,
            rrf_k=60
        )

        self.faiss = self.hybrid.vector_store

        self.bm25 = self.hybrid.bm25_retriever

        self.reranker = FinancialReranker()

        self.metrics = RetrievalMetrics()

        self.ground_truth = FinancialGroundTruth(
            database_path=str(
                Path(storage_path) / "vectors.sqlite3"
            ),
            model_name=self.faiss.embeddings.model_name
        )

        self.results_directory = Path(
            "evaluation/results"
        )

        self.results_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        self.strategies = [
            "FAISS",
            "BM25",
            "HYBRID",
            "HYBRID_RERANKER"
        ]

    def retrieve(self, strategy, question):

        query = question["question"]
        company = question["company"]
        year = question["report_year"]

        if strategy == "FAISS":

            return self.faiss.search(
                query=query,
                company=company,
                year=year,
                top_k=self.final_k
            )

        if strategy == "BM25":

            return self.bm25.search(
                query=query,
                company=company,
                year=year,
                top_k=self.final_k
            )

        if strategy == "HYBRID":

            return self.hybrid.search(
                query=query,
                company=company,
                year=year,
                top_k=self.final_k
            )

        if strategy == "HYBRID_RERANKER":

            candidates = self.hybrid.search(
                query=query,
                company=company,
                year=year,
                top_k=self.rerank_k
            )

            return self.reranker.rerank(
                query=query,
                documents=candidates,
                top_k=self.final_k,
                min_score=None
            )

        raise ValueError(
            f"Unknown retrieval strategy: {strategy}"
        )

    def warm_up(self):
        """Exclude initial model inference from timing."""

        print("\nWarming up retrieval models...")

        sample = self.ground_truth.questions[0]

        for strategy in self.strategies:

            self.retrieve(
                strategy,
                sample
            )

            print(f"{strategy} ready.")

    def evaluate_question(
        self,
        strategy,
        question,
        labels
    ):

        # Measure retrieval time
        start = perf_counter()

        documents = self.retrieve(
            strategy,
            question
        )

        latency_ms = (
            perf_counter() - start
        ) * 1000

        retrieved_ids = [
            doc.metadata["id"]
            for doc in documents
        ]

        relevant_ids = labels["relevant_ids"]

        reference_ids = labels["reference_ids"]

        relevance_grades = labels[
            "relevance_grades"
        ]

        result = {
            "question_id": question["id"],
            "company": question["company"],
            "report_year": question["report_year"],
            "target_year": question["target_year"],
            "question": question["question"],
            "metric": question["metric"],
            "expected_value": question["expected_value"],
            "strategy": strategy,
            "retrieved_count": len(documents),
            "relevant_count": len(relevant_ids),
            "latency_ms": round(latency_ms, 4)
        }

        # Precision, Recall and Hit Rate
        for k in [1, 3, 5]:

            result[f"precision@{k}"] = (
                self.metrics.precision_at_k(
                    retrieved_ids,
                    relevant_ids,
                    k
                )
            )

            result[f"recall@{k}"] = (
                self.metrics.recall_at_k(
                    retrieved_ids,
                    relevant_ids,
                    k
                )
            )

            result[f"hit@{k}"] = (
                self.metrics.hit_rate_at_k(
                    retrieved_ids,
                    relevant_ids,
                    k
                )
            )

            result[f"reference_hit@{k}"] = (
                self.metrics.hit_rate_at_k(
                    retrieved_ids,
                    reference_ids,
                    k
                )
            )

        # Reciprocal rank
        result["rr@5"] = (
            self.metrics.reciprocal_rank(
                retrieved_ids,
                relevant_ids,
                k=5
            )
        )

        # Graded ranking quality
        result["ndcg@5"] = (
            self.metrics.ndcg_at_k(
                retrieved_ids,
                relevance_grades,
                k=5
            )
        )

        # First relevant position
        result["first_relevant_rank"] = next(
            (
                rank
                for rank, doc_id in enumerate(
                    retrieved_ids,
                    start=1
                )
                if doc_id in relevant_ids
            ),
            None
        )

        result["retrieved_pages"] = ",".join(
            str(doc.metadata.get("page"))
            for doc in documents
        )

        result["retrieved_ids"] = json.dumps(
            retrieved_ids
        )

        # Detailed evidence for manual inspection
        evidence = []

        for rank, document in enumerate(
            documents,
            start=1
        ):

            metadata = document.metadata
            doc_id = metadata["id"]

            evidence.append({
                "rank": rank,
                "document_id": doc_id,
                "company": metadata.get("company"),
                "page": metadata.get("page"),
                "source_file": metadata.get("source_file"),
                "metric": metadata.get("metric"),
                "financial_values": metadata.get(
                    "financial_values",
                    {}
                ),
                "relevant": doc_id in relevant_ids,
                "reference_page_match": (
                    doc_id in reference_ids
                ),
                "relevance_grade": (
                    relevance_grades.get(doc_id, 0)
                ),
                "retrieval_score": metadata.get(
                    "score"
                ),
                "reranker_score": metadata.get(
                    "reranker_score"
                ),
                "content": document.page_content
            })

        return result, evidence

    def run(self):

        print("\n" + "=" * 65)
        print("FINSIGHT AI RETRIEVAL BENCHMARK")
        print("=" * 65)

        print(
            "Stored vectors:",
            self.faiss.count()
        )

        questions = self.ground_truth.questions

        print("Total questions:", len(questions))
        print("Strategies:", len(self.strategies))

        total_experiments = (
            len(questions) * len(self.strategies)
        )

        print(
            "Total experiments:",
            total_experiments
        )

        if self.faiss.count() == 0:
            raise RuntimeError(
                "Vector database is empty."
            )

        # Precompute labels outside retrieval timing
        labels_by_question = {}

        for question in questions:

            labels = (
                self.ground_truth.get_relevance_labels(
                    question
                )
            )

            if not labels["relevant_ids"]:
                raise ValueError(
                    f"Missing evidence for {question['id']}"
                )

            labels_by_question[question["id"]] = labels

        self.warm_up()

        results = []
        detailed_results = []

        experiments = [
            (question, strategy)
            for question in questions
            for strategy in self.strategies
        ]

        # Reproducible randomized execution order
        random.Random(42).shuffle(experiments)

        benchmark_start = perf_counter()

        print("\nStarting experiments...\n")

        for index, (question, strategy) in enumerate(
            experiments,
            start=1
        ):

            labels = labels_by_question[
                question["id"]
            ]

            result, evidence = self.evaluate_question(
                strategy=strategy,
                question=question,
                labels=labels
            )

            results.append(result)

            detailed_results.append({
                "question_id": question["id"],
                "strategy": strategy,
                "question": question["question"],
                "expected_value": question["expected_value"],
                "evidence": evidence
            })

            print(
                f"[{index:02d}/{total_experiments}] "
                f"{strategy:17s} | "
                f"{question['id']:10s} | "
                f"Hit@3: {result['hit@3']:.0f} | "
                f"RR@5: {result['rr@5']:.3f} | "
                f"Time: {result['latency_ms']:.2f} ms"
            )

        total_time = (
            perf_counter() - benchmark_start
        )

        self.save_results(
            results,
            detailed_results
        )

        print("\n" + "=" * 65)
        print("BENCHMARK COMPLETED")
        print("=" * 65)

        print("Experiments completed:", len(results))

        print(
            f"Benchmark time: {total_time:.2f} seconds"
        )

        print(
            "Results directory:",
            self.results_directory
        )

        assert len(results) == total_experiments

        for strategy in self.strategies:

            count = sum(
                row["strategy"] == strategy
                for row in results
            )

            assert count == len(questions)

        print("Benchmark validation passed.")

        return results

    def save_results(
        self,
        results,
        detailed_results
    ):

        csv_path = (
            self.results_directory
            / "benchmark_results.csv"
        )

        json_path = (
            self.results_directory
            / "detailed_results.json"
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
                detailed_results,
                file,
                indent=2,
                ensure_ascii=False
            )

        print("\nSaved:", csv_path)
        print("Saved:", json_path)


if __name__ == "__main__":

    benchmark = RetrievalBenchmark(
        candidate_k=20,
        rerank_k=10,
        final_k=5
    )

    benchmark.run()