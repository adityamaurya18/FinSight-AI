import csv

from pathlib import Path
from statistics import mean
from collections import Counter

from evaluation.retrieval_metrics import RetrievalMetrics


class BenchmarkAnalysis:

    def __init__(
        self,
        results_directory="evaluation/results"
    ):

        self.results_directory = Path(
            results_directory
        )

        self.input_file = (
            self.results_directory
            / "benchmark_results.csv"
        )

        self.strategies = [
            "FAISS",
            "BM25",
            "HYBRID",
            "HYBRID_RERANKER"
        ]

        self.metric_names = [
            "precision@1",
            "precision@3",
            "precision@5",
            "recall@1",
            "recall@3",
            "recall@5",
            "hit@1",
            "hit@3",
            "hit@5",
            "reference_hit@1",
            "reference_hit@3",
            "reference_hit@5",
            "rr@5",
            "ndcg@5"
        ]

        self.rows = self.load_results()

    def load_results(self):

        if not self.input_file.is_file():
            raise FileNotFoundError(
                "Run benchmark_retrievers.py first."
            )

        with self.input_file.open(
            "r",
            encoding="utf-8-sig"
        ) as file:

            reader = csv.DictReader(file)

            rows = list(reader)

        if not rows:
            raise ValueError(
                "Benchmark results are empty."
            )

        pairs = [
            (row["question_id"], row["strategy"])
            for row in rows
        ]

        if len(pairs) != len(set(pairs)):
            raise ValueError(
                "Duplicate experiments detected."
            )

        question_ids = {
            row["question_id"]
            for row in rows
        }

        expected_pairs = {
            (qid, strategy)
            for qid in question_ids
            for strategy in self.strategies
        }

        if set(pairs) != expected_pairs:
            raise ValueError(
                "Incomplete benchmark results."
            )

        return rows

    def calculate_summary(self, rows):

        if not rows:
            raise ValueError("No experiment rows.")

        summary = {}

        for metric in self.metric_names:

            values = [
                float(row[metric])
                for row in rows
            ]

            output_name = (
                "mrr@5"
                if metric == "rr@5"
                else metric
            )

            summary[output_name] = mean(values)

        latencies = [
            float(row["latency_ms"])
            for row in rows
        ]

        latency_stats = (
            RetrievalMetrics.latency_statistics(
                latencies
            )
        )

        summary.update(latency_stats)

        summary["questions"] = len(rows)

        return summary

    def strategy_comparison(self):

        comparison = {}

        for strategy in self.strategies:

            rows = [
                row for row in self.rows
                if row["strategy"] == strategy
            ]

            comparison[strategy] = (
                self.calculate_summary(rows)
            )

        return comparison

    def print_comparison(self, comparison):

        print("\n" + "=" * 90)
        print("RETRIEVAL QUALITY COMPARISON")
        print("=" * 90)

        print(
            f"{'Metric':<23}"
            f"{'FAISS':>13}"
            f"{'BM25':>13}"
            f"{'HYBRID':>13}"
            f"{'RERANKER':>15}"
        )

        print("-" * 80)

        metrics = [
            "precision@1",
            "precision@3",
            "precision@5",
            "recall@1",
            "recall@3",
            "recall@5",
            "hit@1",
            "hit@3",
            "hit@5",
            "reference_hit@1",
            "reference_hit@3",
            "reference_hit@5",
            "mrr@5",
            "ndcg@5"
        ]

        for metric in metrics:

            values = [
                comparison[strategy][metric]
                for strategy in self.strategies
            ]

            print(
                f"{metric:<23}"
                f"{values[0]:>13.4f}"
                f"{values[1]:>13.4f}"
                f"{values[2]:>13.4f}"
                f"{values[3]:>15.4f}"
            )

        print("\n" + "=" * 90)
        print("LATENCY COMPARISON IN MILLISECONDS")
        print("=" * 90)

        print(
            f"{'Metric':<23}"
            f"{'FAISS':>13}"
            f"{'BM25':>13}"
            f"{'HYBRID':>13}"
            f"{'RERANKER':>15}"
        )

        print("-" * 80)

        for metric in [
            "mean_ms",
            "p50_ms",
            "p95_ms",
            "max_ms"
        ]:

            values = [
                comparison[strategy][metric]
                for strategy in self.strategies
            ]

            print(
                f"{metric:<23}"
                f"{values[0]:>13.2f}"
                f"{values[1]:>13.2f}"
                f"{values[2]:>13.2f}"
                f"{values[3]:>15.2f}"
            )

    def compare_companies(self):

        print("\n" + "=" * 80)
        print("COMPANY-WISE HIT RATE@3")
        print("=" * 80)

        companies = sorted({
            row["company"]
            for row in self.rows
        })

        company_results = []

        for company in companies:

            print(f"\n{company}")

            for strategy in self.strategies:

                rows = [
                    row for row in self.rows
                    if row["company"] == company
                    and row["strategy"] == strategy
                ]

                summary = self.calculate_summary(
                    rows
                )

                print(
                    f"{strategy:<20} "
                    f"Hit@3: {summary['hit@3']:.4f} | "
                    f"MRR@5: {summary['mrr@5']:.4f}"
                )

                company_results.append({
                    "company": company,
                    "strategy": strategy,
                    **summary
                })

        return company_results

    def analyze_failures(self):

        failures = [
            row for row in self.rows
            if float(row["hit@5"]) == 0
        ]

        print("\n" + "=" * 80)
        print("FAILURE ANALYSIS")
        print("=" * 80)

        failure_counts = Counter(
            row["strategy"]
            for row in failures
        )

        for strategy in self.strategies:

            print(
                f"{strategy:<20} "
                f"Missed queries@5: "
                f"{failure_counts[strategy]}"
            )

        print(
            "\nTotal failed retrieval experiments:",
            len(failures)
        )

        return failures

    def compare_reranking(self):

        hybrid_rows = {
            row["question_id"]: row
            for row in self.rows
            if row["strategy"] == "HYBRID"
        }

        reranked_rows = {
            row["question_id"]: row
            for row in self.rows
            if row["strategy"] == "HYBRID_RERANKER"
        }

        improved = 0
        unchanged = 0
        degraded = 0

        for question_id, before in hybrid_rows.items():

            after = reranked_rows[question_id]

            before_rr = float(before["rr@5"])
            after_rr = float(after["rr@5"])

            if after_rr > before_rr:
                improved += 1

            elif after_rr < before_rr:
                degraded += 1

            else:
                unchanged += 1

        print("\n" + "=" * 80)
        print("RERANKING IMPACT ON RECIPROCAL RANK@5")
        print("=" * 80)

        print("Improved questions:", improved)
        print("Unchanged questions:", unchanged)
        print("Degraded questions:", degraded)

    def identify_best(self, comparison):

        print("\n" + "=" * 80)
        print("BEST STRATEGY BY METRIC")
        print("=" * 80)

        quality_metrics = [
            "precision@1",
            "recall@5",
            "hit@3",
            "hit@5",
            "mrr@5",
            "ndcg@5",
            "reference_hit@3"
        ]

        for metric in quality_metrics:

            best_score = max(
                comparison[s][metric]
                for s in self.strategies
            )

            winners = [
                strategy
                for strategy in self.strategies
                if abs(
                    comparison[strategy][metric]
                    - best_score
                ) < 1e-10
            ]

            print(
                f"{metric:<20} "
                f"{', '.join(winners)} "
                f"({best_score:.4f})"
            )

        fastest = min(
            self.strategies,
            key=lambda s: comparison[s]["mean_ms"]
        )

        print(
            f"\nFastest strategy: {fastest}"
        )

        print(
            f"Mean latency: "
            f"{comparison[fastest]['mean_ms']:.2f} ms"
        )

    def save_csv(
        self,
        filename,
        rows,
        fieldnames=None
    ):

        output_path = (
            self.results_directory / filename
        )

        if fieldnames is None:
            fieldnames = list(rows[0].keys())

        with output_path.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()
            writer.writerows(rows)

        print("Saved:", output_path)

    def run(self):

        comparison = self.strategy_comparison()

        self.print_comparison(comparison)

        company_results = self.compare_companies()

        failures = self.analyze_failures()

        self.compare_reranking()

        self.identify_best(comparison)

        summary_rows = [
            {
                "strategy": strategy,
                **comparison[strategy]
            }
            for strategy in self.strategies
        ]

        print("\nEXPORTED REPORTS")

        self.save_csv(
            "strategy_comparison.csv",
            summary_rows
        )

        self.save_csv(
            "company_comparison.csv",
            company_results
        )

        self.save_csv(
            "failed_queries.csv",
            failures,
            fieldnames=list(self.rows[0].keys())
        )

        print("\nResults analysis completed successfully.")


if __name__ == "__main__":

    analysis = BenchmarkAnalysis()

    analysis.run()