import csv

from pathlib import Path
from statistics import mean

from evaluation.benchmark_retrievers import RetrievalBenchmark
from evaluation.results_analysis import BenchmarkAnalysis
from rag.financial_retriever import FinancialRetriever


class EnhancedRetrievalBenchmark(RetrievalBenchmark):
    """
    Extend the original retrieval benchmark
    with metadata-aware financial retrieval.
    """

    def __init__(
        self,
        storage_path="data/faiss_store",
        candidate_k=20,
        rerank_k=10,
        final_k=5
    ):

        super().__init__(
            storage_path=storage_path,
            candidate_k=candidate_k,
            rerank_k=rerank_k,
            final_k=final_k
        )

        self.financial_retriever = FinancialRetriever(
            storage_path=storage_path,
            candidate_k=candidate_k,
            rerank_k=rerank_k,
            rrf_k=60
        )

        self.strategies.append(
            "FINANCIAL_RETRIEVER"
        )

        # Preserve previous benchmark reports
        self.results_directory = Path(
            "evaluation/enhanced_results"
        )

        self.results_directory.mkdir(
            parents=True,
            exist_ok=True
        )

    def retrieve(self, strategy, question):

        if strategy == "FINANCIAL_RETRIEVER":

            return self.financial_retriever.search(
                query=question["question"],
                company=question["company"],
                year=question["report_year"],
                top_k=self.final_k
            )

        return super().retrieve(
            strategy,
            question
        )


class EnhancedBenchmarkAnalysis(BenchmarkAnalysis):
    """Analyze all five retrieval strategies."""

    def __init__(
        self,
        results_directory="evaluation/enhanced_results"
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
            "HYBRID_RERANKER",
            "FINANCIAL_RETRIEVER"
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

    def print_comparison(self, comparison):

        print("\n" + "=" * 95)
        print("ENHANCED RETRIEVAL QUALITY COMPARISON")
        print("=" * 95)

        print(
            f"{'Metric':<20}"
            f"{'FAISS':>12}"
            f"{'BM25':>12}"
            f"{'HYBRID':>12}"
            f"{'RERANKER':>14}"
            f"{'FINANCIAL':>14}"
        )

        print("-" * 90)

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
                f"{metric:<20}"
                f"{values[0]:>12.4f}"
                f"{values[1]:>12.4f}"
                f"{values[2]:>12.4f}"
                f"{values[3]:>14.4f}"
                f"{values[4]:>14.4f}"
            )

        print("\n" + "=" * 95)
        print("LATENCY COMPARISON IN MILLISECONDS")
        print("=" * 95)

        print(
            f"{'Metric':<20}"
            f"{'FAISS':>12}"
            f"{'BM25':>12}"
            f"{'HYBRID':>12}"
            f"{'RERANKER':>14}"
            f"{'FINANCIAL':>14}"
        )

        print("-" * 90)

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
                f"{metric:<20}"
                f"{values[0]:>12.2f}"
                f"{values[1]:>12.2f}"
                f"{values[2]:>12.2f}"
                f"{values[3]:>14.2f}"
                f"{values[4]:>14.2f}"
            )

    def year_wise_analysis(self):

        print("\n" + "=" * 85)
        print("FINANCIAL YEAR-WISE PERFORMANCE")
        print("=" * 85)

        years = sorted({
            row["target_year"]
            for row in self.rows
        })

        year_results = []

        for year in years:

            print(f"\nFinancial Year: {year}")

            for strategy in self.strategies:

                rows = [
                    row for row in self.rows
                    if row["strategy"] == strategy
                    and row["target_year"] == year
                ]

                summary = self.calculate_summary(
                    rows
                )

                hits = sum(
                    float(row["hit@5"])
                    for row in rows
                )

                print(
                    f"{strategy:<23} "
                    f"Hit@5: {int(hits)}/{len(rows)} | "
                    f"MRR@5: {summary['mrr@5']:.4f} | "
                    f"NDCG@5: {summary['ndcg@5']:.4f}"
                )

                year_results.append({
                    "target_year": year,
                    "strategy": strategy,
                    **summary
                })

        return year_results

    def metric_wise_analysis(self):

        print("\n" + "=" * 85)
        print("FINANCIAL KPI-WISE PERFORMANCE")
        print("=" * 85)

        metrics = sorted({
            row["metric"]
            for row in self.rows
        })

        metric_results = []

        for metric in metrics:

            print(f"\nFinancial Metric: {metric}")

            for strategy in self.strategies:

                rows = [
                    row for row in self.rows
                    if row["strategy"] == strategy
                    and row["metric"] == metric
                ]

                summary = self.calculate_summary(
                    rows
                )

                print(
                    f"{strategy:<23} "
                    f"Hit@1: {summary['hit@1']:.4f} | "
                    f"Hit@5: {summary['hit@5']:.4f} | "
                    f"MRR@5: {summary['mrr@5']:.4f}"
                )

                metric_results.append({
                    "financial_metric": metric,
                    "strategy": strategy,
                    **summary
                })

        return metric_results

    def financial_retriever_impact(self):

        previous = {
            row["question_id"]: row
            for row in self.rows
            if row["strategy"] == "HYBRID_RERANKER"
        }

        enhanced = {
            row["question_id"]: row
            for row in self.rows
            if row["strategy"] == "FINANCIAL_RETRIEVER"
        }

        improved = 0
        unchanged = 0
        degraded = 0

        recovered = 0
        regressions = 0

        impact_rows = []

        print("\n" + "=" * 85)
        print("QUESTION-LEVEL FINANCIAL RETRIEVER IMPACT")
        print("=" * 85)

        for question_id in sorted(previous):

            before = previous[question_id]
            after = enhanced[question_id]

            before_rr = float(before["rr@5"])
            after_rr = float(after["rr@5"])

            before_hit = float(before["hit@5"])
            after_hit = float(after["hit@5"])

            if after_rr > before_rr:

                status = "IMPROVED"
                improved += 1

            elif after_rr < before_rr:

                status = "DEGRADED"
                degraded += 1

            else:

                status = "UNCHANGED"
                unchanged += 1

            if before_hit == 0 and after_hit == 1:
                recovered += 1

            if before_hit == 1 and after_hit == 0:
                regressions += 1

            print(
                f"{question_id:<12} "
                f"Before: {before_rr:.4f} | "
                f"After: {after_rr:.4f} | "
                f"{status}"
            )

            impact_rows.append({
                "question_id": question_id,
                "question": before["question"],
                "company": before["company"],
                "target_year": before["target_year"],
                "metric": before["metric"],
                "previous_rr": before_rr,
                "enhanced_rr": after_rr,
                "previous_hit@5": before_hit,
                "enhanced_hit@5": after_hit,
                "status": status
            })

        print("\nIMPACT SUMMARY")

        print("Improved questions:", improved)
        print("Unchanged questions:", unchanged)
        print("Degraded questions:", degraded)
        print("Recovered missed questions:", recovered)
        print("New retrieval failures:", regressions)

        return impact_rows

    def improvement_analysis(self, comparison):

        baseline = comparison["FAISS"]

        previous = comparison["HYBRID_RERANKER"]

        enhanced = comparison["FINANCIAL_RETRIEVER"]

        metrics = [
            "precision@1",
            "precision@3",
            "recall@5",
            "hit@1",
            "hit@3",
            "hit@5",
            "mrr@5",
            "ndcg@5"
        ]

        print("\n" + "=" * 85)
        print("FINANCIAL RETRIEVER IMPROVEMENT ANALYSIS")
        print("=" * 85)

        improvement_rows = []

        for metric in metrics:

            baseline_value = baseline[metric]

            previous_value = previous[metric]

            enhanced_value = enhanced[metric]

            baseline_gain = (
                (
                    enhanced_value - baseline_value
                ) / baseline_value * 100
                if baseline_value != 0
                else None
            )

            previous_gain = (
                (
                    enhanced_value - previous_value
                ) / previous_value * 100
                if previous_value != 0
                else None
            )

            baseline_display = (
                f"{baseline_gain:+.2f}%"
                if baseline_gain is not None
                else "N/A"
            )

            previous_display = (
                f"{previous_gain:+.2f}%"
                if previous_gain is not None
                else "N/A"
            )

            print(
                f"{metric:<18} "
                f"vs FAISS: {baseline_display:>10} | "
                f"vs Reranker: {previous_display:>10}"
            )

            improvement_rows.append({
                "metric": metric,
                "faiss": baseline_value,
                "hybrid_reranker": previous_value,
                "financial_retriever": enhanced_value,
                "relative_gain_vs_faiss_pct": baseline_gain,
                "relative_gain_vs_reranker_pct": previous_gain
            })

        additional_latency = (
            enhanced["mean_ms"]
            - previous["mean_ms"]
        )

        print(
            f"\nAdditional mean latency compared "
            f"with reranker: "
            f"{additional_latency:+.2f} ms"
        )

        return improvement_rows

    def run(self):

        comparison = self.strategy_comparison()

        self.print_comparison(comparison)

        company_results = self.compare_companies()

        year_results = self.year_wise_analysis()

        metric_results = self.metric_wise_analysis()

        failures = self.analyze_failures()

        impact_rows = self.financial_retriever_impact()

        improvements = self.improvement_analysis(
            comparison
        )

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
            "year_comparison.csv",
            year_results
        )

        self.save_csv(
            "metric_comparison.csv",
            metric_results
        )

        self.save_csv(
            "financial_retriever_impact.csv",
            impact_rows
        )

        self.save_csv(
            "improvement_analysis.csv",
            improvements
        )

        self.save_csv(
            "failed_queries.csv",
            failures,
            fieldnames=list(self.rows[0].keys())
        )

        print("\nEnhanced benchmark analysis completed.")


if __name__ == "__main__":

    print("\nINITIALIZING ENHANCED BENCHMARK")

    benchmark = EnhancedRetrievalBenchmark(
        candidate_k=20,
        rerank_k=10,
        final_k=5
    )

    results = benchmark.run()

    expected_experiments = (
        len(benchmark.ground_truth.questions)
        * len(benchmark.strategies)
    )

    assert len(results) == expected_experiments

    print("\nStarting enhanced results analysis...")

    analysis = EnhancedBenchmarkAnalysis()

    analysis.run()

    print("\n" + "=" * 70)
    print("ALL ENHANCED EVALUATION STAGES COMPLETED")
    print("=" * 70)