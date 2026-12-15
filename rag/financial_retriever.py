from langchain_core.documents import Document

from rag.financial_query_parser import FinancialQueryParser
from rag.structured_retriever import StructuredFinancialRetriever
from rag.hybrid_retriever import HybridRetriever
from rag.reranker import FinancialReranker


class FinancialRetriever:
    """
    Combine financial metadata retrieval,
    hybrid search and cross-encoder reranking.
    """

    def __init__(
        self,
        storage_path="data/faiss_store",
        candidate_k=20,
        rerank_k=10,
        rrf_k=60
    ):

        if not candidate_k >= rerank_k >= 1:
            raise ValueError(
                "Expected candidate_k >= rerank_k >= 1."
            )

        self.rerank_k = rerank_k

        self.parser = FinancialQueryParser()

        self.hybrid = HybridRetriever(
            storage_path=storage_path,
            candidate_k=candidate_k,
            rrf_k=rrf_k
        )

        self.structured = StructuredFinancialRetriever(
            storage_path=storage_path,
            model_name=(
                self.hybrid.vector_store
                .embeddings.model_name
            )
        )

        self.reranker = FinancialReranker()

    @staticmethod
    def combine_evidence(
        structured_docs,
        reranked_docs,
        top_k
    ):

        combined = []
        seen_ids = set()

        reranked_lookup = {
            doc.metadata["id"]: doc
            for doc in reranked_docs
        }

        # Prioritize exact structured matches.
        for doc in structured_docs:

            doc_id = doc.metadata["id"]

            if doc_id in seen_ids:
                continue

            metadata = dict(doc.metadata)

            if doc_id in reranked_lookup:

                semantic_metadata = (
                    reranked_lookup[doc_id].metadata
                )

                metadata["reranker_score"] = (
                    semantic_metadata.get(
                        "reranker_score"
                    )
                )

                metadata["rrf_score"] = (
                    semantic_metadata.get(
                        "rrf_score"
                    )
                )

                metadata["evidence_type"] = (
                    "structured_and_semantic"
                )

            else:

                metadata["evidence_type"] = (
                    "structured"
                )

            combined.append(
                Document(
                    page_content=doc.page_content,
                    metadata=metadata
                )
            )

            seen_ids.add(doc_id)

        # Add remaining semantic evidence.
        for doc in reranked_docs:

            doc_id = doc.metadata["id"]

            if doc_id in seen_ids:
                continue

            metadata = dict(doc.metadata)

            metadata["evidence_type"] = "semantic"

            combined.append(
                Document(
                    page_content=doc.page_content,
                    metadata=metadata
                )
            )

            seen_ids.add(doc_id)

        final_results = combined[:top_k]

        for rank, doc in enumerate(
            final_results,
            start=1
        ):

            doc.metadata["final_rank"] = rank

        return final_results

    def search(
        self,
        query,
        company=None,
        year=None,
        top_k=5
    ):

        if not query.strip():
            raise ValueError(
                "Query cannot be empty."
            )

        if top_k <= 0:
            raise ValueError(
                "top_k must be positive."
            )

        parsed = self.parser.parse(query)

        if (
            company
            and parsed.company
            and company.casefold()
            != parsed.company.casefold()
        ):
            raise ValueError(
                "Company filter conflicts "
                "with the question."
            )

        selected_company = (
            company or parsed.company
        )

        structured_results = []

        # Stage 1: Structured evidence retrieval
        if (
            parsed.query_type == "financial_kpi"
            and selected_company
            and parsed.metric
            and parsed.target_year
        ):

            structured_results = self.structured.search(
                company=selected_company,
                metric=parsed.metric,
                target_year=parsed.target_year,
                report_year=year,
                top_k=top_k
            )

        # Stage 2: Hybrid retrieval
        candidates = self.hybrid.search(
            query=query,
            company=selected_company,
            year=year,
            top_k=max(
                self.rerank_k,
                top_k
            )
        )

        # Stage 3: Cross-Encoder reranking
        reranked_results = self.reranker.rerank(
            query=query,
            documents=candidates,
            top_k=max(
                self.rerank_k,
                top_k
            ),
            min_score=None
        )

        # Stage 4: Evidence combination
        return self.combine_evidence(
            structured_docs=structured_results,
            reranked_docs=reranked_results,
            top_k=top_k
        )

    def invoke(
        self,
        query,
        company=None,
        year=None,
        top_k=5
    ):

        return self.search(
            query=query,
            company=company,
            year=year,
            top_k=top_k
        )


if __name__ == "__main__":

    retriever = FinancialRetriever()

    queries = [
        "What was Apple's bottom line in 2022?",
        "What was Microsoft's revenue in FY2023?",
        "What was Microsoft's profit after tax in 2023?",
        "What were Microsoft's annual sales in 2022?",
        "What was Tesla's consolidated net income in 2023?",
        "What were Tesla's total sales in 2022?",
        "What business risks does Apple face?"
    ]

    for query in queries:

        print("\n" + "=" * 60)
        print("QUERY:", query)

        parsed = retriever.parser.parse(query)

        print("Parsed company:", parsed.company)
        print("Parsed metric:", parsed.metric)
        print("Target year:", parsed.target_year)
        print("Query type:", parsed.query_type)

        results = retriever.search(
            query=query,
            year=2024,
            top_k=3
        )

        print("\nRETRIEVED EVIDENCE")

        for rank, doc in enumerate(results, 1):

            metadata = doc.metadata

            print("\nRank:", rank)

            print(
                "Company:",
                metadata.get("company")
            )

            print(
                "PDF page:",
                metadata.get("page")
            )

            print(
                "Evidence type:",
                metadata.get("evidence_type")
            )

            print(
                "Metric:",
                metadata.get("metric")
            )

            print(
                "Target value:",
                metadata.get("target_value")
            )

            print(
                "Content:",
                doc.page_content[:300]
            )

        assert len(results) <= 3

        ids = [
            doc.metadata["id"]
            for doc in results
        ]

        assert len(ids) == len(set(ids))

        assert results

        if parsed.company:

            assert all(
                doc.metadata["company"]
                == parsed.company
                for doc in results
            )

        if parsed.query_type == "financial_kpi":

            assert results[0].metadata.get(
                "metric"
            ) == parsed.metric

            assert results[0].metadata.get(
                "target_value"
            ) is not None

    print("\nFinancial retriever functional tests passed.")