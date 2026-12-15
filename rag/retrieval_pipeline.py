from time import perf_counter
from dataclasses import dataclass

from langchain_core.documents import Document

from rag.hybrid_retriever import HybridRetriever
from rag.reranker import FinancialReranker


@dataclass
class RetrievalResult:
    """Structured output of the retrieval pipeline."""

    query: str
    hybrid_documents: list[Document]
    final_documents: list[Document]
    context: str
    retrieval_time_ms: float
    reranking_time_ms: float
    total_time_ms: float
    insufficient_evidence: bool


class AdvancedRetrievalPipeline:
    """
    Financial retrieval pipeline combining:

    1. FAISS semantic retrieval
    2. BM25 keyword retrieval
    3. Reciprocal Rank Fusion
    4. Cross-Encoder reranking
    5. Optional relevance filtering
    6. Source-aware context generation
    """

    def __init__(
        self,
        storage_path="data/faiss_store",
        candidate_k=20,
        rerank_k=10,
        final_k=3,
        rrf_k=60,
        min_score=None
    ):

        if not (
            candidate_k >= rerank_k >= final_k >= 1
        ):
            raise ValueError(
                "Expected candidate_k >= rerank_k "
                ">= final_k >= 1."
            )

        self.candidate_k = candidate_k
        self.rerank_k = rerank_k
        self.final_k = final_k
        self.min_score = min_score

        self.retriever = HybridRetriever(
            storage_path=storage_path,
            candidate_k=candidate_k,
            rrf_k=rrf_k
        )

        self.reranker = FinancialReranker()

    @staticmethod
    def build_context(
        documents: list[Document]
    ) -> str:

        context_blocks = []

        for index, document in enumerate(
            documents,
            start=1
        ):

            metadata = document.metadata

            company = metadata.get(
                "company", "Unknown"
            )

            year = metadata.get(
                "year", "Unknown"
            )

            source_file = metadata.get(
                "source_file", "Unknown"
            )

            page = metadata.get(
                "page", "Unavailable"
            )

            block = (
                f"[Source {index}]\n"
                f"Company: {company}\n"
                f"Financial Year: {year}\n"
                f"Document: {source_file}\n"
                f"Page: {page}\n"
                f"Content: {document.page_content}"
            )

            context_blocks.append(block)

        return "\n\n".join(context_blocks)

    def retrieve(
        self,
        query: str,
        company=None,
        year=None
    ) -> RetrievalResult:

        if not query.strip():
            raise ValueError(
                "Query cannot be empty."
            )

        total_start = perf_counter()

        # Stage 1: Hybrid retrieval
        retrieval_start = perf_counter()

        hybrid_documents = self.retriever.search(
            query=query,
            company=company,
            year=year,
            top_k=self.rerank_k
        )

        retrieval_time = (
            perf_counter() - retrieval_start
        ) * 1000

        # Stage 2: Cross-Encoder reranking
        reranking_start = perf_counter()

        final_documents = self.reranker.rerank(
            query=query,
            documents=hybrid_documents,
            top_k=self.final_k,
            min_score=self.min_score
        )

        reranking_time = (
            perf_counter() - reranking_start
        ) * 1000

        # Stage 3: Build source-aware context
        context = self.build_context(
            final_documents
        )

        # Stage 4: Detect absence of retained evidence
        insufficient_evidence = (
            len(final_documents) == 0
        )

        total_time = (
            perf_counter() - total_start
        ) * 1000

        return RetrievalResult(
            query=query,
            hybrid_documents=hybrid_documents,
            final_documents=final_documents,
            context=context,
            retrieval_time_ms=round(
                retrieval_time, 2
            ),
            reranking_time_ms=round(
                reranking_time, 2
            ),
            total_time_ms=round(
                total_time, 2
            ),
            insufficient_evidence=insufficient_evidence
        )

    def invoke(
        self,
        query: str,
        company=None,
        year=None,
        top_k=None
    ) -> list[Document]:

        if top_k is not None:
            if not 1 <= top_k <= self.final_k:
                raise ValueError(
                    "top_k must be between 1 "
                    "and configured final_k."
                )

        result = self.retrieve(
            query=query,
            company=company,
            year=year
        )

        return result.final_documents[:top_k]


if __name__ == "__main__":

    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as test_path:

        print("\nInitializing retrieval pipeline...\n")

        pipeline = AdvancedRetrievalPipeline(
            storage_path=test_path,
            candidate_k=20,
            rerank_k=10,
            final_k=3,
            rrf_k=60,
            min_score=None
        )

        documents = [
            Document(
                page_content=(
                    "The EBITDA margin increased "
                    "to 25.5% in FY2024."
                ),
                metadata={"page": 10}
            ),
            Document(
                page_content=(
                    "The company's net income "
                    "increased by 25 percent."
                ),
                metadata={"page": 15}
            ),
            Document(
                page_content=(
                    "Total revenue reached "
                    "50000 crore in FY2024."
                ),
                metadata={"page": 20}
            ),
            Document(
                page_content=(
                    "The organization hired "
                    "500 new employees."
                ),
                metadata={"page": 25}
            ),
            Document(
                page_content=(
                    "Operating cash flow improved "
                    "due to better working capital."
                ),
                metadata={"page": 30}
            ),
            Document(
                page_content=(
                    "The company's financial profit "
                    "grew by 25 percent compared "
                    "with the previous year."
                ),
                metadata={"page": 35}
            ),
            Document(
                page_content=(
                    "The company opened five "
                    "new regional offices."
                ),
                metadata={"page": 40}
            ),
            Document(
                page_content=(
                    "Total liabilities decreased "
                    "by 12 percent."
                ),
                metadata={"page": 45}
            )
        ]

        store = pipeline.retriever.vector_store

        inserted = store.upload_chunks(
            chunks=documents,
            company="DemoCorp",
            year=2024,
            source_file="2024_DemoCorp.pdf"
        )

        print("Inserted documents:", inserted)

        # Additional company for filter testing
        store.upload_chunks(
            chunks=[
                Document(
                    page_content=(
                        "The EBITDA margin reached 40%."
                    ),
                    metadata={"page": 12}
                )
            ],
            company="OtherCorp",
            year=2024,
            source_file="2024_OtherCorp.pdf"
        )

        # Additional year for filter testing
        store.upload_chunks(
            chunks=[
                Document(
                    page_content=(
                        "The EBITDA margin was 18%."
                    ),
                    metadata={"page": 11}
                )
            ],
            company="DemoCorp",
            year=2023,
            source_file="2023_DemoCorp.pdf"
        )

        test_cases = [
            {
                "query": "What was the EBITDA margin?",
                "relevant_pages": {10}
            },
            {
                "query": (
                    "How much did the company's "
                    "profit grow?"
                ),
                "relevant_pages": {15, 35}
            },
            {
                "query": (
                    "What was the total revenue "
                    "in FY2024?"
                ),
                "relevant_pages": {20}
            },
            {
                "query": (
                    "How did operating cash flow improve?"
                ),
                "relevant_pages": {30}
            },
            {
                "query": (
                    "How much did total liabilities "
                    "decrease?"
                ),
                "relevant_pages": {45}
            }
        ]

        hybrid_hits = 0
        reranked_hits = 0

        hybrid_rr = []
        reranked_rr = []
        latencies = []

        def reciprocal_rank(documents, relevant_pages):

            for rank, doc in enumerate(
                documents,
                start=1
            ):

                if doc.metadata["page"] in relevant_pages:
                    return 1 / rank

            return 0.0

        for test in test_cases:

            query = test["query"]
            relevant_pages = test["relevant_pages"]

            result = pipeline.retrieve(
                query=query,
                company="DemoCorp",
                year=2024
            )

            print("\n" + "=" * 60)
            print("QUERY:", query)
            print("=" * 60)

            print("\nBEFORE RERANKING")

            for rank, doc in enumerate(
                result.hybrid_documents[:3],
                start=1
            ):

                print(
                    f"Rank {rank} | "
                    f"Page {doc.metadata['page']} | "
                    f"RRF: {doc.metadata['rrf_score']:.6f}"
                )

                print(doc.page_content)

            print("\nAFTER RERANKING")

            for rank, doc in enumerate(
                result.final_documents,
                start=1
            ):

                print(
                    f"Rank {rank} | "
                    f"Page {doc.metadata['page']} | "
                    f"Score: "
                    f"{doc.metadata['reranker_score']:.4f}"
                )

                print(doc.page_content)

            print("\nLATENCY")

            print(
                "Hybrid retrieval:",
                result.retrieval_time_ms,
                "ms"
            )

            print(
                "Reranking:",
                result.reranking_time_ms,
                "ms"
            )

            print(
                "Total:",
                result.total_time_ms,
                "ms"
            )

            latencies.append(result.total_time_ms)

            before = result.hybrid_documents[:3]
            after = result.final_documents

            if before:
                if before[0].metadata["page"] in relevant_pages:
                    hybrid_hits += 1

            if after:
                if after[0].metadata["page"] in relevant_pages:
                    reranked_hits += 1

            hybrid_rr.append(
                reciprocal_rank(before, relevant_pages)
            )

            reranked_rr.append(
                reciprocal_rank(after, relevant_pages)
            )

            # Functional checks
            assert len(result.final_documents) == 3

            assert not result.insufficient_evidence

            assert "[Source 1]" in result.context

            assert all(
                doc.metadata["company"] == "DemoCorp"
                for doc in result.final_documents
            )

            assert all(
                doc.metadata["year"] == "2024"
                for doc in result.final_documents
            )

            assert all(
                "reranker_score" in doc.metadata
                for doc in result.final_documents
            )

            assert all(
                "rrf_score" in doc.metadata
                for doc in result.final_documents
            )

            assert result.total_time_ms >= 0

        total_queries = len(test_cases)

        print("\n" + "=" * 60)
        print("RETRIEVAL EVALUATION SUMMARY")
        print("=" * 60)

        print(
            f"Hybrid Hit Rate@1: "
            f"{hybrid_hits / total_queries:.4f}"
        )

        print(
            f"Reranked Hit Rate@1: "
            f"{reranked_hits / total_queries:.4f}"
        )

        print(
            f"Hybrid MRR@3: "
            f"{sum(hybrid_rr) / total_queries:.4f}"
        )

        print(
            f"Reranked MRR@3: "
            f"{sum(reranked_rr) / total_queries:.4f}"
        )

        print(
            f"Average latency: "
            f"{sum(latencies) / total_queries:.2f} ms"
        )

        # Test insufficient evidence
        missing_result = pipeline.retrieve(
            query="What was the revenue?",
            company="UnknownCompany",
            year=2024
        )

        assert missing_result.insufficient_evidence
        assert missing_result.final_documents == []
        assert missing_result.context == ""

        print("\nInsufficient evidence test passed.")

        # Test invoke compatibility
        invoke_results = pipeline.invoke(
            query="EBITDA margin",
            company="DemoCorp",
            year=2024,
            top_k=1
        )

        assert len(invoke_results) == 1

        print("Invoke compatibility test passed.")

        # Display generated context
        example_result = pipeline.retrieve(
            query="How much did the company's profit grow?",
            company="DemoCorp",
            year=2024
        )

        print("\nGENERATED LLM CONTEXT\n")
        print(example_result.context)

    print("\nAll retrieval pipeline functional tests passed.")