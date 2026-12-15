from langchain_core.documents import Document

from vectorstore.faiss_store import FAISSVectorStore
from rag.bm25_retriever import BM25Retriever
from rag.rank_fusion import ReciprocalRankFusion


class HybridRetriever:
    """
    Combine semantic and keyword retrieval
    using Reciprocal Rank Fusion.
    """

    def __init__(
        self,
        storage_path="data/faiss_store",
        rrf_k=60,
        candidate_k=20
    ):

        if candidate_k <= 0:
            raise ValueError(
                "candidate_k must be positive."
            )

        self.candidate_k = candidate_k

        self.vector_store = FAISSVectorStore(
            storage_path=storage_path
        )

        self.bm25_retriever = BM25Retriever(
            storage_path=storage_path,
            model_name=self.vector_store.embeddings.model_name
        )

        self.fusion = ReciprocalRankFusion(
            k=rrf_k
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
        company=None,
        year=None
    ) -> list[Document]:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        candidates = max(
            self.candidate_k,
            top_k
        )

        # Stage 1: Semantic retrieval
        semantic_results = self.vector_store.search(
            query=query,
            top_k=candidates,
            company=company,
            year=year
        )

        # Stage 2: Keyword retrieval
        keyword_results = self.bm25_retriever.search(
            query=query,
            top_k=candidates,
            company=company,
            year=year
        )

        # Stage 3: Reciprocal Rank Fusion
        combined_results = self.fusion.fuse(
            rankings={
                "FAISS": semantic_results,
                "BM25": keyword_results
            },
            top_k=top_k
        )

        return combined_results

    def invoke(
        self,
        query: str,
        company=None,
        year=None,
        top_k: int = 5
    ) -> list[Document]:

        return self.search(
            query=query,
            top_k=top_k,
            company=company,
            year=year
        )


if __name__ == "__main__":

    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as test_path:

        retriever = HybridRetriever(
            storage_path=test_path,
            rrf_k=60,
            candidate_k=10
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
            )
        ]

        inserted = retriever.vector_store.upload_chunks(
            chunks=documents,
            company="DemoCorp",
            year=2024,
            source_file="2024_DemoCorp.pdf"
        )

        print("Inserted documents:", inserted)

        queries = [
            "What was the EBITDA margin?",
            "How much did the company's profit grow?",
            "What was the total revenue in FY2024?"
        ]

        for query in queries:

            print("\n" + "=" * 60)
            print("QUERY:", query)
            print("=" * 60)

            results = retriever.search(
                query=query,
                company="DemoCorp",
                year=2024,
                top_k=3
            )

            for rank, document in enumerate(results, 1):

                metadata = document.metadata

                print(f"\nRank: {rank}")
                print(f"Company: {metadata['company']}")
                print(f"Year: {metadata['year']}")
                print(f"Page: {metadata['page']}")

                print(
                    f"RRF Score: "
                    f"{metadata['rrf_score']:.6f}"
                )

                print(
                    "Content:",
                    document.page_content
                )

                details = metadata["retrieval_details"]

                for method, info in details.items():

                    print(
                        f"{method} Rank: "
                        f"{info['rank']}"
                    )

                    print(
                        f"{method} Original Score: "
                        f"{info['original_score']:.4f}"
                    )

                print("-" * 40)

            assert len(results) == 3

            assert len({
                doc.metadata["id"]
                for doc in results
            }) == len(results)

            assert all(
                doc.metadata["company"] == "DemoCorp"
                for doc in results
            )

            assert all(
                doc.metadata["year"] == "2024"
                for doc in results
            )

            scores = [
                doc.metadata["rrf_score"]
                for doc in results
            ]

            assert scores == sorted(
                scores,
                reverse=True
            )

        print("\nHybrid ranking test passed.")
        print("Duplicate prevention test passed.")
        print("Metadata preservation test passed.")
        print("Top-k test passed.")

        # Verify both retrievers contributed
        exact_results = retriever.search(
            query="EBITDA",
            top_k=3
        )

        assert exact_results[0].metadata["page"] == 10

        details = exact_results[0].metadata[
            "retrieval_details"
        ]

        assert "FAISS" in details
        assert "BM25" in details

        print("Combined retrieval test passed.")

        # Verify missing company handling
        missing_results = retriever.search(
            query="Revenue",
            company="UnknownCompany"
        )

        assert missing_results == []

        print("Company filtering test passed.")

        # Verify missing year handling
        missing_year = retriever.search(
            query="Revenue",
            year=2022
        )

        assert missing_year == []

        print("Year filtering test passed.")

        # Verify invoke compatibility
        invoke_results = retriever.invoke(
            query="EBITDA",
            top_k=1
        )

        assert len(invoke_results) == 1

        print("Invoke compatibility test passed.")

    print("\nAll Hybrid Retrieval tests passed.")