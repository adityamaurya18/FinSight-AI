from functools import lru_cache

import numpy as np

from sentence_transformers import CrossEncoder
from langchain_core.documents import Document


@lru_cache(maxsize=1)
def load_reranker_model(model_name: str):
    """Load and cache the cross-encoder model."""

    return CrossEncoder(
        model_name,
        device="cpu",
        max_length=512
    )


class FinancialReranker:
    """
    Rerank financial documents using a cross-encoder.
    """

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size=8
    ):

        if batch_size <= 0:
            raise ValueError(
                "Batch size must be positive."
            )

        self.model_name = model_name
        self.batch_size = batch_size

        self.model = load_reranker_model(
            self.model_name
        )

    def rerank(
        self,
        query: str,
        documents: list[Document],
        top_k: int = 3,
        min_score: float | None = None
    ) -> list[Document]:

        if not query.strip():
            raise ValueError(
                "Query cannot be empty."
            )

        if top_k <= 0:
            raise ValueError(
                "top_k must be positive."
            )

        if not documents:
            return []

        # Construct query-document pairs
        pairs = [
            (query, document.page_content)
            for document in documents
        ]

        # Generate relevance scores
        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True
        )

        scores = np.asarray(
            scores,
            dtype=float
        ).reshape(-1)

        if len(scores) != len(documents):
            raise ValueError(
                "Unexpected number of relevance scores."
            )

        if not np.isfinite(scores).all():
            raise ValueError(
                "Invalid cross-encoder scores."
            )

        # Sort highest relevance first
        ranked_indices = np.argsort(
            -scores,
            kind="stable"
        )

        reranked_documents = []

        for index in ranked_indices:

            index = int(index)
            score = float(scores[index])

            # Optional relevance filtering
            if min_score is not None:
                if score < min_score:
                    continue

            original_document = documents[index]

            metadata = dict(
                original_document.metadata
            )

            metadata.update({
                "original_rank": index + 1,
                "original_retrieval_score": metadata.get(
                    "score"
                ),
                "reranker_score": score,
                "reranked_position": (
                    len(reranked_documents) + 1
                ),
                "reranker_model": self.model_name
            })

            reranked_documents.append(
                Document(
                    page_content=original_document.page_content,
                    metadata=metadata
                )
            )

            if len(reranked_documents) >= top_k:
                break

        return reranked_documents


if __name__ == "__main__":

    reranker = FinancialReranker()

    query = "How much did the company's profit grow?"

    documents = [
        Document(
            page_content=(
                "The organization hired "
                "500 new employees."
            ),
            metadata={
                "id": "A",
                "page": 25,
                "score": 0.0327
            }
        ),
        Document(
            page_content=(
                "The company opened five "
                "new offices."
            ),
            metadata={
                "id": "B",
                "page": 30,
                "score": 0.0312
            }
        ),
        Document(
            page_content=(
                "The company's net income "
                "increased by 25 percent."
            ),
            metadata={
                "id": "C",
                "page": 15,
                "score": 0.0298
            }
        ),
        Document(
            page_content=(
                "The company introduced a new "
                "employee training program."
            ),
            metadata={
                "id": "D",
                "page": 40,
                "score": 0.0287
            }
        ),
        Document(
            page_content=(
                "The company's financial profit "
                "grew by 25 percent compared "
                "with the previous year."
            ),
            metadata={
                "id": "E",
                "page": 45,
                "score": 0.0275
            }
        )
    ]

    print("\nQUERY:", query)

    print("\nBEFORE RERANKING\n")

    for rank, document in enumerate(documents, 1):

        print(
            f"Rank {rank} | "
            f"ID: {document.metadata['id']}"
        )

        print(document.page_content)
        print("-" * 50)

    results = reranker.rerank(
        query=query,
        documents=documents,
        top_k=5
    )

    print("\nAFTER RERANKING\n")

    for rank, document in enumerate(results, 1):

        metadata = document.metadata

        print(f"New Rank: {rank}")
        print(f"Document ID: {metadata['id']}")
        print(f"Original Rank: {metadata['original_rank']}")
        print(f"Page: {metadata['page']}")

        print(
            f"Cross-Encoder Score: "
            f"{metadata['reranker_score']:.4f}"
        )

        print(
            f"Content: {document.page_content}"
        )

        print("-" * 50)

    # Test 1: Document count
    assert len(results) == 5

    print("Document count test passed.")

    # Test 2: Descending relevance scores
    scores = [
        doc.metadata["reranker_score"]
        for doc in results
    ]

    assert scores == sorted(
        scores,
        reverse=True
    )

    print("Score ordering test passed.")

    # Test 3: Metadata preservation
    assert all(
        "page" in doc.metadata
        for doc in results
    )

    print("Metadata preservation test passed.")

    # Test 4: Top-k restriction
    limited_results = reranker.rerank(
        query=query,
        documents=documents,
        top_k=2
    )

    assert len(limited_results) == 2

    print("Top-k test passed.")

    # Test 5: Empty documents
    assert reranker.rerank(
        query=query,
        documents=[]
    ) == []

    print("Empty input test passed.")

    # Test 6: Relevance filtering
    threshold = (scores[0] + scores[-1]) / 2

    filtered_results = reranker.rerank(
        query=query,
        documents=documents,
        top_k=5,
        min_score=threshold
    )

    assert all(
        doc.metadata["reranker_score"] >= threshold
        for doc in filtered_results
    )

    assert len(filtered_results) == sum(
        score >= threshold
        for score in scores
    )

    print("Relevance filtering test passed.")

    # Test 7: Original document preservation
    assert all(
        "reranker_score" not in doc.metadata
        for doc in documents
    )

    print("Original document preservation test passed.")

    print("\nRELEVANCE OBSERVATION")

    relevant_ids = {"C", "E"}

    before_precision = sum(
        doc.metadata["id"] in relevant_ids
        for doc in documents[:2]
    ) / 2

    after_precision = sum(
        doc.metadata["id"] in relevant_ids
        for doc in results[:2]
    ) / 2

    print(
        f"Precision@2 before reranking: "
        f"{before_precision:.2f}"
    )

    print(
        f"Precision@2 after reranking: "
        f"{after_precision:.2f}"
    )

    print("\nAll reranker functional tests passed.")