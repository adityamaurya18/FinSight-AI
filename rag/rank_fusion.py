from langchain_core.documents import Document


class ReciprocalRankFusion:
    """
    Combine multiple retrieval rankings using
    Reciprocal Rank Fusion.
    """

    def __init__(self, k: int = 60):

        if k <= 0:
            raise ValueError("k must be positive.")

        self.k = k

    def fuse(
        self,
        rankings: dict[str, list[Document]],
        top_k: int = 5
    ) -> list[Document]:

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        scores = {}
        documents = {}
        retrieval_details = {}

        for method, results in rankings.items():

            seen = set()

            for rank, document in enumerate(
                results,
                start=1
            ):

                doc_id = document.metadata.get("id")

                if not doc_id:
                    raise ValueError(
                        "Document must contain an ID."
                    )

                if doc_id in seen:
                    continue

                seen.add(doc_id)

                if doc_id not in scores:

                    scores[doc_id] = 0.0
                    documents[doc_id] = document
                    retrieval_details[doc_id] = {}

                contribution = 1 / (self.k + rank)

                scores[doc_id] += contribution

                retrieval_details[doc_id][method] = {
                    "rank": rank,
                    "original_score": document.metadata.get(
                        "score"
                    ),
                    "rrf_contribution": contribution
                }

        ranked_ids = sorted(
            scores,
            key=lambda doc_id: (
                -scores[doc_id],
                doc_id
            )
        )

        fused_results = []

        for doc_id in ranked_ids[:top_k]:

            original = documents[doc_id]

            metadata = dict(original.metadata)

            metadata.update({
                "score": scores[doc_id],
                "rrf_score": scores[doc_id],
                "retrieval_method": "RRF",
                "retrieval_details": retrieval_details[doc_id]
            })

            fused_results.append(
                Document(
                    page_content=original.page_content,
                    metadata=metadata
                )
            )

        return fused_results


if __name__ == "__main__":

    from math import isclose

    def create_document(doc_id, content, score):

        return Document(
            page_content=content,
            metadata={
                "id": doc_id,
                "score": score
            }
        )

    faiss_results = [
        create_document("A", "Revenue increased", 0.91),
        create_document("B", "EBITDA improved", 0.85),
        create_document("C", "Profit increased", 0.78)
    ]

    bm25_results = [
        create_document("B", "EBITDA improved", 8.50),
        create_document("D", "Operating expenses", 5.20),
        create_document("A", "Revenue increased", 3.10)
    ]

    fusion = ReciprocalRankFusion(k=60)

    results = fusion.fuse(
        rankings={
            "FAISS": faiss_results,
            "BM25": bm25_results
        },
        top_k=5
    )

    print("\nRRF RESULTS\n")

    for rank, document in enumerate(results, 1):

        print(f"Rank: {rank}")
        print(f"ID: {document.metadata['id']}")
        print(
            f"RRF Score: "
            f"{document.metadata['rrf_score']:.6f}"
        )
        print(f"Content: {document.page_content}")
        print("-" * 40)

    # Test 1: Correct ranking
    assert [
        doc.metadata["id"] for doc in results
    ] == ["B", "A", "D", "C"]

    print("Ranking test passed.")

    # Test 2: Mathematical correctness
    expected_score = (1 / 62) + (1 / 61)

    assert isclose(
        results[0].metadata["rrf_score"],
        expected_score
    )

    print("Mathematical correctness test passed.")

    # Test 3: Duplicate prevention
    assert len(results) == 4

    print("Duplicate prevention test passed.")

    # Test 4: Empty retrieval results
    assert fusion.fuse({}) == []

    print("Empty input test passed.")

    # Test 5: Top-k restriction
    limited = fusion.fuse(
        {"FAISS": faiss_results},
        top_k=2
    )

    assert len(limited) == 2

    print("Top-k test passed.")

    # Test 6: Preserve original scores
    assert faiss_results[0].metadata["score"] == 0.91

    print("Original score preservation test passed.")

    print("\nAll RRF tests passed.")