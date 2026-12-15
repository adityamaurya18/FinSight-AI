import re
import json
import sqlite3

from pathlib import Path
from contextlib import closing

from rank_bm25 import BM25Plus
from langchain_core.documents import Document


class BM25Retriever:
    """Keyword-based retrieval for financial documents."""

    def __init__(
        self,
        storage_path="data/faiss_store",
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        k1=1.5,
        b=0.75
    ):
        self.db_path = Path(storage_path) / "vectors.sqlite3"
        self.model_name = model_name
        self.k1 = k1
        self.b = b

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Tokenize financial text and preserve useful terms."""

        text = text.lower()

        # Normalize thousands separators
        text = re.sub(r"(?<=\d),(?=\d)", "", text)

        # Preserve percentages, decimals and financial terms
        tokens = re.findall(
            r"[a-z]+\d*|\d+(?:\.\d+)?%?",
            text
        )

        stopwords = {
            "the", "a", "an", "is", "was",
            "were", "of", "in", "on", "at",
            "to", "for", "and", "or", "by",
            "what", "how", "did", "does",
            "with", "from", "during"
        }

        return [
            token for token in tokens
            if token not in stopwords
        ]

    def _load_documents(
        self,
        company=None,
        year=None
    ):
        """Read document chunks from existing SQLite storage."""

        if not self.db_path.exists():
            return []

        sql = """
            SELECT id, company, year,
                   source_file, content, metadata
            FROM chunks
            WHERE model = ?
        """

        params = [self.model_name]

        if company is not None:
            sql += " AND company = ? COLLATE NOCASE"
            params.append(company.strip())

        if year is not None:
            sql += " AND year = ?"
            params.append(str(year))

        sql += " ORDER BY id"

        with closing(
            sqlite3.connect(self.db_path)
        ) as conn:

            rows = conn.execute(
                sql,
                params
            ).fetchall()

        documents = []

        for row in rows:

            metadata = json.loads(row[5])

            metadata.update({
                "id": row[0],
                "company": row[1],
                "year": row[2],
                "source_file": row[3]
            })

            documents.append(
                Document(
                    page_content=row[4],
                    metadata=metadata
                )
            )

        return documents

    def search(
        self,
        query: str,
        top_k: int = 5,
        company=None,
        year=None
    ) -> list[Document]:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be positive.")

        query_tokens = self.tokenize(query)

        if not query_tokens:
            return []

        documents = self._load_documents(
            company=company,
            year=year
        )

        if not documents:
            return []

        corpus = []
        valid_documents = []

        for document in documents:

            tokens = self.tokenize(
                document.page_content
            )

            if tokens:
                corpus.append(tokens)
                valid_documents.append(document)

        if not corpus:
            return []

        # Use BM25Plus with zero additive offset
        # to avoid negative IDF on small corpora.
        bm25 = BM25Plus(
            corpus,
            k1=self.k1,
            b=self.b,
            delta=0.0
        )

        scores = bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: (-float(scores[i]), i)
        )

        results = []

        for index in ranked_indices:

            score = float(scores[index])

            if score <= 0:
                continue

            document = valid_documents[index]

            document.metadata["score"] = score
            document.metadata["retrieval_method"] = "BM25"

            results.append(document)

            if len(results) >= top_k:
                break

        return results


if __name__ == "__main__":

    from tempfile import TemporaryDirectory
    from vectorstore.faiss_store import FAISSVectorStore

    with TemporaryDirectory() as test_path:

        vector_store = FAISSVectorStore(
            storage_path=test_path
        )

        documents = [
            Document(
                page_content=(
                    "The EBITDA margin increased to "
                    "25.5% in FY2024."
                ),
                metadata={"page": 10}
            ),
            Document(
                page_content=(
                    "The total revenue reached "
                    "50000 crore in FY2024."
                ),
                metadata={"page": 15}
            ),
            Document(
                page_content=(
                    "The company recruited "
                    "2000 new employees."
                ),
                metadata={"page": 20}
            ),
            Document(
                page_content=(
                    "The operating cash flow "
                    "improved significantly."
                ),
                metadata={"page": 25}
            ),
            Document(
                page_content=(
                    "The company's total liabilities "
                    "decreased by 12%."
                ),
                metadata={"page": 30}
            )
        ]

        vector_store.upload_chunks(
            chunks=documents,
            company="DemoCorp",
            year=2024,
            source_file="2024_DemoCorp.pdf"
        )

        retriever = BM25Retriever(
            storage_path=test_path
        )

        query = "What was the EBITDA margin in FY2024?"

        print("\nQuery:", query)

        print(
            "Tokenized query:",
            retriever.tokenize(query)
        )

        results = retriever.search(
            query=query,
            top_k=3,
            company="DemoCorp",
            year=2024
        )

        print("\nBM25 Search Results:\n")

        for rank, doc in enumerate(results, 1):

            print(f"Rank: {rank}")
            print(f"Score: {doc.metadata['score']:.4f}")
            print(f"Company: {doc.metadata['company']}")
            print(f"Year: {doc.metadata['year']}")
            print(f"Page: {doc.metadata['page']}")
            print(f"Content: {doc.page_content}")
            print("-" * 50)

        # Test 1: Exact financial terminology
        assert results
        assert results[0].metadata["page"] == 10

        print("Keyword retrieval test passed.")

        # Test 2: Numerical retrieval
        numerical_results = retriever.search(
            query="25.5%"
        )

        assert numerical_results
        assert numerical_results[0].metadata["page"] == 10

        print("Numerical retrieval test passed.")

        # Test 3: Company filtering
        company_results = retriever.search(
            query="EBITDA",
            company="UnknownCompany"
        )

        assert company_results == []

        print("Company filtering test passed.")

        # Test 4: Financial year filtering
        year_results = retriever.search(
            query="EBITDA",
            year=2023
        )

        assert year_results == []

        print("Year filtering test passed.")

        # Test 5: Unrelated query
        unrelated_results = retriever.search(
            query="Quantum computing satellites"
        )

        assert unrelated_results == []

        print("Unrelated query test passed.")

        # Test 6: Top-k restriction
        limited_results = retriever.search(
            query="FY2024",
            top_k=1
        )

        assert len(limited_results) == 1

        print("Top-k test passed.")

        # Test 7: Thousands separator normalization
        amount_results = retriever.search(
            query="50,000"
        )

        assert amount_results
        assert amount_results[0].metadata["page"] == 15

        print("Amount normalization test passed.")

    print("\nAll BM25 tests passed.")