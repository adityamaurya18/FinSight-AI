from contextlib import closing
import hashlib
import json
import sqlite3
from pathlib import Path

import faiss
import numpy as np
from langchain_core.documents import Document

from embeddings.local_embeddings import LocalEmbeddings


class FAISSVectorStore:
    """Local semantic search with persistent vector storage."""

    def __init__(
        self,
        embeddings=None,
        storage_path="data/faiss_store"
    ):
        self.embeddings = embeddings or LocalEmbeddings()
        self.dimension = self.embeddings.dimension

        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(
            parents=True,
            exist_ok=True
        )

        self.db_path = self.storage_path / "vectors.sqlite3"

        self._initialize_database()

    def _initialize_database(self):
        """Create persistent vector and metadata storage."""

        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    company TEXT NOT NULL,
                    year TEXT NOT NULL,
                    source_file TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata TEXT NOT NULL,
                    model TEXT NOT NULL,
                    vector BLOB NOT NULL
                )
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_company_year
                ON chunks(company, year)
            """)

    def _generate_id(
        self,
        content,
        company,
        year,
        source_file,
        metadata
    ):
        """Generate a deterministic document identifier."""

        value = json.dumps(
            [
                company,
                str(year),
                source_file,
                content,
                metadata,
                self.embeddings.model_name
            ],
            sort_keys=True,
            ensure_ascii=False
        )

        return hashlib.sha256(
            value.encode("utf-8")
        ).hexdigest()

    def upload_chunks(
        self,
        chunks,
        company,
        year,
        source_file
    ):
        """Embed and store new document chunks."""

        company = company.strip()
        year = str(year)

        if not company:
            raise ValueError("Company cannot be empty.")

        pending = {}

        with closing(sqlite3.connect(self.db_path)) as conn, conn:

            for chunk in chunks:

                content = chunk.page_content.strip()

                if not content:
                    continue

                metadata = dict(chunk.metadata)

                chunk_id = self._generate_id(
                    content,
                    company,
                    year,
                    source_file,
                    metadata
                )

                exists = conn.execute(
                    "SELECT 1 FROM chunks WHERE id = ?",
                    (chunk_id,)
                ).fetchone()

                if not exists:
                    pending[chunk_id] = (
                        content,
                        metadata
                    )

            if not pending:
                return 0

            texts = [
                item[0]
                for item in pending.values()
            ]

            vectors = np.asarray(
                self.embeddings.embed_documents(texts),
                dtype=np.float32
            )

            if vectors.shape != (
                len(texts),
                self.dimension
            ):
                raise ValueError("Invalid embedding shape.")

            if not np.isfinite(vectors).all():
                raise ValueError("Invalid embedding values.")

            faiss.normalize_L2(vectors)

            before = conn.total_changes

            for (chunk_id, item), vector in zip(
                pending.items(),
                vectors
            ):
                content, metadata = item

                conn.execute(
                    """
                    INSERT OR IGNORE INTO chunks
                    (
                        id, company, year, source_file,
                        content, metadata, model, vector
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk_id,
                        company,
                        year,
                        source_file,
                        content,
                        json.dumps(metadata),
                        self.embeddings.model_name,
                        vector.tobytes()
                    )
                )

            return conn.total_changes - before

    def search(
        self,
        query,
        top_k=5,
        company=None,
        year=None
    ):
        """Perform filtered semantic similarity search."""

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be positive.")

        sql = """
            SELECT id, company, year, source_file,
                   content, metadata, vector
            FROM chunks
            WHERE model = ?
        """

        params = [self.embeddings.model_name]

        if company is not None:
            sql += " AND company = ? COLLATE NOCASE"
            params.append(company.strip())

        if year is not None:
            sql += " AND year = ?"
            params.append(str(year))

        sql += " ORDER BY id"

        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            rows = conn.execute(sql, params).fetchall()

        if not rows:
            return []

        vectors = np.stack([
            np.frombuffer(
                row[6],
                dtype=np.float32
            )
            for row in rows
        ])

        if vectors.shape[1] != self.dimension:
            raise ValueError("Stored vector dimension mismatch.")

        index = faiss.IndexFlatIP(self.dimension)

        index.add(vectors)

        query_vector = np.asarray(
            [self.embeddings.embed_query(query)],
            dtype=np.float32
        )

        faiss.normalize_L2(query_vector)

        scores, indices = index.search(
            query_vector,
            min(top_k, len(rows))
        )

        results = []

        for score, position in zip(
            scores[0],
            indices[0]
        ):
            if position == -1:
                continue

            row = rows[int(position)]

            metadata = json.loads(row[5])

            metadata.update({
                "id": row[0],
                "company": row[1],
                "year": row[2],
                "source_file": row[3],
                "score": float(score)
            })

            results.append(
                Document(
                    page_content=row[4],
                    metadata=metadata
                )
            )

        return results

    def count(self):
        """Return the number of stored chunks."""

        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            return conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE model = ?",
                (self.embeddings.model_name,)
            ).fetchone()[0]


if __name__ == "__main__":

    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as test_path:

        store = FAISSVectorStore(
            storage_path=test_path
        )

        documents = [
            Document(
                page_content=(
                    "The company's net income increased "
                    "by 25 percent."
                ),
                metadata={"page": 10}
            ),
            Document(
                page_content=(
                    "The company opened five new offices."
                ),
                metadata={"page": 15}
            ),
            Document(
                page_content=(
                    "The organization hired 500 employees."
                ),
                metadata={"page": 20}
            )
        ]

        inserted = store.upload_chunks(
            chunks=documents,
            company="DemoCorp",
            year=2024,
            source_file="2024_DemoCorp.pdf"
        )

        print("Inserted chunks:", inserted)
        print("Total vectors:", store.count())

        assert inserted == 3

        duplicates = store.upload_chunks(
            chunks=documents,
            company="DemoCorp",
            year=2024,
            source_file="2024_DemoCorp.pdf"
        )

        print("Duplicate insertions:", duplicates)

        assert duplicates == 0

        # Reopen storage to test persistence
        store = FAISSVectorStore(
            storage_path=test_path
        )

        assert store.count() == 3

        print("Persistence test passed.")

        results = store.search(
            query="How much did the company's profit grow?",
            top_k=3,
            company="DemoCorp",
            year=2024
        )

        print("\nSemantic search results:\n")

        for rank, doc in enumerate(results, 1):

            print(f"Rank: {rank}")
            print(f"Score: {doc.metadata['score']:.4f}")
            print(f"Company: {doc.metadata['company']}")
            print(f"Year: {doc.metadata['year']}")
            print(f"Page: {doc.metadata['page']}")
            print(f"Content: {doc.page_content}")
            print("-" * 50)

        assert len(results) == 3
        assert results[0].metadata["page"] == 10

        empty_results = store.search(
            query="Company revenue",
            company="UnknownCompany"
        )

        assert empty_results == []

        print("Metadata filtering test passed.")
        print("All FAISS tests passed.")