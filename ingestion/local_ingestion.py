import sqlite3
import json

from pathlib import Path
from time import perf_counter
from contextlib import closing
from collections import Counter

import numpy as np

from ingestion.financial_pdf_loader import FinancialPDFLoader
from ingestion.financial_chunker import FinancialChunker
from vectorstore.faiss_store import FAISSVectorStore


class LocalFinancialIngestion:
    """
    End-to-end local financial document ingestion.

    Pipeline:
    PDF extraction -> Financial chunking ->
    Embedding generation -> Persistent vector storage.
    """

    def __init__(
        self,
        input_directory="data/raw_pdfs",
        storage_path="data/faiss_store",
        chunk_size=200,
        chunk_overlap=30,
        batch_size=32
    ):

        if batch_size <= 0:
            raise ValueError(
                "Batch size must be positive."
            )

        self.input_directory = Path(input_directory)
        self.storage_path = Path(storage_path)
        self.batch_size = batch_size

        self.loader = FinancialPDFLoader(
            detect_tables=False
        )

        self.chunker = FinancialChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        self.vector_store = FAISSVectorStore(
            embeddings=self.chunker.embeddings,
            storage_path=storage_path
        )

    def ingest_file(self, pdf_path):

        pdf_path = Path(pdf_path)

        print("\n" + "=" * 60)
        print("Processing:", pdf_path.name)
        print("=" * 60)

        start_time = perf_counter()

        # Step 1: Extract PDF pages
        extraction_start = perf_counter()

        documents, report = self.loader.load(
            pdf_path
        )

        extraction_time = (
            perf_counter() - extraction_start
        )

        print("Company:", report.company)
        print("Financial year:", report.year)
        print("Extracted pages:", len(documents))

        if not documents:
            raise ValueError(
                f"No extractable text in {pdf_path.name}"
            )

        # Step 2: Generate financial chunks
        chunking_start = perf_counter()

        chunks = self.chunker.chunk_documents(
            documents
        )

        chunking_time = (
            perf_counter() - chunking_start
        )

        print("Generated chunks:", len(chunks))

        if not chunks:
            raise ValueError(
                f"No chunks generated for {pdf_path.name}"
            )

        financial_rows = sum(
            chunk.metadata["chunk_type"]
            == "financial_row"
            for chunk in chunks
        )

        print("Financial row chunks:", financial_rows)

        # Step 3: Embed and store in batches
        storage_start = perf_counter()

        inserted = 0

        total_batches = (
            len(chunks) + self.batch_size - 1
        ) // self.batch_size

        for start in range(
            0,
            len(chunks),
            self.batch_size
        ):

            batch = chunks[
                start:start + self.batch_size
            ]

            batch_number = (
                start // self.batch_size
            ) + 1

            batch_inserted = (
                self.vector_store.upload_chunks(
                    chunks=batch,
                    company=report.company,
                    year=report.year,
                    source_file=report.source_file
                )
            )

            inserted += batch_inserted

            print(
                f"Batch {batch_number}/{total_batches} "
                f"| Inserted: {batch_inserted} "
                f"| Processed: "
                f"{min(start + len(batch), len(chunks))}"
                f"/{len(chunks)}"
            )

        storage_time = (
            perf_counter() - storage_start
        )

        total_time = perf_counter() - start_time

        skipped = len(chunks) - inserted

        print("\nFILE INGESTION SUMMARY")

        print("Generated chunks:", len(chunks))
        print("New vectors inserted:", inserted)
        print("Skipped duplicates:", skipped)

        print(
            f"PDF extraction: {extraction_time:.2f} seconds"
        )

        print(
            f"Chunking: {chunking_time:.2f} seconds"
        )

        print(
            f"Embedding and storage: "
            f"{storage_time:.2f} seconds"
        )

        print(
            f"Total processing time: "
            f"{total_time:.2f} seconds"
        )

        return {
            "company": report.company,
            "year": report.year,
            "file": report.source_file,
            "pages": len(documents),
            "chunks": len(chunks),
            "financial_rows": financial_rows,
            "inserted": inserted,
            "skipped": skipped,
            "processing_time": total_time,
            "chunk_ids": {
                chunk.metadata["chunk_id"]
                for chunk in chunks
            }
        }

    def ingest_directory(self):

        if not self.input_directory.is_dir():
            raise FileNotFoundError(
                f"Directory not found: "
                f"{self.input_directory}"
            )

        pdf_files = sorted(
            file
            for file in self.input_directory.iterdir()
            if file.is_file()
            and file.suffix.lower() == ".pdf"
        )

        if not pdf_files:
            raise FileNotFoundError(
                "No PDF files found."
            )

        print("\nLOCAL FINANCIAL INGESTION")
        print("Total PDF files:", len(pdf_files))

        print(
            "Embedding dimension:",
            self.vector_store.dimension
        )

        print(
            "Initial vector count:",
            self.vector_store.count()
        )

        start_time = perf_counter()

        reports = []
        seen_hashes = set()

        for pdf_file in pdf_files:

            file_hash = self.loader.calculate_hash(
                pdf_file
            )

            if file_hash in seen_hashes:

                print(
                    f"Duplicate PDF skipped: "
                    f"{pdf_file.name}"
                )

                continue

            seen_hashes.add(file_hash)

            report = self.ingest_file(pdf_file)

            reports.append(report)

        total_time = perf_counter() - start_time

        total_chunks = sum(
            report["chunks"]
            for report in reports
        )

        total_inserted = sum(
            report["inserted"]
            for report in reports
        )

        total_skipped = sum(
            report["skipped"]
            for report in reports
        )

        total_pages = sum(
            report["pages"]
            for report in reports
        )

        print("\n" + "=" * 60)
        print("OVERALL INGESTION SUMMARY")
        print("=" * 60)

        print("Files processed:", len(reports))
        print("Total pages:", total_pages)
        print("Total chunks:", total_chunks)
        print("New vectors inserted:", total_inserted)
        print("Duplicate chunks skipped:", total_skipped)

        print(
            "Total stored vectors:",
            self.vector_store.count()
        )

        print(
            f"Total ingestion time: "
            f"{total_time:.2f} seconds"
        )

        if total_time > 0:

            print(
                f"Processing throughput: "
                f"{total_chunks / total_time:.2f} "
                f"chunks/second"
            )

        return reports

    def verify_storage(self, reports):
        """Verify persisted vectors and metadata."""

        print("\n" + "=" * 60)
        print("VECTOR STORAGE VALIDATION")
        print("=" * 60)

        expected_ids = set()

        for report in reports:
            expected_ids.update(report["chunk_ids"])

        stored_ids = set()
        company_counts = Counter()
        chunk_types = Counter()

        invalid_vectors = 0
        invalid_metadata = 0

        database_path = self.vector_store.db_path

        with closing(
            sqlite3.connect(database_path)
        ) as conn:

            integrity = conn.execute(
                "PRAGMA integrity_check"
            ).fetchone()[0]

            print("SQLite integrity:", integrity)

            if integrity != "ok":
                raise RuntimeError(
                    "SQLite integrity check failed."
                )

            cursor = conn.execute(
                """
                SELECT company, year, metadata, vector
                FROM chunks
                WHERE model = ?
                """,
                (
                    self.vector_store.embeddings.model_name,
                )
            )

            for company, year, metadata_json, blob in cursor:

                metadata = json.loads(metadata_json)

                vector = np.frombuffer(
                    blob,
                    dtype=np.float32
                )

                if (
                    len(vector)
                    != self.vector_store.dimension
                    or not np.isfinite(vector).all()
                    or not np.isclose(
                        np.linalg.norm(vector),
                        1.0,
                        atol=1e-4
                    )
                ):
                    invalid_vectors += 1

                required_fields = {
                    "chunk_id",
                    "page",
                    "source_file",
                    "chunk_type",
                    "company",
                    "year"
                }

                if not required_fields.issubset(metadata):
                    invalid_metadata += 1
                    continue

                if (
                    metadata["company"] != company
                    or str(metadata["year"]) != str(year)
                ):
                    invalid_metadata += 1

                stored_ids.add(
                    metadata["chunk_id"]
                )

                company_counts[company] += 1

                chunk_types[
                    metadata["chunk_type"]
                ] += 1

        missing_ids = expected_ids - stored_ids

        print("\nCOMPANY DISTRIBUTION")

        for company, count in company_counts.items():
            print(f"{company}: {count} vectors")

        print("\nCHUNK TYPE DISTRIBUTION")

        for chunk_type, count in chunk_types.items():
            print(f"{chunk_type}: {count}")

        print("\nVALIDATION RESULTS")

        print("Expected chunk IDs:", len(expected_ids))
        print("Stored unique chunk IDs:", len(stored_ids))
        print("Missing chunk IDs:", len(missing_ids))
        print("Invalid vectors:", invalid_vectors)
        print("Invalid metadata:", invalid_metadata)

        database_size = (
            database_path.stat().st_size
            / (1024 * 1024)
        )

        print(
            f"Database size: {database_size:.2f} MB"
        )

        print("Database location:", database_path)

        if missing_ids:
            raise RuntimeError(
                "Some generated chunks were not stored."
            )

        if invalid_vectors:
            raise RuntimeError(
                "Invalid embedding vectors detected."
            )

        if invalid_metadata:
            raise RuntimeError(
                "Invalid chunk metadata detected."
            )

        print("\nVector storage validation passed.")

    def test_semantic_search(self):
        """Run real financial retrieval examples."""

        test_queries = [
            {
                "company": "Apple",
                "query": (
                    "What were Apple's total net sales "
                    "in FY2024?"
                ),
                "metric": "revenue",
                "expected": "391035",
                "page": 16
            },
            {
                "company": "Microsoft",
                "query": (
                    "What was Microsoft's net income "
                    "in FY2024?"
                ),
                "metric": "net_income",
                "expected": "88136",
                "page": 24
            },
            {
                "company": "Tesla",
                "query": (
                    "What was Tesla's total revenue "
                    "in FY2024?"
                ),
                "metric": "revenue",
                "expected": "97690",
                "page": 10
            }
        ]

        hits = 0

        print("\n" + "=" * 60)
        print("REAL FINANCIAL SEMANTIC SEARCH")
        print("=" * 60)

        for test in test_queries:

            print("\nCompany:", test["company"])
            print("Query:", test["query"])

            results = self.vector_store.search(
                query=test["query"],
                company=test["company"],
                year=2024,
                top_k=3
            )

            found = False

            for rank, document in enumerate(
                results,
                start=1
            ):

                metadata = document.metadata

                print(
                    f"\nRank: {rank} | "
                    f"Page: {metadata['page']} | "
                    f"Score: {metadata['score']:.4f}"
                )

                print(
                    document.page_content[:350]
                )

                financial_values = metadata.get(
                    "financial_values",
                    {}
                )

                if (
                    metadata.get("metric")
                    == test["metric"]
                    and metadata["page"]
                    == test["page"]
                    and financial_values.get("2024")
                    == test["expected"]
                ):
                    found = True

            if found:
                hits += 1
                print("\nReference financial row found.")
            else:
                print("\nReference row not found in top 3.")

        print(
            f"\nSemantic Hit Rate@3: "
            f"{hits}/{len(test_queries)}"
        )

        print(
            f"Percentage: "
            f"{100 * hits / len(test_queries):.2f}%"
        )


if __name__ == "__main__":

    ingestion = LocalFinancialIngestion(
        input_directory="data/raw_pdfs",
        storage_path="data/faiss_store",
        chunk_size=200,
        chunk_overlap=30,
        batch_size=32
    )

    reports = ingestion.ingest_directory()

    ingestion.verify_storage(reports)

    ingestion.test_semantic_search()

    print("\nLocal financial ingestion completed.")