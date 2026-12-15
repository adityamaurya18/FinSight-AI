import json
import sqlite3

from pathlib import Path
from contextlib import closing

from langchain_core.documents import Document


class StructuredFinancialRetriever:
    """
    Retrieve structured financial evidence using
    company, report year, target year and metric.
    """

    def __init__(
        self,
        storage_path="data/faiss_store",
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ):

        self.db_path = (
            Path(storage_path) / "vectors.sqlite3"
        )

        self.model_name = model_name

        if not self.db_path.is_file():
            raise FileNotFoundError(
                "Vector database does not exist."
            )

    def search(
        self,
        company,
        metric,
        target_year,
        report_year=None,
        top_k=5
    ):

        if top_k <= 0:
            raise ValueError(
                "top_k must be positive."
            )

        if not company or not metric or not target_year:
            return []

        sql = """
            SELECT
                id,
                company,
                year,
                source_file,
                content,
                metadata
            FROM chunks
            WHERE company = ? COLLATE NOCASE
            AND model = ?
            AND json_extract(
                metadata,
                '$.chunk_type'
            ) = 'financial_row'
            AND json_extract(
                metadata,
                '$.metric'
            ) = ?
        """

        params = [
            company,
            self.model_name,
            metric
        ]

        if report_year is not None:

            sql += " AND year = ?"

            params.append(str(report_year))

        sql += " ORDER BY year DESC, id"

        database_uri = (
            self.db_path.resolve().as_uri()
            + "?mode=ro"
        )

        with closing(
            sqlite3.connect(
                database_uri,
                uri=True
            )
        ) as conn:

            rows = conn.execute(
                sql,
                params
            ).fetchall()

        results = []

        for row in rows:

            metadata = json.loads(row[5])

            values = metadata.get(
                "financial_values",
                {}
            )

            target_value = values.get(
                str(target_year)
            )

            if target_value is None:
                continue

            metadata.update({
                "id": row[0],
                "company": row[1],
                "year": row[2],
                "source_file": row[3],
                "target_year": str(target_year),
                "target_value": target_value,
                "retrieval_method": "STRUCTURED"
            })

            results.append(
                Document(
                    page_content=row[4],
                    metadata=metadata
                )
            )

        # Prefer pages containing financial
        # statement terminology.
        def ranking_key(document):

            metadata = document.metadata

            sections = metadata.get(
                "financial_sections",
                []
            )

            if metric in {
                "total_assets",
                "total_liabilities"
            }:

                preferred = "balance_sheet"

            else:

                preferred = "income_statement"

            return (
                preferred not in sections,
                -int(metadata["year"]),
                metadata.get("page", 99999),
                metadata["id"]
            )

        results.sort(key=ranking_key)

        return results[:top_k]


if __name__ == "__main__":

    retriever = StructuredFinancialRetriever()

    test_cases = [
        ("Apple", "net_income", 2022, "99803"),
        ("Microsoft", "revenue", 2023, "211915"),
        ("Microsoft", "net_income", 2023, "72361"),
        ("Microsoft", "revenue", 2022, "198270"),
        ("Tesla", "net_income", 2023, "14974"),
        ("Tesla", "revenue", 2022, "81462")
    ]

    passed = 0

    for company, metric, year, expected in test_cases:

        results = retriever.search(
            company=company,
            metric=metric,
            target_year=year,
            report_year=2024,
            top_k=5
        )

        values = [
            document.metadata["target_value"]
            for document in results
        ]

        pages = [
            document.metadata["page"]
            for document in results
        ]

        success = expected in values

        print("\n" + "-" * 55)
        print("Company:", company)
        print("Metric:", metric)
        print("Target year:", year)
        print("Expected value:", expected)
        print("Retrieved values:", values)
        print("Retrieved pages:", pages)
        print("Status:", "PASS" if success else "FAIL")

        if success:
            passed += 1

    print("\nHistorical financial validation:")
    print(f"{passed}/{len(test_cases)}")

    missing = retriever.search(
        company="Apple",
        metric="revenue",
        target_year=2015,
        report_year=2024
    )

    assert missing == []

    print("Missing year test passed.")

    unknown = retriever.search(
        company="UnknownCompany",
        metric="revenue",
        target_year=2024
    )

    assert unknown == []

    print("Unknown company test passed.")

    assert passed == len(test_cases), (
        "Some historical financial values "
        "require investigation."
    )

    print("\nStructured retrieval tests passed.")