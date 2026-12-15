import re
import hashlib

from collections import Counter

from langchain_core.documents import Document

from embeddings.local_embeddings import LocalEmbeddings
from ingestion.financial_pdf_loader import FinancialPDFLoader


class FinancialChunker:
    """
    Token-aware financial document chunking with
    financial row preservation and source metadata.
    """

    FINANCIAL_TERMS = {
        "revenue": [
            "total net sales",
            "total revenues",
            "total revenue"
        ],

        "net_income": [
            "net income"
        ],

        "operating_income": [
            "operating income",
            "income from operations"
        ],

        "gross_profit": [
            "gross profit",
            "gross margin"
        ],

        "research_and_development": [
            "research and development"
        ],

        "total_assets": [
            "total assets"
        ],

        "total_liabilities": [
            "total liabilities"
        ],

        "operating_expenses": [
            "total operating expenses"
        ]
    }

    NUMBER_PATTERN = (
        r"(?:"
        r"\(\d[\d,]*(?:\.\d+)?\)"
        r"|[+-]?\d[\d,]*(?:\.\d+)?"
        r"|[—–-]"
        r")"
    )

    def __init__(
        self,
        chunk_size=200,
        chunk_overlap=30
    ):

        self.embeddings = LocalEmbeddings()

        self.tokenizer = self.embeddings.model.tokenizer

        self.model_limit = (
            self.embeddings.model.max_seq_length
        )

        self.chunk_size = min(
            chunk_size,
            self.model_limit
        )

        if not 0 <= chunk_overlap < self.chunk_size:
            raise ValueError(
                "Invalid chunk overlap."
            )

        self.chunk_overlap = chunk_overlap

    def count_tokens(self, text: str) -> int:
        """Count actual embedding-model tokens."""

        return len(
            self.tokenizer.encode(
                text,
                add_special_tokens=True,
                truncation=False,
                verbose=False
            )
        )

    @staticmethod
    def generate_chunk_id(
        document_hash,
        page,
        chunk_index,
        content
    ):

        value = (
            f"{document_hash}|{page}|"
            f"{chunk_index}|{content}"
        )

        return hashlib.sha256(
            value.encode("utf-8")
        ).hexdigest()

    @staticmethod
    def extract_reporting_years(text: str):
        """Identify consecutive annual column headers."""

        for line in text.splitlines():

            match = re.search(
                r"\b(20\d{2})\s+(20\d{2})"
                r"(?:\s+(20\d{2}))?\s*$",
                line.strip()
            )

            if match:

                years = [
                    int(year)
                    for year in match.groups()
                    if year is not None
                ]

                if all(
                    years[i] - years[i + 1] == 1
                    for i in range(len(years) - 1)
                ):
                    return years

        return []

    @staticmethod
    def identify_unit(text: str):

        normalized = text.lower()

        if "in millions" in normalized:
            return "millions"

        if "in billions" in normalized:
            return "billions"

        if "in thousands" in normalized:
            return "thousands"

        return "unspecified"

    @staticmethod
    def normalize_number(value: str):
        """Preserve accounting negatives and missing values."""

        value = value.strip().replace(",", "")

        if value in {"—", "–", "-"}:
            return None

        if value.startswith("(") and value.endswith(")"):
            return "-" + value[1:-1]

        return value

    def parse_financial_row(
        self,
        line: str,
        years: list[int]
    ):
        """
        Parse supported financial rows only when
        the number of values matches the year header.
        """

        if not years:
            return None

        line = " ".join(line.split())
        line = line.replace("$", " ")

        for metric, aliases in self.FINANCIAL_TERMS.items():

            for alias in aliases:

                match = re.fullmatch(
                    rf"{re.escape(alias)}\s+(.+)",
                    line,
                    flags=re.IGNORECASE
                )

                if not match:
                    continue

                raw_values = match.group(1).split()

                if len(raw_values) != len(years):
                    continue

                if not all(
                    re.fullmatch(
                        self.NUMBER_PATTERN,
                        value
                    )
                    for value in raw_values
                ):
                    continue

                values = {
                    str(year): self.normalize_number(value)
                    for year, value in zip(
                        years,
                        raw_values
                    )
                }

                return {
                    "metric": metric,
                    "original_label": alias,
                    "values": values
                }

        return None

    def split_long_line(
        self,
        line: str,
        prefix: str
    ):
        """
        Split oversized text using original
        character offsets from the tokenizer.
        """

        parts = []

        remaining = line.strip()

        while remaining:

            candidate = prefix + "\n" + remaining

            if self.count_tokens(candidate) <= self.chunk_size:
                parts.append(remaining)
                break

            encoded = self.tokenizer(
                remaining,
                add_special_tokens=False,
                return_offsets_mapping=True,
                truncation=False,
                verbose=False
            )

            offsets = encoded["offset_mapping"]

            budget = (
                self.chunk_size
                - self.count_tokens(prefix + "\n")
                - 2
            )

            if budget < 1:
                raise ValueError(
                    "Metadata exceeds token budget."
                )

            position = min(
                budget,
                len(offsets)
            )

            while position > 0:

                end = offsets[position - 1][1]

                piece = remaining[:end].strip()

                if self.count_tokens(
                    prefix + "\n" + piece
                ) <= self.chunk_size:
                    break

                position -= 1

            if position == 0 or end <= 0:
                raise ValueError(
                    "Unable to split oversized text."
                )

            parts.append(piece)

            remaining = remaining[end:].strip()

        return parts

    def chunk_document(
        self,
        document: Document
    ) -> list[Document]:

        metadata = document.metadata
        text = document.page_content

        company = metadata["company"]
        year = metadata["year"]
        page = metadata["page"]

        years = self.extract_reporting_years(text)

        unit = self.identify_unit(text)

        prefix = (
            f"Company: {company} | "
            f"Report FY: {year} | "
            f"PDF Page: {page}"
        )

        if years:

            prefix += (
                "\nReporting columns: "
                + ", ".join(map(str, years))
            )

        if unit != "unspecified":
            prefix += f"\nPage unit: {unit}"

        chunks = []

        def add_chunk(
            body,
            chunk_type,
            extra_metadata=None
        ):

            body = body.strip()

            if not body:
                return

            content = prefix + "\n" + body

            token_count = self.count_tokens(content)

            if token_count > self.chunk_size:
                raise ValueError(
                    f"Chunk exceeds token limit: "
                    f"{token_count}"
                )

            chunk_index = len(chunks)

            chunk_id = self.generate_chunk_id(
                metadata["document_hash"],
                page,
                chunk_index,
                content
            )

            chunk_metadata = dict(metadata)

            chunk_metadata.update({
                "chunk_id": chunk_id,
                "chunk_index": chunk_index,
                "chunk_type": chunk_type,
                "token_count": token_count,
                "reporting_years": years,
                "page_unit": unit
            })

            if extra_metadata:
                chunk_metadata.update(extra_metadata)

            chunks.append(
                Document(
                    page_content=content,
                    metadata=chunk_metadata
                )
            )

        current_lines = []

        def flush_text():
            if current_lines:

                add_chunk(
                    "\n".join(current_lines),
                    "page_text"
                )

                current_lines.clear()

        for original_line in text.splitlines():

            line = " ".join(
                original_line.split()
            )

            if not line:
                continue

            financial_row = self.parse_financial_row(
                line,
                years
            )

            # Preserve recognized financial rows
            if financial_row:

                flush_text()

                metric = financial_row["metric"]

                values = financial_row["values"]

                formatted_values = []

                for fiscal_year, value in values.items():

                    display_value = (
                        value
                        if value is not None
                        else "Not reported"
                    )

                    formatted_values.append(
                        f"FY{fiscal_year}: {display_value}"
                    )

                body = (
                    f"Financial metric: "
                    f"{metric.replace('_', ' ')}\n"
                    f"Original row: {line}\n"
                    + "\n".join(formatted_values)
                )

                if self.count_tokens(
                    prefix + "\n" + body
                ) <= self.chunk_size:

                    add_chunk(
                        body,
                        "financial_row",
                        {
                            "metric": metric,
                            "financial_values": values
                        }
                    )

                    continue

            # Process remaining page text
            pieces = self.split_long_line(
                line,
                prefix
            )

            for piece in pieces:

                candidate = "\n".join(
                    current_lines + [piece]
                )

                if self.count_tokens(
                    prefix + "\n" + candidate
                ) <= self.chunk_size:

                    current_lines.append(piece)

                    continue

                # Save completed chunk
                add_chunk(
                    "\n".join(current_lines),
                    "page_text"
                )

                # Preserve whole-line overlap when possible
                overlap_lines = []

                for previous in reversed(current_lines):

                    proposed = (
                        [previous] + overlap_lines
                    )

                    overlap_text = "\n".join(proposed)

                    if self.count_tokens(
                        overlap_text
                    ) > self.chunk_overlap:

                        break

                    overlap_lines = proposed

                while overlap_lines:

                    combined = "\n".join(
                        overlap_lines + [piece]
                    )

                    if self.count_tokens(
                        prefix + "\n" + combined
                    ) <= self.chunk_size:
                        break

                    overlap_lines.pop(0)

                current_lines = overlap_lines + [piece]

        flush_text()

        return chunks

    def chunk_documents(
        self,
        documents: list[Document]
    ) -> list[Document]:

        all_chunks = []

        for document in documents:

            chunks = self.chunk_document(
                document
            )

            all_chunks.extend(chunks)

        return all_chunks


if __name__ == "__main__":

    print("\nLoading financial documents...")

    loader = FinancialPDFLoader(
        detect_tables=False
    )

    documents, reports = loader.load_directory(
        "data/raw_pdfs"
    )

    print("\nInitializing financial chunker...")

    chunker = FinancialChunker(
        chunk_size=200,
        chunk_overlap=30
    )

    print(
        "Embedding model token limit:",
        chunker.model_limit
    )

    print(
        "Configured chunk size:",
        chunker.chunk_size
    )

    print("\nGenerating chunks...")

    chunks = chunker.chunk_documents(
        documents
    )

    print("\n" + "=" * 60)
    print("FINANCIAL CHUNKING SUMMARY")
    print("=" * 60)

    print("Total input pages:", len(documents))
    print("Total generated chunks:", len(chunks))

    company_counts = Counter(
        chunk.metadata["company"]
        for chunk in chunks
    )

    type_counts = Counter(
        chunk.metadata["chunk_type"]
        for chunk in chunks
    )

    token_counts = [
        chunk.metadata["token_count"]
        for chunk in chunks
    ]

    if not token_counts:
        raise RuntimeError(
            "No chunks were generated."
        )

    print("\nCOMPANY DISTRIBUTION")

    for company, count in company_counts.items():
        print(f"{company}: {count} chunks")

    print("\nCHUNK TYPE DISTRIBUTION")

    for chunk_type, count in type_counts.items():
        print(f"{chunk_type}: {count}")

    print("\nTOKEN STATISTICS")

    print("Minimum tokens:", min(token_counts))
    print("Maximum tokens:", max(token_counts))

    print(
        "Average tokens:",
        round(sum(token_counts) / len(token_counts), 2)
    )

    print("Total tokens:", sum(token_counts))

    financial_chunks = [
        chunk for chunk in chunks
        if chunk.metadata["chunk_type"]
        == "financial_row"
    ]

    print("\nFINANCIAL METRIC DISTRIBUTION")

    metric_counts = Counter(
        chunk.metadata["metric"]
        for chunk in financial_chunks
    )

    for metric, count in metric_counts.items():
        print(f"{metric}: {count}")

    # Test 1: Chunk generation
    assert len(chunks) > 0

    print("\nChunk generation test passed.")

    # Test 2: Token limit
    assert all(
        chunk.metadata["token_count"]
        <= chunker.chunk_size
        for chunk in chunks
    )

    print("Token limit test passed.")

    # Test 3: Metadata preservation
    assert all(
        "company" in chunk.metadata
        and "year" in chunk.metadata
        and "page" in chunk.metadata
        and "source_file" in chunk.metadata
        for chunk in chunks
    )

    print("Metadata preservation test passed.")

    # Test 4: Unique chunk identifiers
    chunk_ids = [
        chunk.metadata["chunk_id"]
        for chunk in chunks
    ]

    assert len(chunk_ids) == len(set(chunk_ids))

    print("Unique chunk ID test passed.")

    # Test 5: Financial row detection
    assert financial_chunks

    print("Financial row detection test passed.")

    # Test 6: Page coverage
    input_pages = {
        (
            doc.metadata["document_hash"],
            doc.metadata["page"]
        )
        for doc in documents
    }

    output_pages = {
        (
            chunk.metadata["document_hash"],
            chunk.metadata["page"]
        )
        for chunk in chunks
    }

    assert input_pages == output_pages

    print("Page coverage test passed.")

    # Test 7: Accounting number normalization
    assert chunker.normalize_number(
        "(1,646)"
    ) == "-1646"

    assert chunker.normalize_number(
        "391,035"
    ) == "391035"

    assert chunker.normalize_number(
        "—"
    ) is None

    print("Numerical normalization test passed.")

    # Validate against observed financial statements

    expected_values = {
        ("Apple", 16, "revenue"): "391035",
        ("Apple", 16, "net_income"): "93736",
        ("Microsoft", 24, "revenue"): "245122",
        ("Microsoft", 24, "net_income"): "88136",
        ("Tesla", 10, "revenue"): "97690",
        ("Tesla", 10, "net_income"): "7153"
    }

    print("\n" + "=" * 60)
    print("REAL FINANCIAL VALUE VALIDATION")
    print("=" * 60)

    passed = 0

    for key, expected in expected_values.items():

        company, page, metric = key

        matches = [
            chunk for chunk in financial_chunks
            if chunk.metadata["company"] == company
            and chunk.metadata["page"] == page
            and chunk.metadata["metric"] == metric
        ]

        actual_values = [
            chunk.metadata["financial_values"].get("2024")
            for chunk in matches
        ]

        success = actual_values == [expected]

        if success:
            passed += 1

        print(
            f"{company} | {metric} | "
            f"Expected: {expected} | "
            f"Extracted: {actual_values} | "
            f"{'PASS' if success else 'FAIL'}"
        )

    print(
        f"\nFinancial validation: "
        f"{passed}/{len(expected_values)}"
    )

    print("\nSAMPLE FINANCIAL CHUNKS")

    for chunk in financial_chunks:

        key = (
            chunk.metadata["company"],
            chunk.metadata["page"],
            chunk.metadata["metric"]
        )

        if key in expected_values:

            print("\n" + "-" * 60)
            print(chunk.page_content)

            print(
                "Token count:",
                chunk.metadata["token_count"]
            )

    assert passed == len(expected_values), (
        "Some financial values require investigation."
    )

    print("\nAll financial chunking tests passed.")