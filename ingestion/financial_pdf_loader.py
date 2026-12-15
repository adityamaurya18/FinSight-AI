import re
import hashlib
from pathlib import Path
from dataclasses import dataclass

import pymupdf

from langchain_core.documents import Document


@dataclass
class ExtractionReport:
    """Store PDF extraction statistics."""

    company: str
    year: int
    source_file: str
    document_hash: str
    total_pages: int
    extracted_pages: int
    empty_pages: list[int]
    table_pages: list[int]
    table_detection_errors: list[int]
    total_words: int
    total_characters: int


class FinancialPDFLoader:
    """
    Extract financial PDFs page by page while
    preserving source metadata.
    """

    FINANCIAL_SECTIONS = {
        "income_statement": [
            "consolidated statements of operations",
            "consolidated statements of income",
            "income statements",
            "statement of income"
        ],

        "balance_sheet": [
            "consolidated balance sheets",
            "balance sheets",
            "balance sheet"
        ],

        "cash_flow_statement": [
            "consolidated statements of cash flows",
            "statements of cash flows",
            "cash flow statement",
            "cash flows"
        ],

        "risk_factors": [
            "risk factors",
            "business risks",
            "market risk"
        ],

        "revenue": [
            "net sales",
            "total revenue",
            "total revenues",
            "revenue recognition"
        ],

        "profitability": [
            "net income",
            "operating income",
            "gross profit",
            "net profit"
        ],

        "earnings_per_share": [
            "earnings per share",
            "diluted earnings",
            "basic earnings"
        ],

        "management_discussion": [
            "management's discussion",
            "management’s discussion",
            "results of operations"
        ]
    }

    def __init__(self, detect_tables=True):

        self.detect_tables = detect_tables

    @staticmethod
    def calculate_hash(pdf_path: Path) -> str:
        """Calculate SHA-256 hash of the PDF."""

        sha256 = hashlib.sha256()

        with pdf_path.open("rb") as file:

            for block in iter(
                lambda: file.read(1024 * 1024),
                b""
            ):
                sha256.update(block)

        return sha256.hexdigest()

    @staticmethod
    def extract_metadata(
        pdf_path: Path
    ) -> tuple[str, int]:
        """Extract company and year from filename."""

        match = re.fullmatch(
            r"(\d{4})_(.+)",
            pdf_path.stem
        )

        if not match:
            raise ValueError(
                f"Invalid filename: {pdf_path.name}. "
                "Expected format: YYYY_Company.pdf"
            )

        year = int(match.group(1))

        company = (
            match.group(2)
            .replace("_", " ")
            .strip()
        )

        if not company:
            raise ValueError("Company name is missing.")

        return company, year

    @staticmethod
    def clean_text(text: str) -> str:
        """Normalize text while preserving line breaks."""

        text = text.replace("\x00", " ")
        text = text.replace("\u00a0", " ")
        text = text.replace("\u200b", "")

        # Normalize excessive horizontal whitespace
        text = re.sub(r"[ \t]+", " ", text)

        # Remove excessive blank lines
        text = re.sub(r"\n\s*\n+", "\n\n", text)

        return text.strip()

    def identify_sections(
        self,
        text: str
    ) -> list[str]:
        """Identify financial topics using keywords."""

        normalized = " ".join(
            text.lower().split()
        )

        sections = []

        for section, keywords in (
            self.FINANCIAL_SECTIONS.items()
        ):

            if any(
                keyword in normalized
                for keyword in keywords
            ):
                sections.append(section)

        return sections or ["general"]

    def load(
        self,
        pdf_path
    ) -> tuple[list[Document], ExtractionReport]:

        pdf_path = Path(pdf_path)

        if not pdf_path.is_file():
            raise FileNotFoundError(
                f"PDF not found: {pdf_path}"
            )

        if pdf_path.suffix.lower() != ".pdf":
            raise ValueError(
                "Only PDF files are supported."
            )

        company, year = self.extract_metadata(
            pdf_path
        )

        document_hash = self.calculate_hash(
            pdf_path
        )

        documents = []

        empty_pages = []
        table_pages = []
        table_detection_errors = []

        total_words = 0
        total_characters = 0

        with pymupdf.open(pdf_path) as pdf:

            if pdf.needs_pass:
                raise ValueError(
                    f"Password-protected PDF: "
                    f"{pdf_path.name}"
                )

            total_pages = len(pdf)

            for page_number, page in enumerate(
                pdf,
                start=1
            ):

                raw_text = page.get_text(
                    "text",
                    sort=True
                )

                text = self.clean_text(raw_text)

                if not text:

                    empty_pages.append(page_number)

                    continue

                sections = self.identify_sections(
                    text
                )

                table_count = None

                if self.detect_tables:

                    try:
                        tables = page.find_tables()

                        table_count = len(
                            tables.tables
                        )

                        if table_count > 0:
                            table_pages.append(
                                page_number
                            )

                    except Exception as exc:

                        table_detection_errors.append(
                            page_number
                        )

                        print(
                            f"Table detection warning "
                            f"on page {page_number}: "
                            f"{exc}"
                        )

                word_count = len(text.split())
                character_count = len(text)

                total_words += word_count
                total_characters += character_count

                metadata = {
                    "company": company,
                    "year": str(year),
                    "source_file": pdf_path.name,
                    "document_hash": document_hash,
                    "page": page_number,
                    "pdf_page": page_number,
                    "total_pages": total_pages,
                    "financial_sections": sections,
                    "table_count": table_count,
                    "word_count": word_count,
                    "character_count": character_count,
                    "document_type": "financial_report",
                    "metadata_source": "filename",
                    "extraction_method": "pymupdf"
                }

                document = Document(
                    page_content=text,
                    metadata=metadata
                )

                documents.append(document)

        report = ExtractionReport(
            company=company,
            year=year,
            source_file=pdf_path.name,
            document_hash=document_hash,
            total_pages=total_pages,
            extracted_pages=len(documents),
            empty_pages=empty_pages,
            table_pages=table_pages,
            table_detection_errors=table_detection_errors,
            total_words=total_words,
            total_characters=total_characters
        )

        return documents, report

    def load_directory(
        self,
        directory
    ) -> tuple[list[Document], list[ExtractionReport]]:

        directory = Path(directory)

        if not directory.is_dir():
            raise NotADirectoryError(
                f"Directory not found: {directory}"
            )

        all_documents = []
        reports = []

        seen_hashes = set()

        pdf_files = sorted(
            path for path in directory.iterdir()
            if path.is_file()
            and path.suffix.lower() == ".pdf"
        )

        if not pdf_files:
            raise FileNotFoundError(
                "No PDF files found."
            )

        for pdf_file in pdf_files:

            print(f"\nProcessing: {pdf_file.name}")

            documents, report = self.load(
                pdf_file
            )

            if report.document_hash in seen_hashes:

                print(
                    f"Duplicate document skipped: "
                    f"{pdf_file.name}"
                )

                continue

            seen_hashes.add(
                report.document_hash
            )

            all_documents.extend(documents)
            reports.append(report)

        return all_documents, reports


if __name__ == "__main__":

    from collections import Counter

    loader = FinancialPDFLoader(
        detect_tables=True
    )

    documents, reports = loader.load_directory(
        "data/raw_pdfs"
    )

    print("\n" + "=" * 60)
    print("FINANCIAL PDF EXTRACTION SUMMARY")
    print("=" * 60)

    for report in reports:

        print("\nCompany:", report.company)
        print("Financial year:", report.year)
        print("File:", report.source_file)
        print("Total pages:", report.total_pages)
        print("Extracted pages:", report.extracted_pages)
        print("Empty pages:", report.empty_pages)

        print(
            "Pages with tables:",
            len(report.table_pages)
        )

        print(
            "Table detection errors:",
            report.table_detection_errors
        )

        print("Total words:", report.total_words)

        print(
            "Total characters:",
            report.total_characters
        )

        print(
            "Document hash:",
            report.document_hash[:20]
        )

        print("-" * 60)

    # Financial section statistics
    section_counts = Counter()

    for document in documents:

        section_counts.update(
            document.metadata["financial_sections"]
        )

    print("\nFINANCIAL SECTION DISTRIBUTION")

    for section, count in section_counts.most_common():

        print(f"{section}: {count} pages")

    print("\nOVERALL DATASET SUMMARY")

    print("PDF files processed:", len(reports))

    print(
        "Total PDF pages:",
        sum(r.total_pages for r in reports)
    )

    print(
        "Total extracted pages:",
        len(documents)
    )

    print(
        "Total words:",
        sum(r.total_words for r in reports)
    )

    print(
        "Total empty pages:",
        sum(len(r.empty_pages) for r in reports)
    )

    # Test 1: Document extraction
    assert len(documents) > 0

    print("\nDocument extraction test passed.")

    # Test 2: Metadata validation
    required_fields = [
        "company",
        "year",
        "source_file",
        "document_hash",
        "page",
        "financial_sections"
    ]

    assert all(
        all(
            field in document.metadata
            for field in required_fields
        )
        for document in documents
    )

    print("Metadata validation test passed.")

    # Test 3: Empty page exclusion
    assert all(
        document.page_content.strip()
        for document in documents
    )

    print("Empty page exclusion test passed.")

    # Test 4: Page number validation
    assert all(
        1 <= doc.metadata["page"]
        <= doc.metadata["total_pages"]
        for doc in documents
    )

    print("Page numbering test passed.")

    # Test 5: Hash validation
    assert all(
        len(report.document_hash) == 64
        for report in reports
    )

    print("Document hashing test passed.")

    # Test 6: Extraction accounting
    assert all(
        report.extracted_pages
        + len(report.empty_pages)
        == report.total_pages
        for report in reports
    )

    print("Extraction accounting test passed.")

    # Test 7: Unique documents
    assert len({
        report.document_hash
        for report in reports
    }) == len(reports)

    print("Document uniqueness test passed.")

    # Inspect candidate financial statement pages
    target_pages = {
        "Apple": 16,
        "Microsoft": 24,
        "Tesla": 10
    }

    print("\n" + "=" * 60)
    print("FINANCIAL STATEMENT PREVIEWS")
    print("=" * 60)

    for doc in documents:

        company = doc.metadata["company"]
        page = doc.metadata["page"]

        if target_pages.get(company) == page:

            print("\nCompany:", company)

            print("PDF Page:", page)

            print(
                "Financial sections:",
                doc.metadata["financial_sections"]
            )

            print(
                "Detected tables:",
                doc.metadata["table_count"]
            )

            print("\nExtracted text preview:\n")

            print(doc.page_content[:1500])

            print("-" * 60)

    print("\nAll PDF loader functional tests passed.")