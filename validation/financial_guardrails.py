import json
import re
import sqlite3

from pathlib import Path
from contextlib import closing

from rag.financial_query_parser import FinancialQueryParser
from rag.financial_retriever import FinancialRetriever


class FinancialGuardrails:

    def __init__(
        self,
        storage_path="data/faiss_store"
    ):

        self.db_path = (
            Path(storage_path) / "vectors.sqlite3"
        )

        if not self.db_path.is_file():
            raise FileNotFoundError(
                "Vector database missing."
            )

        self.parser = FinancialQueryParser()

        self.retriever = FinancialRetriever(
            storage_path=storage_path
        )

        self.model_name = (
            self.retriever.hybrid
            .vector_store.embeddings.model_name
        )

        self.available_data = self.load_available_data()

    def load_available_data(self):

        available = {}

        uri = (
            self.db_path.resolve().as_uri()
            + "?mode=ro"
        )

        with closing(
            sqlite3.connect(uri, uri=True)
        ) as conn:

            rows = conn.execute(
                """
                SELECT company, year, metadata
                FROM chunks
                WHERE model = ?
                """,
                (self.model_name,)
            ).fetchall()

        for company, report_year, raw_metadata in rows:

            metadata = json.loads(raw_metadata)

            if company not in available:
                available[company] = {
                    "report_years": set(),
                    "financial_years": set()
                }

            available[company]["report_years"].add(
                int(report_year)
            )

            values = metadata.get(
                "financial_values",
                {}
            )

            for year, value in values.items():

                if value is not None and year.isdigit():

                    available[company][
                        "financial_years"
                    ].add(int(year))

        return available

    @staticmethod
    def response(
        status,
        message,
        documents=None,
        evidence=None
    ):

        return {
            "status": status,
            "message": message,
            "documents": documents or [],
            "evidence": evidence or []
        }

    @staticmethod
    def resolve_metric(query, parsed_metric):

        text = query.lower()

        gross_profit_patterns = [
            r"after deducting (?:the )?cost of revenue",
            r"revenue minus cost of revenue",
            r"sales minus cost of goods sold",
            r"revenue less cost of sales"
        ]

        for pattern in gross_profit_patterns:

            if re.search(pattern, text):
                return "gross_profit"

        return parsed_metric

    def get_financial_evidence(
        self,
        company,
        metric,
        target_year
    ):

        documents = self.retriever.structured.search(
            company=company,
            metric=metric,
            target_year=target_year,
            top_k=10000
        )

        evidence = []

        for document in documents:

            metadata = document.metadata

            evidence.append({
                "company": company,
                "metric": metric,
                "year": target_year,
                "value": metadata.get("target_value"),
                "unit": metadata.get("page_unit"),
                "page": metadata.get("page"),
                "source": metadata.get("source_file"),
                "sections": metadata.get(
                    "financial_sections",
                    []
                )
            })

        return documents, evidence

    @staticmethod
    def validate_evidence(evidence):

        if not evidence:
            return "MISSING"

        value_units = {
            (
                item["value"],
                item["unit"]
            )
            for item in evidence
        }

        if len(value_units) > 1:
            return "CONFLICT"

        if any(
            item["unit"] in {
                None,
                "",
                "unspecified"
            }
            for item in evidence
        ):
            return "UNIT_UNVERIFIED"

        return "CONSISTENT"

    def process(self, query):

        if not query.strip():

            return self.response(
                "INVALID_QUERY",
                "Please enter a financial question."
            )

        parsed = self.parser.parse(query)

        normalized = self.parser.normalize_text(
            query
        )

        companies = self.parser.extract_companies(
            normalized
        )

        years = self.parser.extract_years(
            normalized
        )

        metric = self.resolve_metric(
            query,
            parsed.metric
        )

        # Guardrail 1: Unsupported company
        if not companies:

            return self.response(
                "UNSUPPORTED_OR_MISSING_COMPANY",
                "Please specify a supported company. "
                "Available companies: "
                + ", ".join(
                    sorted(self.available_data)
                )
            )

        for company in companies:

            if company not in self.available_data:

                return self.response(
                    "UNSUPPORTED_COMPANY",
                    f"No documents available for {company}."
                )

        # Guardrail 2: Unsupported financial years
        for company in companies:

            available_years = (
                self.available_data[company][
                    "financial_years"
                ]
                | self.available_data[company][
                    "report_years"
                ]
            )

            for year in years:

                if year not in available_years:

                    return self.response(
                        "UNAVAILABLE_YEAR",
                        f"No indexed financial evidence "
                        f"available for {company} "
                        f"in FY{year}."
                    )

        # Guardrail 3: Multiple reporting periods
        if len(years) > 1:

            return self.response(
                "MULTI_YEAR_REVIEW",
                "This question requires a "
                "multi-year financial comparison."
            )

        # Guardrail 4: Segment-specific requests
        if re.search(
            r"\b(automotive|segment|geographic|"
            r"services|products|per share|"
            r"attributable)\b",
            normalized
        ):

            return self.response(
                "SPECIALIZED_REVIEW",
                "This question requires segment-specific "
                "or accounting-specific evidence."
            )

        # Guardrail 5: Explanatory queries
        explanatory = bool(
            re.search(
                r"\b(why|explain|reasons|drivers|"
                r"factors|risks|causes)\b",
                normalized
            )
        )

        if explanatory:

            if len(companies) > 1:

                return self.response(
                    "MULTI_COMPANY_REVIEW",
                    "Multi-company explanations require "
                    "separate evidence review."
                )

            documents = self.retriever.hybrid.search(
                query=query,
                company=companies[0],
                top_k=10
            )

            documents = self.retriever.reranker.rerank(
                query=query,
                documents=documents,
                top_k=3
            )

            return self.response(
                "NARRATIVE_REVIEW",
                "Narrative evidence retrieved. "
                "Relevance and support require verification.",
                documents=documents
            )

        # Guardrail 6: Missing financial year
        if not years:

            return self.response(
                "MISSING_YEAR",
                "Please specify the financial year."
            )

        # Guardrail 7: Unknown financial metric
        if not metric:

            return self.response(
                "UNSUPPORTED_METRIC",
                "Please specify a supported financial metric."
            )

        # Avoid treating derived metrics as direct KPIs
        if re.search(
            r"\b(growth|grew|increase|decrease|"
            r"percentage|ratio|margin|trend|yoy)\b",
            normalized
        ):

            return self.response(
                "CALCULATION_REQUIRED",
                "This question requires a separate "
                "financial calculation."
            )

        target_year = years[0]

        all_documents = []
        all_evidence = []

        # Retrieve each company independently
        for company in companies:

            documents, evidence = (
                self.get_financial_evidence(
                    company=company,
                    metric=metric,
                    target_year=target_year
                )
            )

            validation = self.validate_evidence(
                evidence
            )

            if validation == "MISSING":

                return self.response(
                    "INSUFFICIENT_EVIDENCE",
                    f"No matching financial evidence "
                    f"for {company}, {metric}, "
                    f"FY{target_year}."
                )

            if validation == "CONFLICT":

                return self.response(
                    "NUMERICAL_CONFLICT",
                    f"Multiple financial values or units "
                    f"were found for {company}. "
                    f"Accounting context requires verification.",
                    evidence=evidence
                )

            if validation == "UNIT_UNVERIFIED":

                return self.response(
                    "UNIT_UNVERIFIED",
                    "Financial reporting units "
                    "could not be verified.",
                    evidence=evidence
                )

            all_documents.append(documents[0])
            all_evidence.append(evidence[0])

        return self.response(
            "CONSISTENT_EVIDENCE",
            "Matching financial evidence retrieved "
            "without detected numerical disagreement.",
            documents=all_documents,
            evidence=all_evidence
        )


if __name__ == "__main__":

    guardrails = FinancialGuardrails()

    print("\nAVAILABLE FINANCIAL DATA")

    for company, data in guardrails.available_data.items():

        print(
            company,
            sorted(data["financial_years"])
        )

    test_queries = [
        "What was Google's revenue in 2024?",
        "What was Apple's revenue in 2030?",
        "What was Tesla's revenue in 2015?",
        "What was Apple's revenue in 2024?",
        "What was Microsoft's net income in 2023?",
        "What was Tesla's gross profit in 2024?",
        "What was Apple's operating income in 2024?",
        "Compare Apple and Microsoft revenue in 2024.",
        "What was Tesla's automotive revenue in 2024?",
        "Why did Microsoft's operating income increase in 2024?",
        "How much did Microsoft earn after deducting "
        "cost of revenue in 2023?"
    ]

    for query in test_queries:

        print("\n" + "=" * 70)

        print("QUESTION:", query)

        result = guardrails.process(query)

        print("STATUS:", result["status"])

        print("MESSAGE:", result["message"])

        if result["evidence"]:

            for item in result["evidence"]:

                print(
                    f"Company: {item['company']} | "
                    f"Value: {item['value']} | "
                    f"Unit: {item['unit']} | "
                    f"Page: {item['page']}"
                )

    # Functional tests
    assert guardrails.process(
        "What was Google's revenue in 2024?"
    )["status"] == "UNSUPPORTED_OR_MISSING_COMPANY"

    assert guardrails.process(
        "What was Apple's revenue in 2030?"
    )["status"] == "UNAVAILABLE_YEAR"

    assert guardrails.process(
        "What was Tesla's revenue in 2015?"
    )["status"] == "UNAVAILABLE_YEAR"

    assert guardrails.resolve_metric(
        "How much did Microsoft earn after "
        "deducting cost of revenue in 2023?",
        "revenue"
    ) == "gross_profit"

    assert guardrails.validate_evidence([
        {"value": "100", "unit": "millions"},
        {"value": "200", "unit": "millions"}
    ]) == "CONFLICT"

    assert guardrails.validate_evidence([
        {"value": "100", "unit": "millions"},
        {"value": "100", "unit": "millions"}
    ]) == "CONSISTENT"

    print("\nAll guardrail functional tests passed.")