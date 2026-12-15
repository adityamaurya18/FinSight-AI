import re

from dataclasses import dataclass, asdict


@dataclass
class ParsedFinancialQuery:

    original_query: str
    company: str | None
    target_year: int | None
    metric: str | None
    query_type: str

    def to_dict(self):
        return asdict(self)


class FinancialQueryParser:
    """
    Rule-based financial query understanding.

    Extracts company names, fiscal years and
    standardized financial metrics.
    """

    COMPANY_ALIASES = {

        "Apple": [
            "apple",
            "apple inc",
            "aapl"
        ],

        "Microsoft": [
            "microsoft",
            "microsoft corporation",
            "msft"
        ],

        "Tesla": [
            "tesla",
            "tesla inc",
            "tsla"
        ]
    }

    METRIC_ALIASES = {

        "operating_income": [
            "operating income",
            "income from operations",
            "operating profit"
        ],

        "gross_profit": [
            "gross profit"
        ],

        "research_and_development": [
            "research and development",
            "research & development",
            "r&d",
            "r and d"
        ],

        "operating_expenses": [
            "operating expenses",
            "operating expenditure",
            "opex"
        ],

        "total_assets": [
            "total assets"
        ],

        "total_liabilities": [
            "total liabilities"
        ],

        "net_income": [
            "net income",
            "net profit",
            "profit after tax",
            "profit after taxes",
            "bottom line",
            "net earnings",
            "consolidated net profit",
            "consolidated net income"
        ],

        "revenue": [
            "total revenue",
            "total revenues",
            "annual revenue",
            "revenue",
            "revenues",
            "total sales",
            "annual sales",
            "net sales",
            "total net sales",
            "top line"
        ]
    }

    @staticmethod
    def normalize_text(text: str) -> str:

        text = text.lower()

        text = text.replace("’", "'")

        text = re.sub(
            r"\s+",
            " ",
            text
        )

        return text.strip()

    @staticmethod
    def contains_alias(text, alias):

        pattern = (
            r"(?<!\w)"
            + re.escape(alias)
            + r"(?!\w)"
        )

        return bool(re.search(pattern, text))

    def extract_companies(self, text):

        companies = []

        for company, aliases in (
            self.COMPANY_ALIASES.items()
        ):

            if any(
                self.contains_alias(text, alias)
                for alias in aliases
            ):
                companies.append(company)

        return companies

    @staticmethod
    def extract_years(text):

        years = re.findall(
            r"(?<!\w)(?:fy\s*[-:]?\s*)?"
            r"((?:19|20)\d{2})(?!\d)",
            text
        )

        return sorted({
            int(year)
            for year in years
        })

    def extract_metrics(self, text):

        metrics = set()

        for metric, aliases in (
            self.METRIC_ALIASES.items()
        ):

            if any(
                self.contains_alias(text, alias)
                for alias in aliases
            ):
                metrics.add(metric)

        # Handle separated profit-after-tax phrases
        if re.search(
            r"\bprofit\b.{0,60}\bafter taxes?\b",
            text
        ):
            metrics.add("net_income")

        return sorted(metrics)

    def parse(self, query: str):

        if not query.strip():
            raise ValueError(
                "Query cannot be empty."
            )

        text = self.normalize_text(query)

        companies = self.extract_companies(text)
        years = self.extract_years(text)
        metrics = self.extract_metrics(text)

        company = (
            companies[0]
            if len(companies) == 1
            else None
        )

        target_year = (
            years[0]
            if len(years) == 1
            else None
        )

        metric = (
            metrics[0]
            if len(metrics) == 1
            else None
        )

        comparison_pattern = (
            r"\b(compare|comparison|versus|vs|"
            r"difference|growth|grew|increase|"
            r"decrease|change|ratio|percentage|"
            r"margin|trend|yoy)\b"
        )

        explanation_pattern = (
            r"\b(why|explain|drivers|reasons|"
            r"causes|factors|risks)\b"
        )

        specialized_pattern = (
            r"\b(automotive|segment|services|"
            r"products|geographic|attributable|"
            r"common stockholders|per share)\b"
        )

        if (
            len(companies) > 1
            or len(years) > 1
            or len(metrics) > 1
            or re.search(comparison_pattern, text)
        ):

            query_type = "comparison"

        elif (
            re.search(explanation_pattern, text)
            or re.search(specialized_pattern, text)
        ):

            query_type = "general"

        elif metric and target_year:

            query_type = "financial_kpi"

        else:

            query_type = "general"

        return ParsedFinancialQuery(
            original_query=query,
            company=company,
            target_year=target_year,
            metric=metric,
            query_type=query_type
        )


if __name__ == "__main__":

    parser = FinancialQueryParser()

    test_cases = [
        (
            "What was Apple's revenue in FY2024?",
            "Apple",
            2024,
            "revenue"
        ),
        (
            "What was Apple's bottom line in 2022?",
            "Apple",
            2022,
            "net_income"
        ),
        (
            "How much profit did Microsoft earn "
            "after taxes in FY2023?",
            "Microsoft",
            2023,
            "net_income"
        ),
        (
            "What were Tesla's annual sales in 2022?",
            "Tesla",
            2022,
            "revenue"
        ),
        (
            "What was AAPL's operating profit in 2024?",
            "Apple",
            2024,
            "operating_income"
        ),
        (
            "How much did MSFT spend on R&D in 2023?",
            "Microsoft",
            2023,
            "research_and_development"
        ),
        (
            "What were TSLA's total assets in 2024?",
            "Tesla",
            2024,
            "total_assets"
        )
    ]

    for query, company, year, metric in test_cases:

        result = parser.parse(query)

        print("\nQuery:", query)
        print("Company:", result.company)
        print("Target year:", result.target_year)
        print("Metric:", result.metric)
        print("Query type:", result.query_type)

        assert result.company == company
        assert result.target_year == year
        assert result.metric == metric
        assert result.query_type == "financial_kpi"

    comparison = parser.parse(
        "Compare Apple and Tesla revenue in 2024."
    )

    assert comparison.query_type == "comparison"

    general = parser.parse(
        "What business risks does Apple face?"
    )

    assert general.query_type == "general"

    historical = parser.parse(
        "Compare Microsoft revenue in 2022 and 2023."
    )

    assert historical.query_type == "comparison"

    specialized = parser.parse(
        "What was Tesla automotive revenue in 2024?"
    )

    assert specialized.query_type == "general"

    print("\nAll financial query parser tests passed.")