import json
import re
from pathlib import Path
from collections import Counter

from llm.financial_chatbot import FinancialChatbot


BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "holdout_ground_truth.json"

OUTPUT_DIR = BASE_DIR / "llm_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "generated_responses.json"


def save_results(results):
    temp_file = OUTPUT_FILE.with_suffix(".tmp")

    temp_file.write_text(
        json.dumps(results, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    temp_file.replace(OUTPUT_FILE)


def build_reference(item):
    company = item["company"]
    year = item["target_year"]
    metric = item["metric"].replace("_", " ")
    value = int(str(item["expected_value"]).replace(",", ""))

    return (
        f"{company}'s {metric} in FY{year} "
        f"was {value:,} million USD."
    )


def split_context(context):
    if not context:
        return []

    if isinstance(context, list):
        return context

    return [
        block.strip()
        for block in re.split(r"\n\n(?=\[\d+\])", context)
        if block.strip()
    ]


def main():

    questions = json.loads(
        INPUT_FILE.read_text(encoding="utf-8-sig")
    )

    results = []

    if OUTPUT_FILE.exists():
        results = json.loads(
            OUTPUT_FILE.read_text(encoding="utf-8")
        )

    completed = {
        row["id"]
        for row in results
        if row["status"] != "API_ERROR"
    }

    print("\nFINSIGHT AI — RESPONSE GENERATION")
    print("=" * 65)
    print("Total questions:", len(questions))
    print("Already completed:", len(completed))

    chatbot = FinancialChatbot()

    for index, item in enumerate(questions, start=1):

        question_id = item["id"]

        if question_id in completed:
            print(f"{question_id} | Cached response")
            continue

        print("\n" + "=" * 65)
        print(f"[{index}/{len(questions)}] {question_id}")
        print("Question:", item["question"])

        response = chatbot.chat(item["question"])

        contexts = split_context(
            response.get("retrieved_context", "")
        )

        record = {
            "id": question_id,
            "company": item["company"],
            "metric": item["metric"],
            "target_year": item["target_year"],
            "question": item["question"],
            "reference": build_reference(item),
            "expected_value": str(item["expected_value"]),
            "reference_page": item["reference_page"],
            "answer": response.get("answer", ""),
            "retrieved_contexts": contexts,
            "sources": response.get("sources", []),
            "status": response["status"],
            "citation_valid": response.get("citation_valid"),
            "input_tokens": response.get("input_tokens", 0),
            "output_tokens": response.get("output_tokens", 0),
            "retrieval_ms": response.get("retrieval_ms", 0),
            "generation_ms": response.get("generation_ms", 0),
            "total_ms": response.get("total_ms", 0),
            "eligible_for_llm_evaluation": (
                response["status"] == "SUCCESS"
                and bool(contexts)
            )
        }

        results = [
            row for row in results
            if row["id"] != question_id
        ]

        results.append(record)

        save_results(results)

        print("Status:", record["status"])
        print("Reference:", record["reference"])
        print("Answer:", record["answer"])
        print("Retrieved contexts:", len(contexts))
        print("Input tokens:", record["input_tokens"])
        print("Output tokens:", record["output_tokens"])

        if record["status"] == "SUCCESS" and not contexts:
            raise RuntimeError(
                "Retrieved context missing. Check financial_chatbot.py"
            )

        if record["status"] == "API_ERROR":
            print("API error encountered. Stopping generation.")
            break

    print("\n" + "=" * 65)
    print("RESPONSE GENERATION SUMMARY")
    print("=" * 65)

    status_counts = Counter(
        row["status"] for row in results
    )

    for status, count in status_counts.items():
        print(f"{status}: {count}")

    eligible = [
        row for row in results
        if row["eligible_for_llm_evaluation"]
    ]

    print("\nTotal records:", len(results))
    print("Eligible for LLM evaluation:", len(eligible))

    print(
        "Total input tokens:",
        sum(row["input_tokens"] for row in results)
    )

    print(
        "Total output tokens:",
        sum(row["output_tokens"] for row in results)
    )

    if results:
        print(
            "Average latency:",
            round(
                sum(row["total_ms"] for row in results)
                / len(results),
                2
            ),
            "ms"
        )

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()