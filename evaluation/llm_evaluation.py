import os
import json
import asyncio
import math
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv
from openai import AsyncOpenAI

from ragas.llms import llm_factory
from ragas.embeddings.base import embedding_factory

from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall
)

from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase

try:
    from deepeval.test_case import SingleTurnParams as Params
except ImportError:
    from deepeval.test_case import LLMTestCaseParams as Params


BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR.parent / ".env")

RESULTS_DIR = BASE_DIR / "llm_results"

INPUT_FILE = RESULTS_DIR / "generated_responses.json"
OUTPUT_FILE = RESULTS_DIR / "evaluation_scores.json"
SUMMARY_FILE = RESULTS_DIR / "evaluation_summary.json"

MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

# Start with one response to verify compatibility.
TEST_LIMIT = None 


def save_json(path, data):
    temp = path.with_suffix(".tmp")

    temp.write_text(
        json.dumps(data, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    temp.replace(path)


async def main():

    data = json.loads(
        INPUT_FILE.read_text(encoding="utf-8")
    )

    eligible = [
        row for row in data
        if row["eligible_for_llm_evaluation"]
    ]

    results = {}

    if OUTPUT_FILE.exists():
        results = json.loads(
            OUTPUT_FILE.read_text(encoding="utf-8")
        )

    print("\nFINSIGHT AI — LLM EVALUATION")
    print("=" * 65)
    print("Total questions:", len(data))
    print("Eligible responses:", len(eligible))
    print("Judge model:", MODEL)

    client = AsyncOpenAI()

    llm = llm_factory(
        MODEL,
        client=client
    )

    embeddings = embedding_factory(
        "openai",
        model="text-embedding-3-small",
        client=client
    )

    faithfulness = Faithfulness(llm=llm)

    relevancy = AnswerRelevancy(
        llm=llm,
        embeddings=embeddings
    )

    precision = ContextPrecision(llm=llm)
    recall = ContextRecall(llm=llm)

    correctness = GEval(
        name="Financial Correctness",
        model=MODEL,
        evaluation_steps=[
            "Compare the actual answer with the expected answer.",
            "Verify the company and financial metric.",
            "Verify the fiscal year.",
            "Verify the numerical amount and its scale.",
            "Accept equivalent financial terminology and formatting.",
            "Penalize incorrect amounts, units or unsupported claims.",
            "Treat omitted currency as a completeness issue."
        ],
        evaluation_params=[
            Params.INPUT,
            Params.ACTUAL_OUTPUT,
            Params.EXPECTED_OUTPUT
        ]
    )

    selected = (
        eligible[:TEST_LIMIT]
        if TEST_LIMIT is not None
        else eligible
    )

    for index, row in enumerate(selected, 1):

        qid = row["id"]

        print("\n" + "=" * 65)
        print(f"[{index}/{len(selected)}] {qid}")
        print("Question:", row["question"])

        record = results.setdefault(qid, {
            "id": qid,
            "company": row["company"],
            "question": row["question"],
            "scores": {}
        })

        scores = record["scores"]

        question = row["question"]
        answer = row["answer"]
        contexts = row["retrieved_contexts"]
        reference = row["reference"]

        metrics = {
            "faithfulness": (
                faithfulness,
                {
                    "user_input": question,
                    "response": answer,
                    "retrieved_contexts": contexts
                }
            ),
            "answer_relevancy": (
                relevancy,
                {
                    "user_input": question,
                    "response": answer
                }
            ),
            "context_precision": (
                precision,
                {
                    "user_input": question,
                    "retrieved_contexts": contexts,
                    "reference": reference
                }
            ),
            "context_recall": (
                recall,
                {
                    "user_input": question,
                    "retrieved_contexts": contexts,
                    "reference": reference
                }
            )
        }

        for name, (metric, arguments) in metrics.items():

            if name in scores:
                print(name, "| Cached:", scores[name])
                continue

            result = await metric.ascore(**arguments)

            value = float(result.value)

            if not math.isfinite(value):
                raise ValueError(f"Invalid score for {name}")

            scores[name] = round(value, 4)

            print(name, ":", scores[name])

            save_json(OUTPUT_FILE, results)

        if "geval_correctness" not in scores:

            test_case = LLMTestCase(
                input=question,
                actual_output=answer,
                expected_output=reference
            )

            await correctness.a_measure(test_case)

            value = float(correctness.score)

            if not math.isfinite(value):
                raise ValueError("Invalid G-Eval score")

            scores["geval_correctness"] = round(value, 4)

            record["geval_reason"] = correctness.reason

            save_json(OUTPUT_FILE, results)

        print(
            "G-Eval Correctness:",
            scores["geval_correctness"]
        )

    await client.close()

    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)

    metric_names = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "geval_correctness"
    ]

    summary = {
        "total_questions": len(data),
        "eligible_responses": len(eligible),
        "answer_coverage": round(
            len(eligible) / len(data), 4
        ),
        "judge_model": MODEL,
        "metrics": {}
    }

    eligible_ids = {row["id"] for row in eligible}

    for name in metric_names:

        values = [
            record["scores"][name]
            for qid, record in results.items()
            if qid in eligible_ids
            and name in record["scores"]
        ]

        if values:
            avg = round(mean(values), 4)

            summary["metrics"][name] = {
                "mean": avg,
                "count": len(values)
            }

            print(
                f"{name:<25} {avg:.4f} "
                f"({len(values)} responses)"
            )

    save_json(SUMMARY_FILE, summary)

    print("\nResults saved successfully.")


if __name__ == "__main__":
    asyncio.run(main())