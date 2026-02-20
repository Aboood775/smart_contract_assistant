import os
import time
import argparse
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage

from app.ingestion import ingest_file
from app.retrieval import RAGPipeline

XAI_BASE_URL = "https://api.x.ai/v1"

EVAL_QUESTIONS = [
    "What are the main parties involved in this contract?",
    "What are the payment terms?",
    "What is the duration or term of the contract?",
    "What are the termination conditions?",
    "Are there any confidentiality clauses?",
    "What are the penalties for breach of contract?",
]


@dataclass
class EvalResult:
    question: str
    answer: str
    latency_s: float
    llm_faithfulness_score: float = 0.0
    llm_relevance_score: float = 0.0


JUDGE_PROMPT = """You are an evaluation judge for a RAG system.
Score the answer:

1. Faithfulness (0.0–1.0): Does the answer only use info from the context?
2. Relevance (0.0–1.0): Does the answer address the question?

Respond ONLY in this format:
FAITHFULNESS: <score>
RELEVANCE: <score>

Question: {question}
Context: {context}
Answer: {answer}"""


def _judge(llm, question, context, answer):
    prompt = JUDGE_PROMPT.format(
        question=question,
        context=context,
        answer=answer,
    )

    response = llm.invoke(
        [
            SystemMessage(content="You are a strict evaluation judge."),
            HumanMessage(content=prompt),
        ]
    ).content.strip()

    faithfulness = 0.0
    relevance = 0.0

    for line in response.splitlines():
        if line.startswith("FAITHFULNESS:"):
            try:
                faithfulness = float(line.split(":")[1].strip())
            except:
                pass
        elif line.startswith("RELEVANCE:"):
            try:
                relevance = float(line.split(":")[1].strip())
            except:
                pass

    return faithfulness, relevance


def run_evaluation(doc_path: str, api_key: str):
    print(f"\n{'=' * 60}\nEvaluation Pipeline\n{'=' * 60}")

    vs, _ = ingest_file(doc_path, api_key)
    pipeline = RAGPipeline(vs, api_key)

    judge_llm = ChatOpenAI(
        model="grok-3",
        temperature=0,
        openai_api_key=api_key or os.getenv("XAI_API_KEY", ""),
        openai_api_base=XAI_BASE_URL,
    )

    results = []

    for i, q in enumerate(EVAL_QUESTIONS, 1):
        print(f"[Eval] Q{i}/{len(EVAL_QUESTIONS)}: {q}")

        start = time.time()
        answer = pipeline.ask(q)
        latency = round(time.time() - start, 2)

        docs_with_scores = vs.similarity_search_with_score(q, k=4)
        context = "\n\n".join(d.page_content for d, _ in docs_with_scores)

        faith, rel = _judge(judge_llm, q, context, answer)

        results.append(
            EvalResult(
                question=q,
                answer=answer,
                latency_s=latency,
                llm_faithfulness_score=faith,
                llm_relevance_score=rel,
            )
        )

        print(
            f"  Latency: {latency}s | "
            f"Faithfulness: {faith:.2f} | "
            f"Relevance: {rel:.2f}"
        )

    print(f"\n{'=' * 60}\nREPORT\n{'=' * 60}")
    print(f"{'Question':<45} {'Latency':>8} {'Faith':>6} {'Rel':>5}")
    print("-" * 68)

    for r in results:
        q_short = (
            r.question[:42] + "..."
            if len(r.question) > 42
            else r.question
        )

        print(
            f"{q_short:<45} "
            f"{r.latency_s:>7.2f}s "
            f"{r.llm_faithfulness_score:>6.2f} "
            f"{r.llm_relevance_score:>5.2f}"
        )

    avg_faith = sum(r.llm_faithfulness_score for r in results) / len(results)
    avg_rel = sum(r.llm_relevance_score for r in results) / len(results)
    avg_lat = sum(r.latency_s for r in results) / len(results)

    print("-" * 68)
    print(
        f"{'AVERAGE':<45} "
        f"{avg_lat:>7.2f}s "
        f"{avg_faith:>6.2f} "
        f"{avg_rel:>5.2f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--api_key",
        default="",
        help="xAI API key (optional if set in .env)",
    )
    parser.add_argument(
        "--doc",
        required=True,
        help="Path to PDF or DOCX contract",
    )

    args = parser.parse_args()
    run_evaluation(args.doc, args.api_key)