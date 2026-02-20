import os
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.schema import HumanMessage, SystemMessage
from langchain.memory import ConversationBufferWindowMemory
from .guardrails import apply_guardrails, is_safe_query  

TOP_K = 4
LLM_MODEL = "grok-3"
MAX_HISTORY_TURNS = 6
XAI_BASE_URL = "https://api.x.ai/v1"

SYSTEM_PROMPT = """You are a precise legal document assistant.
Answer questions strictly based on the provided document excerpts.

Rules:
- Only use information from the provided context.
- If the answer is not in the context, say: "I could not find this information in the document."
- Always cite the source chunk(s) at the end of your answer.
- Be concise but complete.
- Do NOT make up or infer information not present in the document."""


def _format_context(docs_with_scores: list) -> tuple[str, list, list[float]]:
    context_parts = []
    docs = []
    scores = []
    for doc, score in docs_with_scores:
        source = doc.metadata.get("source", "unknown")
        chunk_id = doc.metadata.get("chunk_id", "?")
        context_parts.append(f"[Source: {source}, Chunk #{chunk_id}]\n{doc.page_content}")
        docs.append(doc)
        scores.append(float(score))
    return "\n\n---\n\n".join(context_parts), docs, scores


def _build_citations(docs: list) -> str:
    seen = set()
    citations = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        chunk_id = doc.metadata.get("chunk_id", "?")
        key = f"{source}#{chunk_id}"
        if key not in seen:
            seen.add(key)
            citations.append(f"- **{source}** (Chunk #{chunk_id})")
    return "\n\n**Sources:**\n" + "\n".join(citations)


class RAGPipeline:

    def __init__(self, vectorstore: FAISS, api_key: str = ""):
        self.vectorstore = vectorstore
        resolved_key = api_key or os.getenv("XAI_API_KEY", "")
        self.llm = ChatOpenAI(
            model=LLM_MODEL,
            temperature=0.1,
            openai_api_key=resolved_key,
            openai_api_base=XAI_BASE_URL,
        )
        self.memory = ConversationBufferWindowMemory(k=MAX_HISTORY_TURNS)

    def ask(self, question: str) -> str:
        safe, reason = is_safe_query(question)
        if not safe:
            return reason

        docs_with_scores = self.vectorstore.similarity_search_with_score(question, k=TOP_K)
        context, docs, scores = _format_context(docs_with_scores)
        history = self.memory.load_memory_variables({}).get("history", "")

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=(
                f"Conversation so far:\n{history}\n\n"
                f"Document context:\n{context}\n\n"
                f"Question: {question}"
            )),
        ]

        response = self.llm.invoke(messages)
        answer = response.content
        citations = _build_citations(docs)
        full_answer = answer + citations
        full_answer = apply_guardrails(question, full_answer, docs, scores)
        self.memory.save_context({"input": question}, {"output": answer})
        return full_answer

    def reset_memory(self):
        self.memory.clear()