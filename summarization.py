import os
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage
from langchain.text_splitter import RecursiveCharacterTextSplitter

SUMMARY_MODEL = "grok-3"
XAI_BASE_URL = "https://api.x.ai/v1"
MAX_CHARS_SINGLE_CALL = 12_000
CHUNK_SIZE_SUMMARY = 6_000
CHUNK_OVERLAP_SUMMARY = 200

MAP_PROMPT = """Summarize the following section of a legal/contract document.
Focus on: parties involved, key obligations, rights, deadlines, penalties, and important clauses.
Be concise.

Section:
{text}

Summary:"""

REDUCE_PROMPT = """Combine these section summaries into one structured summary.
Use headings: Parties, Key Terms, Obligations, Rights, Deadlines, Important Clauses.

Summaries:
{summaries}

Final Summary:"""

SINGLE_PROMPT = """Summarize the following contract.
Use headings: Parties, Key Terms, Obligations, Rights, Deadlines, Important Clauses.

Document:
{text}

Summary:"""


class ContractSummarizer:

    def __init__(self, api_key: str = ""):
        resolved_key = api_key or os.getenv("XAI_API_KEY", "")
        self.llm = ChatOpenAI(
            model=SUMMARY_MODEL,
            temperature=0.2,
            openai_api_key=resolved_key,
            openai_api_base=XAI_BASE_URL,
        )

    def _call_llm(self, prompt: str) -> str:
        messages = [
            SystemMessage(content="You are an expert legal document summarizer."),
            HumanMessage(content=prompt),
        ]
        return self.llm.invoke(messages).content

    def summarize(self, text: str) -> str:
        if len(text) <= MAX_CHARS_SINGLE_CALL:
            return self._call_llm(SINGLE_PROMPT.format(text=text))
        else:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=CHUNK_SIZE_SUMMARY,
                chunk_overlap=CHUNK_OVERLAP_SUMMARY,
            )
            chunks = splitter.split_text(text)
            chunk_summaries = []
            for i, chunk in enumerate(chunks):
                print(f"[Summarizer] chunk {i+1}/{len(chunks)}...")
                chunk_summaries.append(self._call_llm(MAP_PROMPT.format(text=chunk)))
            combined = "\n\n---\n\n".join(chunk_summaries)
            return self._call_llm(REDUCE_PROMPT.format(summaries=combined))