"""Canned texts for the offline demo and the live prompt."""

SOURCE_TEXT = (
    "Retrieval-augmented generation (RAG) pairs a language model with a search step. Before the model "
    "answers, the system retrieves passages from a document store that are relevant to the question and "
    "places them in the prompt. This grounds the answer in material the model did not memorise, lets the "
    "knowledge base be updated without retraining, and makes citations possible because every passage has "
    "a source. The retrieval step is usually a vector similarity search over embeddings, sometimes combined "
    "with keyword search and a reranker. Chunking strategy matters: chunks that are too small lose context, "
    "chunks that are too large dilute the signal and waste tokens. Evaluation looks at two things separately: "
    "did the retriever find the right passages, and did the generator use them faithfully. Common failure "
    "modes are stale indexes, retrieving near-duplicates, and the model ignoring the context in favour of its "
    "prior beliefs. Production systems add caching, access control on documents, and logging of which "
    "passages were shown for every answer."
)

# A 60-word paragraph; repeated to build over-long outputs for the demo.
FILLER = (
    "Retrieval-augmented generation grounds a language model in retrieved passages so answers cite sources "
    "and stay current without retraining. The retriever, usually vector search with optional reranking, "
    "must find the right chunks; the generator must use them faithfully. Chunk size, index freshness and "
    "duplicate handling drive quality, and production systems add caching, access control and logging."
)


def words(n: int) -> str:
    """A text of exactly ``n`` words built from ``FILLER``."""
    pool = FILLER.split()
    return " ".join(pool[i % len(pool)] for i in range(n))


CANNED_OUTPUTS: dict[str, str] = {
    "summary_120_words": words(120),
    "summary_212_words": words(212),
    "json_valid": '{"title": "RAG in one page", "word_count": 120, "tags": ["rag", "retrieval"]}',
    "json_fenced": '```json\n{"title": "RAG in one page", "word_count": 120, "tags": ["rag"]}\n```',
    "json_missing_field": '{"title": "RAG in one page", "tags": ["rag"]}',
    "json_broken": '{"title": "RAG in one page", "word_count": 120,',
    "placeholders": "Dear [Insert customer name], your report is attached. Regards, {{agent_name}} TODO add signature",
    "clean_text": "Dear Ada, your report is attached. Regards, the support team",
    "report_complete": "# Summary\nRAG grounds answers.\n\n## Findings\nRetrieval quality dominates.\n\n## Recommendations\nRerank.",
    "report_missing_section": "# Summary\nRAG grounds answers.\n\n**Findings**\nRetrieval quality dominates.",
}

REPORT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "word_count": {"type": "integer"},
        "tags": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["title", "word_count"],
}
