"""A small, line-by-line-friendly permission-aware RAG demonstration.

The important security rule is in ``retrieve``: documents are filtered by the
role's permissions *before* their text is embedded or sent to answer generation.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import TypedDict

# sentence-transformers uses PyTorch for this demo. Some existing environments
# also contain TensorFlow/Keras; telling Transformers not to auto-load that
# unrelated backend avoids Keras version conflicts and noisy TensorFlow startup.
os.environ.setdefault("USE_TF", "0")

# These are the three packages needed in mock mode.  A friendly error is more
# useful than a raw traceback when the script is run with the wrong interpreter.
try:
    import numpy as np
    from dotenv import load_dotenv
    from sentence_transformers import SentenceTransformer
except ModuleNotFoundError as error:
    missing_package = error.name or "a required package"
    requirements_path = Path(__file__).with_name("requirements.txt")
    install_command = f'"{sys.executable}" -m pip install -r "{requirements_path}"'
    raise SystemExit(
        f"Missing Python package: {missing_package}\n"
        "Install this project's dependencies with the SAME Python interpreter:\n"
        f"  {install_command}"
    ) from error


ROLE_ACCESS = {
    "external_user": {"public"},
    "researcher": {"public", "internal"},
    "director": {"public", "internal", "executive"},
}

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 3
# Mock mode has no language model to judge whether a passage answers a question.
# This intentionally simple threshold prevents obviously unrelated passages from
# being presented as an answer. Retrieval still returns and prints three results.
MOCK_EVIDENCE_THRESHOLD = 0.25
VALID_ACCESS_LEVELS = {"public", "internal", "executive"}


class Document(TypedDict):
    """The fields stored for each policy document."""

    id: str
    title: str
    access_level: str
    text: str


class SearchResult(TypedDict):
    """An authorised document plus its similarity score."""

    document: Document
    score: float


def parse_args() -> argparse.Namespace:
    """Read the role and question from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--role",
        required=True,
        help="external_user, researcher, or director",
    )
    parser.add_argument("--question", required=True, help="Question to ask about the policies")
    return parser.parse_args()


def validate_role(role: str) -> set[str]:
    """Return a role's permissions, or stop on an unknown role."""
    if role not in ROLE_ACCESS:
        valid_roles = ", ".join(ROLE_ACCESS)
        raise ValueError(f"Unknown role '{role}'. Choose one of: {valid_roles}")
    return ROLE_ACCESS[role]


def load_documents(path: Path) -> list[Document]:
    """Load the six documents and validate their small, expected JSON schema."""
    with path.open(encoding="utf-8") as file:
        raw_documents = json.load(file)

    # Fail early with a readable message if someone edits documents.json badly.
    if not isinstance(raw_documents, list):
        raise ValueError("documents.json must contain a JSON list")
    if len(raw_documents) != 6:
        raise ValueError(f"Expected 6 documents, found {len(raw_documents)}")

    required_fields = {"id", "title", "access_level", "text"}
    documents: list[Document] = []
    seen_ids: set[str] = set()
    for position, item in enumerate(raw_documents, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Document {position} must be a JSON object")

        missing = required_fields - item.keys()
        if missing:
            raise ValueError(f"Document {position} is missing fields: {sorted(missing)}")
        if any(not isinstance(item[field], str) or not item[field].strip() for field in required_fields):
            raise ValueError(f"Document {position} fields must be non-empty strings")
        if item["access_level"] not in VALID_ACCESS_LEVELS:
            raise ValueError(f"Invalid access level in document {item['id']}")
        if item["id"] in seen_ids:
            raise ValueError(f"Duplicate document ID: {item['id']}")

        seen_ids.add(item["id"])
        documents.append(item)
    return documents


def cosine_scores(query_vector: np.ndarray, document_vectors: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between one query and every document."""
    # cosine(A, B) = dot(A, B) / (length(A) * length(B)).
    query_norm = np.linalg.norm(query_vector)
    document_norms = np.linalg.norm(document_vectors, axis=1)
    # 1e-12 avoids division by zero if an embedding were ever an all-zero vector.
    denominators = np.maximum(query_norm * document_norms, 1e-12)
    return (document_vectors @ query_vector) / denominators


def retrieve(
    question: str,
    documents: list[Document],
    allowed_levels: set[str],
    model: SentenceTransformer,
) -> list[SearchResult]:
    """Permission-filter first, then embed and rank only authorised documents."""
    # SECURITY BOUNDARY: restricted text is removed before model.encode is called.
    # Therefore an unauthorised document cannot reach ranking or generation.
    authorised = [doc for doc in documents if doc["access_level"] in allowed_levels]
    if not authorised:
        return []

    # The transformer turns each piece of text into a numeric meaning vector.
    document_vectors = np.asarray(model.encode([doc["text"] for doc in authorised]))
    query_vector = np.asarray(model.encode(question))
    scores = cosine_scores(query_vector, document_vectors)

    # argsort is ascending, so reverse it and retain at most the best three.
    ranked_indexes = np.argsort(scores)[::-1][:TOP_K]
    return [
        {"document": authorised[index], "score": float(scores[index])}
        for index in ranked_indexes
    ]


def build_prompt(question: str, results: list[SearchResult]) -> str:
    """Build the same grounded prompt used by real LLM mode."""
    context = "\n\n".join(
        f"[{result['document']['id']}] {result['document']['text']}"
        for result in results
    )
    return f"""Answer the question using only the supplied context.
Do not use outside knowledge. Cite document IDs in square brackets.
If the context does not contain enough evidence, say exactly:
Insufficient evidence in the accessible documents

Context:
{context or "(No accessible context)"}

Question: {question}
Answer:"""


def generate_mock(results: list[SearchResult]) -> tuple[str, list[str]]:
    """Create a predictable, key-free answer from short retrieved excerpts."""
    # Keep only retrieved passages that clear the simple evidence threshold. This
    # prevents lower-ranked, unrelated passages from padding an otherwise good
    # answer. A production system would need a better evidence-quality check.
    relevant_results = [
        result for result in results if result["score"] >= MOCK_EVIDENCE_THRESHOLD
    ]
    if not relevant_results:
        return "Insufficient evidence in the accessible documents", []

    parts: list[str] = []
    sources: list[str] = []
    for result in relevant_results:
        document = result["document"]
        first_sentence = document["text"].split(".")[0].strip()
        parts.append(f"{first_sentence}. [{document['id']}]")
        sources.append(document["id"])
    return " ".join(parts), sources


def generate_real(question: str, results: list[SearchResult]) -> tuple[str, list[str]]:
    """Send authorised context to an OpenAI-compatible chat endpoint."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "USE_REAL_LLM=true, but OPENAI_API_KEY is missing. "
            "Set the key or use USE_REAL_LLM=false."
        )

    # Imported only in real mode, so mock mode never needs an API key. The SDK is
    # listed in requirements.txt, but this guard also gives a clear diagnostic.
    try:
        from openai import OpenAI
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Real LLM mode requires the OpenAI SDK. Run: "
            f'"{sys.executable}" -m pip install openai'
        ) from error

    client_options: dict[str, str] = {"api_key": api_key}
    if os.getenv("OPENAI_BASE_URL"):
        client_options["base_url"] = os.environ["OPENAI_BASE_URL"]
    client = OpenAI(**client_options)

    response = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[{"role": "user", "content": build_prompt(question, results)}],
        temperature=0,
    )
    answer = response.choices[0].message.content or ""
    sources = [result["document"]["id"] for result in results]
    return answer, sources


def main() -> None:
    """Run retrieval and generation, then print an inspectable result."""
    load_dotenv()
    args = parse_args()

    try:
        if not args.question.strip():
            raise ValueError("Question must not be empty")

        allowed_levels = validate_role(args.role)
        document_path = Path(__file__).with_name("documents.json")
        documents = load_documents(document_path)

        # Validate API configuration before loading the embedding model, which
        # avoids unnecessary work when real mode was configured incorrectly.
        use_real_llm = os.getenv("USE_REAL_LLM", "false").strip().lower() == "true"
        if use_real_llm and not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError(
                "USE_REAL_LLM=true, but OPENAI_API_KEY is missing. "
                "Set the key or use USE_REAL_LLM=false."
            )

        print(f"User role: {args.role}")
        print(f"Allowed access levels: {', '.join(sorted(allowed_levels))}")
        print(f"Embedding model: {EMBEDDING_MODEL}")

        # On the first run, sentence-transformers downloads this model. Later
        # runs normally reuse the copy in the local model cache.
        model = SentenceTransformer(EMBEDDING_MODEL)
        results = retrieve(args.question, documents, allowed_levels, model)

        print("\nRetrieved documents:")
        for result in results:
            document = result["document"]
            print(
                f"- {document['id']} | {document['access_level']} | "
                f"similarity={result['score']:.4f} | {document['title']}"
            )

        # Only the explicit value "true" enables a paid/network API request.
        if use_real_llm:
            answer, sources = generate_real(args.question, results)
            mode = "real LLM"
        else:
            answer, sources = generate_mock(results)
            mode = "mock"

        print(f"\nAnswer ({mode} mode):\n{answer}")
        print(f"\nSources: {', '.join(sources) if sources else 'None'}")
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
        raise SystemExit(f"Error: {error}") from error


if __name__ == "__main__":
    main()
