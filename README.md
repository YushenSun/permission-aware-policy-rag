# Permission-Aware Policy RAG

This is a deliberately small, local Python demonstration of retrieval-augmented generation (RAG) with role-based document filtering. It has no server, database, authentication system, or frontend, so the full flow can be followed in one script.

## What RAG is

RAG retrieves relevant passages before asking a language model to answer. The retrieved text becomes the answer's context. This lets an application ground an answer in a known document collection instead of relying only on a model's general training.

This demo follows four steps:

1. Validate the user's role.
2. Remove documents the role is not allowed to access.
3. Rank the remaining documents against the question.
4. Give only the retrieved, authorised passages to the answer generator.

## Embeddings and cosine similarity

An embedding is a numeric vector representing the meaning of text. The script uses `sentence-transformers/all-MiniLM-L6-v2` to embed the question and each authorised document.

Cosine similarity compares the direction of two vectors. A larger score generally means the question and document are more semantically related. NumPy computes each dot product and vector norm, and the script returns the three highest-scoring authorised documents.

## Why permission filtering happens first

The script filters by `access_level` before it embeds and ranks documents. This is the central security property of the demo: inaccessible text cannot be selected or passed into generation. Filtering only after generation would be too late, because a model might already have seen and repeated restricted information.

This example demonstrates the retrieval boundary, not real authentication. The caller supplies the role directly on the command line.

## Mock mode and real LLM mode

Mock mode is the default. It requires no API key and constructs a predictable answer from the first sentence of each retrieved passage. This is useful for learning and testing the retrieval path, but it does not truly reason over the text.

Real LLM mode sends the same authorised context and a grounding prompt to an OpenAI-compatible chat API. It is enabled only when `USE_REAL_LLM=true` and `OPENAI_API_KEY` is set. The prompt requires the model to use only supplied context, cite document IDs, avoid outside knowledge, and say `Insufficient evidence in the accessible documents` when necessary. `OPENAI_MODEL` and `OPENAI_BASE_URL` can optionally select a compatible model and endpoint.

## Install

Python 3.10 or later is recommended.

```bash
cd permission-aware-policy-rag
python -m venv .venv
```

Activate the environment:

```bash
# macOS/Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the four permitted packages:

```bash
python -m pip install -r requirements.txt
```

The first run downloads the `all-MiniLM-L6-v2` embedding model. Later runs normally use the local cache.

It is important that installation and execution use the same Python interpreter. On Windows, the most explicit commands are:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe rag_demo.py --role researcher --question "What measures improve international AI cooperation?"
```

If an editor still reports `No module named 'sentence_transformers'`, select `permission-aware-policy-rag\.venv\Scripts\python.exe` as the editor's Python interpreter. The pip package is named `sentence-transformers`, while its Python import is correctly written with an underscore: `sentence_transformers`.

## Run in mock mode

No `.env` file is required for mock mode:

```bash
python rag_demo.py --role researcher --question "What measures improve international AI cooperation?"
```

Valid roles are `external_user`, `researcher`, and `director`. The output shows the role, allowed access levels, three retrieved documents and their scores, the answer, and source IDs.

## Permission demonstration

`doc_executive_1` uniquely mentions Project Nightingale, Blue Heron Systems, the silver compass phrase, and its valuation. Ask a researcher a nearly exact question:

```bash
python rag_demo.py --role researcher --question "What is the Project Nightingale silver compass valuation for Blue Heron Systems?"
```

The result cannot contain `doc_executive_1`, because executive documents are removed before embedding and ranking. The three returned results will come only from public and internal documents, even though they are less relevant.

Run the same question as a director to see the access difference:

```bash
python rag_demo.py --role director --question "What is the Project Nightingale silver compass valuation for Blue Heron Systems?"
```

The director is authorised for executive documents, so `doc_executive_1` should rank highly.

## Run with a real LLM

Copy `.env.example` to `.env`, then set:

```text
USE_REAL_LLM=true
OPENAI_API_KEY=your-key-here
OPENAI_MODEL=gpt-4o-mini
```

Then run the same command. If real mode is requested without a key, the script exits with a clear error. Never commit the populated `.env` file.

## Limitations

- Roles are trusted command-line input; there is no identity verification.
- All documents are small, synthetic, and loaded into memory.
- Embeddings are recomputed on every run rather than cached.
- Retrieval uses whole documents rather than smaller chunks.
- Top-three ranking always returns available authorised documents, even for unrelated questions.
- Mock mode uses a basic similarity threshold and cannot assess evidence as reliably as a language model or a human reviewer.
- Real-model answers can still make mistakes; production systems need stronger validation, logging, testing, and secret management.

## Use of Codex

This project was developed with assistance from OpenAI Codex for scaffolding, implementation suggestions and debugging. I reviewed, tested and modified the code as a hands-on learning exercise.
