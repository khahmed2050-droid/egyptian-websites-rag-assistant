# Egyptian Websites RAG Assistant

A retrieval-augmented assistant for questions and grounded recommendations about 140 Egypt-related websites across 14 categories.

## Current production configuration

- Python 3.11
- `intfloat/multilingual-e5-small`
- `passage: ` prefix for chunk embeddings
- `query: ` prefix for query embeddings
- normalized float32 vectors with 384 dimensions
- persistent ChromaDB collection using cosine distance
- hybrid semantic + BM25 retrieval
- selected hybrid alpha: `0.65`
- strict grounded prompt as the production default

There is no hashing or local vector-store fallback in the indexing, retrieval, or Streamlit runtime. A missing E5 model, invalid configuration, or unavailable Chroma collection raises a visible error instead of silently changing backends.

## Pipeline

```text
raw JSONL
→ standard documents
→ deterministic Arabic preprocessing
→ adaptive semantic chunks
→ multilingual E5 embeddings
→ persistent ChromaDB
→ TF-IDF / BM25 / semantic / hybrid evaluation
→ context package
→ strict grounded prompting
→ Streamlit UI
```

The current deterministic build contains:

- 140 documents
- 1,500 chunks
- 100 websites with 11 chunks and 40 websites with 10 chunks
- chunk sizes from 41 to 85 words
- a `1500 × 384` normalized float32 embedding matrix
- 1,500 records in the `website_rag_chunks` Chroma collection

## Project layout

| Path | Purpose |
|---|---|
| `01_documents.py` | Convert the source JSONL into standard documents |
| `02_preprocessing.py` | Normalize Arabic while preserving raw text |
| `03_chunking.py` | Create deterministic semantic chunks |
| `04_vector_representation.py` | Generate real E5 passage/query embeddings |
| `05_create_chroma_store.py` | Build and validate persistent ChromaDB |
| `06_retrieve_context.py` | TF-IDF, BM25, semantic, hybrid, and context packaging |
| `07_prompting.py` | Strict grounded prompting and OpenRouter integration |
| `evaluation/evaluate_retrieval.py` | Metrics, alpha tuning, context experiments, prompt comparison, and failure analysis |
| `streamlit_app.py` | Cached Streamlit application |
| `tests/` | Pipeline, prompting, evaluation, and runtime readiness tests |

## Install locally

Use Python 3.11:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The dependency versions in `requirements.txt` are pinned to the tested environment.

## Build or refresh artifacts

For a fresh full build, run the stages in order:

```powershell
python .\01_documents.py
python .\02_preprocessing.py
python .\03_chunking.py
python .\04_vector_representation.py
python .\05_create_chroma_store.py
python .\evaluation\evaluate_retrieval.py
```

The first E5 run downloads the model from Hugging Face into `.model_cache/`. That cache is intentionally ignored by Git; Streamlit Cloud downloads the same fixed model when the app first needs semantic retrieval.

The Streamlit runtime loads prepared artifacts. It never rebuilds embeddings or ChromaDB for a user request.

## OpenRouter configuration

Retrieval works without an OpenRouter key. When the key is missing, the app shows retrieved sources and a clear configuration message without attempting an LLM call.

Set local environment variables outside source control:

```powershell
$env:OPENROUTER_API_KEY = "<set-locally>"
$env:OPENROUTER_MODEL = "openai/gpt-4o-mini"
```

Alternatively, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and set the value locally. Never commit `.env` or `.streamlit/secrets.toml`.

## Run Streamlit

From the repository root:

```powershell
python -m streamlit run streamlit_app.py
```

Default local URL: `http://localhost:8501`

The app:

- caches the retrieval and prompting resources once;
- uses hybrid retrieval and alpha `0.65` from `data/runtime_config.json`;
- shows answers and metadata-backed clickable sources;
- handles empty queries, missing credentials, missing model/store artifacts, no context, and API errors.

## Real-E5 evaluation at K=3

The evaluation uses 28 manually labeled queries.

| Retriever | Precision@3 | Recall@3 | Hit Rate@3 | MRR |
|---|---:|---:|---:|---:|
| TF-IDF | 0.3571 | 0.6589 | 0.8214 | 0.7976 |
| BM25 | 0.3333 | 0.6446 | 0.7500 | 0.7500 |
| Semantic | 0.3690 | 0.7095 | 0.8929 | 0.8155 |
| Hybrid (`alpha=0.65`) | **0.4405** | **0.7577** | **0.9286** | **0.8690** |

Tested alpha values: `0.20`, `0.35`, `0.50`, `0.65`, and `0.80`. Values `0.65` and `0.80` tied on the recorded metrics; deterministic first-best selection chose `0.65`.

Evaluation also produces:

- five context-package experiments;
- weak, better, and strict prompt comparisons;
- three weakest-case analyses;
- `data/runtime_config.json` for production.

## Tests

```powershell
$env:HF_HUB_OFFLINE = "1"
python -m unittest discover -s tests -v
```

Offline mode in this command means “use the already downloaded real E5 model.” It does not enable any alternate embedding implementation.

## Streamlit Community Cloud

See [DEPLOYMENT.md](DEPLOYMENT.md) for the exact manual GitHub and Streamlit steps. Important deployment inputs are:

- entrypoint: `streamlit_app.py`
- Python version: `3.11`, selected in Advanced settings
- dependencies: root `requirements.txt`
- secrets: entered only in Streamlit’s Secrets field
- required prepared artifacts: `data/chunks.json`, `data/embedding_config.json`, `data/chroma_store_config.json`, `data/runtime_config.json`, and `chroma_store/`

Official references:

- [Deploy an app](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
- [App dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)
- [Secrets management](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)

## Scope and limitations

- The knowledge base covers only the included 140 websites.
- Prices, stock, schedules, offers, and other live information must be checked on official sites.
- Prompt comparison outputs are deterministic offline demonstrations when no OpenRouter key is configured.
- Initial semantic retrieval on a new machine includes E5 model download/load time.
