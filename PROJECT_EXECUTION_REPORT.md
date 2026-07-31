# Deployment Readiness Report

## Outcome

The Egyptian Websites RAG project is ready for user-approved GitHub staging and Streamlit Community Cloud deployment.

No GitHub push or Streamlit deployment was performed.

Production runtime:

- Python `3.11.15`
- `intfloat/multilingual-e5-small`
- `sentence_transformers_e5`
- normalized float32 embeddings
- real persistent ChromaDB
- cosine distance
- hybrid retrieval with alpha `0.65`
- strict prompt default

Runtime scans found no hashing or local-store fallback references.

## Git inspection limitation

The requested Git inspection was attempted first:

```powershell
git status --short
git diff --stat
git diff -- 04_vector_representation.py 05_create_chroma_store.py 06_retrieve_context.py requirements.txt
```

The directory has no `.git` metadata. Git returned:

```text
fatal: not a git repository (or any of the parent directories): .git
```

Therefore, the file split below is based on the recorded execution state and filesystem audit rather than a repository diff.

## Files changed before the resumed run

Source/configuration changes:

- `requirements.txt` — initial compatible direct-dependency pins
- `04_vector_representation.py` — fixed real E5 backend; hashing backend removed
- `05_create_chroma_store.py` — real ChromaDB only; full record validation
- `06_retrieve_context.py` — real E5/Chroma configuration enforcement

Generated before the resumed run:

- `data/documents.json`
- `data/documents_clean.json`
- `data/chunks.json`
- `data/chunk_embeddings.npy`
- `data/embedding_config.json`

The initial real-E5 generation wrote valid artifacts but exited nonzero when CP1252 attempted to print the Arabic smoke query.

## Files changed during the resumed run

- `04_vector_representation.py` — UTF-8 stdout/stderr configuration and ASCII-safe console fallback
- `requirements.txt` — added pinned `nbclient` and `ipykernel`
- `run_pipeline.py` — UTF-8 subprocess environment for Windows
- `tests/test_pipeline.py`
- `tests/test_prompting_and_evaluation.py`
- `tests/test_runtime_readiness.py`
- `tests/e2e_smoke.py`
- `README.md`
- `DEPLOYMENT.md`
- `.gitignore`
- `.env.example`
- `.streamlit/secrets.toml.example`
- `rag_pipeline_walkthrough.ipynb`
- `PROJECT_EXECUTION_REPORT.md`

Regenerated real artifacts:

- `data/chunk_embeddings.npy`
- `data/embedding_config.json`
- `data/chroma_store_config.json`
- `data/runtime_config.json`
- `chroma_store/chroma.sqlite3`
- `chroma_store/<Chroma segment files>`
- `evaluation/outputs/alpha_comparison.csv`
- `evaluation/outputs/context_experiments.json`
- `evaluation/outputs/error_analysis.json`
- `evaluation/outputs/metrics_summary.csv`
- `evaluation/outputs/prompt_comparison.json`
- `evaluation/outputs/retrieval_results.csv`

The old generated local fallback store directory was removed and replaced by the real Chroma persistence files. Source data and evaluation files were not deleted.

## Material commands executed

Environment setup and dependency installation:

```powershell
.\.tools\uv\uv.exe venv --python 3.11 --python-preference only-managed .venv
.\.tools\uv\uv.exe pip install --python .\.venv\Scripts\python.exe -r .\requirements.txt
.\.tools\uv\uv.exe pip install --python .\.venv\Scripts\python.exe nbclient ipykernel
```

Initial deterministic stages, run before the resume:

```powershell
.\.venv\Scripts\python.exe .\01_documents.py
.\.venv\Scripts\python.exe .\02_preprocessing.py
.\.venv\Scripts\python.exe .\03_chunking.py
```

Steps 1–3 were not rerun after the resume. Their module validators passed against the existing artifacts.

Exact resumed E5 command:

```powershell
.\.venv\Scripts\python.exe .\04_vector_representation.py
```

The first resumed attempt was blocked by the execution sandbox’s socket policy during a Hugging Face cache HEAD request. The exact same command was rerun with approved network access and exited `0`.

Chroma and evaluation:

```powershell
.\.venv\Scripts\python.exe .\05_create_chroma_store.py
$env:HF_HUB_OFFLINE='1'; $env:OPENROUTER_API_KEY=''; .\.venv\Scripts\python.exe .\evaluation\evaluate_retrieval.py
```

Notebook execution:

```powershell
$env:HF_HUB_OFFLINE='1'
$env:OPENROUTER_API_KEY=''
.\.venv\Scripts\python.exe -c "from pathlib import Path; import nbformat; from nbclient import NotebookClient; root=Path('.').resolve(); path=root/'rag_pipeline_walkthrough.ipynb'; nb=nbformat.read(path,as_version=4); client=NotebookClient(nb,timeout=300,kernel_name='python3',resources={'metadata':{'path':str(root)}}); client.execute(); nbformat.write(nb,path)"
```

Tests and end-to-end validation:

```powershell
$env:PYTHONIOENCODING='utf-8'
$env:HF_HUB_OFFLINE='1'
$env:OPENROUTER_API_KEY=''
$env:MPLCONFIGDIR=(Join-Path (Resolve-Path '.').Path '.cache\matplotlib')
.\.venv\Scripts\python.exe .\tests\e2e_smoke.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Local Streamlit:

```powershell
$env:PYTHONIOENCODING='utf-8'
$env:HF_HUB_OFFLINE='1'
$env:OPENROUTER_API_KEY=''
.\.venv\Scripts\python.exe -m streamlit run .\streamlit_app.py --server.headless=true --server.port=8501 --browser.gatherUsageStats=false
```

Git-ignore audit used a temporary bare Git directory under ignored `.cache/`:

```powershell
git init --bare .cache\gitignore-audit.git
git --git-dir=.cache\gitignore-audit.git --work-tree=. check-ignore -v --no-index .env .streamlit/secrets.toml .venv .python .tools .uv-cache .model_cache .cache
git --git-dir=.cache\gitignore-audit.git --work-tree=. status --porcelain --untracked-files=all
```

The temporary audit Git directory was removed after validation.

## Package versions

| Package | Version |
|---|---:|
| Python | 3.11.15 |
| numpy | 2.4.6 |
| pandas | 2.3.3 |
| scikit-learn | 1.9.0 |
| requests | 2.34.2 |
| torch | 2.13.0+cpu |
| transformers | 5.14.1 |
| sentence-transformers | 5.6.1 |
| chromadb | 1.5.9 |
| streamlit | 1.60.0 |
| nbformat | 5.10.4 |
| nbclient | 0.11.0 |
| ipykernel | 7.3.0 |
| matplotlib | 3.11.1 |

## E5 validation

- Step exit code: `0`
- Model: `intfloat/multilingual-e5-small`
- Backend: `sentence_transformers_e5`
- Chunk prefix: `passage: `
- Query prefix: `query: `
- Embedded field: `search_text`
- Shape: `(1500, 384)`
- Dtype: `float32`
- Finite values: passed; no NaN or Infinity
- L2 normalization: passed
- Norm range: `0.9999998807907104` to `1.0000001192092896`
- `data/chunk_embeddings.npy`: present
- Fallback fields/values in embedding config: none
- Arabic smoke query: retained and printed successfully
- Smoke result: `EG-007_chunk_000`, Carrefour Egypt, score `0.8737`

## Chroma validation

- Backend: `chromadb`
- Persistence: `chroma_store/chroma.sqlite3` plus Chroma segment files
- Collection: `website_rag_chunks`
- Collection exists: yes
- Count: `1500`
- Distance metric: `cosine`
- Embedding model: `intfloat/multilingual-e5-small`
- Embedding dimension: `384`
- Every ID matches `chunks.json`: passed
- Every document matches `chunk_text`: passed
- Every stored metadata object matches expected chunk metadata: passed
- Source-vector query returns its source chunk first: passed
- Legacy fallback store files: `0`

## Real-E5 evaluation

Evaluation queries: `28`; K: `3`.

| Retriever | Precision@3 | Recall@3 | Hit Rate@3 | MRR |
|---|---:|---:|---:|---:|
| TF-IDF | 0.3571428571 | 0.6589285714 | 0.8214285714 | 0.7976190476 |
| BM25 | 0.3333333333 | 0.6446428571 | 0.7500000000 | 0.7500000000 |
| Semantic | 0.3690476190 | 0.7095238095 | 0.8928571429 | 0.8154761905 |
| Hybrid | 0.4404761905 | 0.7577380952 | 0.9285714286 | 0.8690476190 |

Alpha results:

| Alpha | Precision@3 | Recall@3 | Hit Rate@3 | MRR |
|---:|---:|---:|---:|---:|
| 0.20 | 0.3690476190 | 0.6660714286 | 0.7857142857 | 0.7857142857 |
| 0.35 | 0.3690476190 | 0.6660714286 | 0.7857142857 | 0.7857142857 |
| 0.50 | 0.4285714286 | 0.7220238095 | 0.8928571429 | 0.8333333333 |
| 0.65 | 0.4404761905 | 0.7577380952 | 0.9285714286 | 0.8690476190 |
| 0.80 | 0.4404761905 | 0.7577380952 | 0.9285714286 | 0.8690476190 |

Alpha `0.65` and `0.80` tied on all recorded metrics. Deterministic first-best selection chose `0.65`, which is saved in `data/runtime_config.json`.

Additional outputs:

- five context experiments: passed
- weak/better/strict prompt outputs: generated
- prompt output mode: offline deterministic demonstration
- analyzed cases: three weakest cases (`Q010`, `Q018`, `Q004`)
- strict prompt saved as production default

## Prompting and Streamlit validation

Validated:

- strict prompt is the production default;
- no LLM call occurs with zero sources;
- sources are built from retrieved metadata;
- the OpenRouter key is read only from environment variables or Streamlit Secrets in the app;
- missing key is handled without exposing a value;
- API errors return a safe request-error state;
- resources are loaded once with `st.cache_resource`;
- hybrid retrieval reads alpha `0.65` from runtime config;
- official source links are clickable;
- missing/invalid model and store configurations fail instead of switching backend;
- empty query and no-context behavior are handled;
- the app contains no calls to embedding or Chroma build scripts.

## Test results

Final unit/integration suite:

```text
Ran 17 tests in 26.404s
OK
```

End-to-end smoke:

```text
end_to_end_smoke=PASSED
hybrid_alpha=0.65
retriever_result_counts=tfidf:5,bm25:5,semantic:5,hybrid:5
context_sources=4
missing_key_handled=True
empty_context_skips_llm=True
```

Notebook:

- 17 executed code cells
- zero error outputs
- zero stale fallback artifact identifiers

## Local Streamlit result

- URL: `http://localhost:8501`
- Page loaded successfully
- Displayed 140 websites and 1,500 chunks
- Displayed alpha `0.65`
- Displayed backend `sentence_transformers_e5`
- Live Arabic shopping query completed hybrid retrieval
- Four sources displayed
- Example clickable link verified: `https://www.rayashop.com/`
- Missing API key produced the intended configuration message
- Browser console errors: `0`
- Server stopped after testing

## Credential and GitHub audit

- `.env` exists: no
- `.streamlit/secrets.toml` exists: no
- key-shaped credential files: `0`
- forbidden Git candidates: `0`
- runtime fallback files: `0`
- Git candidate files: `47`
- largest candidate: `chroma_store/chroma.sqlite3`, `12,734,464` bytes
- `.env.example` remains trackable and contains a blank key
- environment, runtime, model cache, tool, Python, log, bytecode, and real secret paths are ignored

## Unresolved issues

1. The directory has no real Git repository, so a true baseline diff is unavailable until the user initializes or places it in Git.
2. No live OpenRouter call was made because no API key was provided. Prompt-comparison outputs are clearly labeled deterministic offline demonstrations.
3. Streamlit Community Cloud was not tested because deployment is intentionally awaiting approval.
4. A non-failing sentence-transformers deprecation warning reports that `get_sentence_embedding_dimension` was renamed. The pinned version still supports it and all validation passes.
5. `local_vector_store.py` remains as an unreferenced legacy file. Runtime scans prove that indexing, retrieval, prompting, Streamlit, and pipeline entrypoints do not import or use it.
6. First startup on Streamlit Cloud must download the fixed E5 model and is subject to the platform’s network and resource limits. No alternate backend should be introduced if that platform step fails.

## Remaining manual steps

After approving this report:

1. Review the 47 candidate files.
2. Initialize Git, stage files, and repeat the ignore/credential audit.
3. Commit and push to the chosen GitHub repository.
4. In Streamlit Community Cloud, select the repository, branch, and `streamlit_app.py`.
5. In Advanced settings, select Python `3.11`.
6. Enter `OPENROUTER_API_KEY` and `OPENROUTER_MODEL` only in the Streamlit Secrets field.
7. Deploy and perform the post-deployment checks in `DEPLOYMENT.md`.
