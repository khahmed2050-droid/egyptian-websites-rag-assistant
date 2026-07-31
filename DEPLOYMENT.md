# Deployment instructions

These steps are intentionally manual. The project has not been pushed to GitHub or deployed to Streamlit Community Cloud.

## 1. Pre-deployment validation

Run from the project root with the tested Python 3.11 environment:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Confirm the app reports:

- 1,500 chunks;
- `sentence_transformers_e5`;
- hybrid alpha `0.65`;
- retrieved metadata and clickable official links.

The following prepared artifacts must be present in GitHub because the deployed app does not rebuild them:

```text
data/chunks.json
data/embedding_config.json
data/chroma_store_config.json
data/runtime_config.json
chroma_store/chroma.sqlite3
chroma_store/<collection-segment-files>
```

Do not add `.model_cache/`. Streamlit Cloud downloads `intfloat/multilingual-e5-small` when semantic retrieval first initializes.

## 2. Credential and ignore audit

Never put a real key in a command, tracked file, notebook output, screenshot, log, or issue.

The repository must exclude:

```text
.env
.streamlit/secrets.toml
.venv/
venv/
.python/
.tools/
.uv-cache/
.model_cache/
.cache/
__pycache__/
*.log
```

After initializing Git, verify the exclusions before committing:

```powershell
git status --short --ignored
git check-ignore -v --no-index .env .streamlit/secrets.toml .venv .python .tools .uv-cache .model_cache
git ls-files
```

Inspect `git ls-files` carefully. It must contain `.env.example` and may contain `.streamlit/secrets.toml.example`, but it must not contain either real secret file or an environment/cache directory.

## 3. Manual GitHub steps

This project directory currently has no Git metadata. When the final report is approved:

```powershell
git init
git branch -M main
git add .
git status --short
git commit -m "Prepare real E5 and Chroma RAG deployment"
git remote add origin <your-github-repository-url>
git push -u origin main
```

Before `git commit`, repeat the credential and ignore audit above. Do not use `git add -f` for any ignored path.

## 4. Create the Streamlit Community Cloud app

Streamlit’s current deployment flow uses the Community Cloud workspace:

1. Sign in at [share.streamlit.io](https://share.streamlit.io/).
2. Select **Create app** and choose the GitHub repository and branch.
3. Set the entrypoint to `streamlit_app.py`.
4. Open **Advanced settings**.
5. Select Python `3.11`, matching the tested local environment.
6. Enter secrets in the Streamlit Secrets field, never in GitHub.
7. Save and deploy.

Streamlit documents the repository, entrypoint, Python-version, and Secrets settings in its [deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy). Root `requirements.txt` is a supported dependency declaration according to [App dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies).

## 5. Streamlit secrets

Enter values in Community Cloud’s Secrets field:

```toml
OPENROUTER_API_KEY = "<enter-in-streamlit-ui>"
OPENROUTER_MODEL = "openai/gpt-4o-mini"
```

Do not create or commit a real `.streamlit/secrets.toml` for deployment. Streamlit’s [secrets documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management) recommends storing credentials in app settings rather than the repository.

## 6. Post-deployment checks

The first semantic query can be slower while the fixed E5 model downloads and loads. After startup:

1. Confirm the sidebar shows 1,500 chunks, alpha `0.65`, and `sentence_transformers_e5`.
2. Submit a known shopping or jobs query.
3. Confirm sources appear with working official links.
4. Confirm an answer is generated when the OpenRouter key is valid.
5. Temporarily test an empty query and a harmless out-of-scope query.
6. Review Cloud logs for missing-model, missing-store, Chroma, memory, or API errors.

If the app cannot download E5 or exceeds the service’s current resource limits, treat that as an unresolved deployment-platform issue. Do not introduce a hashing or local-store fallback.
