# Local RAG Pipeline: Pyrolysis + Lignocellulosic Expert

This pipeline provides:

1. Local indexing of selected corpora.
2. Citation-first answers.
3. Feasibility output split into facts, assumptions, and unknowns.

## Files

- `local_rag.py` - CLI for indexing and querying.
- `remote_rag.py` - CLI for local retrieval with Ollama generation on a desktop.
- `interactive_shell.py` - Interactive chat shell over local RAG.
- `repo_ingest.py` - Build repository corpus JSONL for code/doc retrieval.
- `patents_corpus/patent_chunks.jsonl`
- `repo_corpus/repo_chunks.jsonl` (optional, generated)

## Setup

```powershell
py -m pip install -r requirements.txt
```

## Build Index

```powershell
py .\local_rag.py --build-index
```

If you want project code/docs included in retrieval:

```powershell
py .\repo_ingest.py --repo-root .. --output .\repo_corpus\repo_chunks.jsonl
py .\local_rag.py --build-index
```

`local_rag.py` auto-loads `repo_corpus/repo_chunks.jsonl` when present.

This creates `.rag_index/` with:

- `vectorizer.joblib`
- `matrix.joblib`
- `records.json`

## Refresh Patent Prior Art

Run a default or custom Google Patents search from this directory:

```powershell
py .\google_patents_ingest.py --query-url "https://patents.google.com/?q=(lignocellulosic+pyrolysis)"
```

The importer upserts fetched patents by patent code, retaining patents not
returned by the current search. If the generated corpus differs, it writes a
review diff under `.patent-corpus-history\proposals\` and asks before applying
the update. Confirmed updates archive the previous output files and diff in a
timestamped `.patent-corpus-history\` directory; declining leaves the corpus
unchanged. Runs with no changes do not prompt or write corpus files. This
history directory is local-only and ignored by Git.

Rebuild the retrieval index after confirming a corpus update:

```powershell
py .\local_rag.py --build-index
```

## Use Ollama on a desktop

`remote_rag.py` keeps the corpus, index, and retrieval on the laptop, and sends
the retrieved prompt context to Ollama on the desktop. Configure desktop Ollama
to accept connections on your LAN. On a Windows desktop, set the user
environment variable `OLLAMA_HOST` to `0.0.0.0:11434` and restart Ollama.
Because this listens beyond localhost, configure Windows Firewall to allow
inbound TCP port `11434` only on your private network, ideally limited to the
laptop's LAN IP. Do not expose or port-forward this port to the public internet.

From this directory on the laptop, replace the example address with the
desktop's private LAN IP:

```powershell
py .\remote_rag.py --ollama-url http://192.168.1.50:11434 --question "What process controls are critical for pyrolysis gas handling?" --mode answer
```

The model named with `--model` must be available on the desktop's Ollama
instance. Use `local_rag.py` as before for local Ollama.

## Ask a Question (Answer Mode)

```powershell
py .\local_rag.py --question "What process controls are critical for pyrolysis gas handling?" --mode answer --top-k 8
```

### Without LLM generation (extractive fallback)

```powershell
py .\local_rag.py --question "What process controls are critical for pyrolysis gas handling?" --mode answer --no-llm
```

## Feasibility Review Mode

```powershell
py .\local_rag.py --question "Evaluate feasibility of a continuous lignocellulosic pyrolysis concept for IP diligence" --mode feasibility --top-k 10
```

Output sections:

- `Facts`
- `Assumptions`
- `Unknowns`
- `Feasibility Signals`
- `Recommended Next Validation Steps`

## Retrieval Quality Controls

Retriever components:

- lexical relevance (cosine similarity)
- query keyword overlap
- reciprocal-rank fusion
- URL-level source deduplication by default

Useful flags:

```powershell
# Adjust external source preference (default 0.0)
py .\local_rag.py --question "..." --mode answer --external-boost 0.10

# Allow multiple hits from the same URL (dedupe is on by default)
py .\local_rag.py --question "..." --mode answer --allow-duplicate-sources

# Force repo-only retrieval when asking implementation/code questions
py .\local_rag.py --question "How does indexing work?" --mode answer --source-filter repo
```

## Optional: Use a Specific Ollama Model

```powershell
py .\local_rag.py --question "..." --mode feasibility --model llama3.1:8b
```

If Ollama is unavailable, the script falls back to extractive output from retrieved chunks.

## Interactive Shell

```powershell
py .\interactive_shell.py
```

In-shell commands:

- `/help`
- `/mode answer|feasibility`
- `/model llama3.1:8b`
- `/filter all|external|patent|repo`
- `/topk 10`
- `/boost 0.25` (adjust external-source ranking)
- `/dedupe on|off` (toggle duplicate source URL filtering)
- `/llm on|off`
- `/reindex`
- `/repo-sync` (rebuild repo corpus then rebuild index)
- `/quit`

Any non-command line is treated as your question.

## Docker + Ollama

```powershell
$env:COMPOSE_FILE = "docker/docker-compose.yml"
$env:COMPOSE_PROFILES = "ci"

# start Ollama only
docker compose up -d ollama

# pull a model inside the running container
docker compose exec ollama ollama pull llama3.1:8b

# quick health check
docker compose exec ollama ollama list

# verify the model can generate a response
docker compose exec ollama ollama run llama3.1:8b "Reply with OK only."
```

The first pull downloads several gigabytes, and the first generation may take a
few minutes while Ollama loads the model. Later requests are usually faster.
Models are stored in the `ollama_data` Docker volume, so they remain available
after the container restarts.

Once the model is available, run a question from the repository root. The
Python process runs on the host and connects to Ollama through the published
`localhost:11434` port:

```powershell
python -m pyrolysis_lignocellulosic_ai_training.local_rag `
  --question "What are the key process considerations for lignocellulosic pyrolysis?" `
  --mode answer
```

Optional browser UI:

```powershell
# starts Ollama + Open WebUI at http://localhost:3000
docker compose --profile ui up -d
```
