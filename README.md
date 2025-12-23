# Evidence Pack Q&A

A CLI tool for document Q&A with **auditable citations**. Every claim traces back to a specific passage.

```
Question: "What were the adverse events?"

Answer: The most common adverse events were nausea (13.4%), headache (9.7%),
        and injection site reactions (8.2%) [C000005]. No serious adverse
        events were attributed to the study drug [C000006].

Citations: C000005, C000006
Verification: Passed
```

## How It Works

1. **Index** documents (Markdown, PDF, text) into passages with stable IDs
2. **Retrieve** relevant passages via BM25 search
3. **Generate** an answer with inline citations using Nemotron 3 Nano
4. **Verify** (optional) that citations actually support the claims

```
Documents → [Index] → SQLite + BM25
                          ↓
Question → [Retrieve] → Evidence Pack → [Generate] → [Verify] → Cited Answer
```

## Quick Start (Docker)

### Option 1: Dev Container (VS Code)

1. Install [Dev Containers extension](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers)
2. Open folder in VS Code → "Reopen in Container"
3. Run commands in the integrated terminal

### Option 2: Docker Compose

```bash
# Start dev container
docker compose run --rm dev bash

# Inside container - install package
pip install -e .

# Index sample documents
evidenceqa index samples/ --out index.db

# Ask a question (requires API key)
export OPENROUTER_API_KEY="sk-or-..."
evidenceqa ask "What was the primary endpoint?" --index index.db
```

### Option 3: Production Container

```bash
# Build
docker build -t evidenceqa .

# Run with mounted documents
docker run --rm \
  -v $(pwd)/docs:/data \
  -e OPENROUTER_API_KEY="sk-or-..." \
  evidenceqa index /data --out /data/index.db

docker run --rm \
  -v $(pwd)/docs:/data \
  -e OPENROUTER_API_KEY="sk-or-..." \
  evidenceqa ask "Your question?" -i /data/index.db
```

## API Keys

Get a free API key from [OpenRouter](https://openrouter.ai/keys) (recommended) or use other providers:

| Provider | Env Variable | Free Tier |
|----------|--------------|-----------|
| OpenRouter | `OPENROUTER_API_KEY` | Yes |
| Together AI | `TOGETHER_API_KEY` | Credits |
| Fireworks | `FIREWORKS_API_KEY` | Credits |

```bash
export OPENROUTER_API_KEY="sk-or-..."
```

## Commands

### Index Documents

```bash
evidenceqa index <path> --out <index.db>

# Options:
#   --max-chunk-tokens 512    Max tokens per passage
#   --recursive/--no-recursive
```

### Ask Questions

```bash
evidenceqa ask "<question>" --index <index.db>

# Options:
#   --provider openrouter|together|fireworks|vllm
#   --show-evidence          Display retrieved passages
#   --verify/--no-verify     Run verification pass (default: verify)
#   --save-run output.json   Save full run artifact
#   --output json|markdown
```

### Index Info

```bash
evidenceqa info --index <index.db>
```

## Output Format

```json
{
  "answer": "The trial enrolled 200 participants [C000001].",
  "citations": ["C000001"],
  "missing_info": [],
  "confidence": "high"
}
```

**Confidence levels:**
- `high` - All claims directly supported
- `medium` - Some interpretation required
- `low` - Evidence indirect or missing

## Why Citations Matter

Traditional RAG retrieves context but doesn't track *which* context supports *which* claim. Evidence Pack Q&A enforces:

- **Stable IDs**: Each passage gets a permanent ID (`C000001`)
- **Inline citations**: Every claim must cite its source
- **Verification**: Optional LLM pass checks citation validity
- **Audit trail**: `--save-run` captures everything for review

This matters for clinical trials, legal analysis, and regulatory work where traceability is required.

## Architecture

```
evidenceqa/
├── cli.py           # CLI commands
├── ingest.py        # Document reading (md, txt, pdf)
├── chunking.py      # Text splitting with stable IDs
├── index_store.py   # SQLite storage
├── retrieve.py      # BM25 search
├── prompt.py        # Prompt templates
├── llm_client.py    # API client (OpenRouter, Together, etc.)
├── verify.py        # Citation verification
└── json_parser.py   # Robust JSON parsing
```

## Development

```bash
# In dev container or after pip install -e ".[dev]"
pytest                    # Run tests
pytest --cov=evidenceqa   # With coverage
ruff check evidenceqa/    # Lint
```

## Local vLLM (Optional)

For GPU inference without hosted APIs:

```bash
# Requires ~32GB VRAM (FP8) or ~60GB (BF16)
vllm serve nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8 --port 8000

evidenceqa ask "Question?" --provider vllm
```

## License

[MIT + Commons Clause](LICENSE) - Free for non-commercial use. Commercial use requires permission.
