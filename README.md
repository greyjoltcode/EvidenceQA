# Evidence Pack Q&A Assistant

A CLI tool that indexes documents, retrieves relevant passages via BM25, and answers questions with citations using NVIDIA Nemotron 3 Nano via vLLM.

## Overview

Evidence Pack Q&A Assistant demonstrates **Nemotron 3 Nano's strengths** for:

- **High-throughput multi-agent workflows**: Separate answer generation and verification passes
- **Long context understanding**: Native 1M token context support reduces reliance on fragmented chunking
- **Agentic capabilities**: Structured JSON output, citation tracking, and self-verification

The tool:
1. Indexes a local folder of documents (Markdown, text, PDF)
2. Retrieves relevant passages using BM25
3. Builds an Evidence Pack with ranked passages and stable IDs
4. Asks Nemotron 3 Nano to answer using ONLY the Evidence Pack, returning citations
5. Optionally runs a Verifier pass to check and fix unsupported claims

## How It Works

Evidence Pack Q&A implements a **Retrieval-Augmented Generation (RAG)** pattern with a key difference: every claim in the answer must be explicitly cited back to source passages. This creates an auditable chain of evidence.

### The Two-Pass Architecture

```
                           INDEXING (one-time)
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  Documents   │───▶│    Ingest    │───▶│    Chunk     │───▶│    Index     │
│  .md .txt    │    │   (parse)    │    │  (split by   │    │   (SQLite    │
│  .pdf        │    │              │    │   heading)   │    │   + BM25)    │
└──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘


                              QUERY (per question)
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│   Question   │───▶│  BM25 Search │───▶│   Evidence   │───▶│   Answer     │
│              │    │  (top-k)     │    │     Pack     │    │  Generator   │
└──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘
                                                                   │
                                              ┌────────────────────┘
                                              ▼
                                        ┌──────────────┐    ┌──────────────┐
                                        │   Citation   │───▶│    Final     │
                                        │   Verifier   │    │    Answer    │
                                        │  (optional)  │    │   + JSON     │
                                        └──────────────┘    └──────────────┘
```

### Why Evidence-Based Citations?

Traditional RAG systems retrieve context but don't track *which* context supports *which* claim. Evidence Pack Q&A solves this by:

- **Stable IDs**: Each passage gets a deterministic ID (e.g., `C000001`) that persists across sessions
- **Inline Citations**: Every factual claim in the answer includes `[C000001]` style citations
- **Verification Pass**: An optional second LLM call checks that citations actually support the claims
- **Auditability**: Users can trace any statement back to its source document and passage

This is critical for high-stakes domains like clinical trials, legal analysis, and regulatory compliance where "trust but verify" isn't enough.

## Quick Start (5 Minutes)

### 1. Install the package

```bash
cd evidenceqa
pip install -e .
```

### 2. Get an API key (choose one)

**Option A: OpenRouter (Recommended - Free tier available)**
```bash
# Get free API key at https://openrouter.ai/keys
export OPENROUTER_API_KEY="sk-or-..."
```

**Option B: Together AI / Fireworks**
```bash
export TOGETHER_API_KEY="..."   # or
export FIREWORKS_API_KEY="..."
```

### 3. Index documents

```bash
evidenceqa index samples/ --out evidence_index.db
```

### 4. Ask questions

```bash
# Using OpenRouter (default, free tier)
evidenceqa ask "How many participants were enrolled in the trial?" \
    --show-evidence

# Using Together AI
evidenceqa ask "What were the adverse events?" \
    --provider together

# Using local vLLM (requires GPU)
evidenceqa ask "What was the primary endpoint?" \
    --provider vllm
```

## Installation

### Requirements

- Python 3.11+
- GPU with sufficient VRAM for Nemotron model (16GB+ recommended)
- vLLM installed and configured

### Install from source

```bash
git clone <repository-url>
cd evidenceqa
pip install -e .

# With dev dependencies for testing
pip install -e ".[dev]"
```

### Dependencies

- `typer[all]` - CLI framework
- `rich` - Terminal formatting
- `pypdf` - PDF parsing
- `rank-bm25` - BM25 retrieval
- `tiktoken` - Token counting
- `openai` - API client for vLLM

## Inference Providers

Evidence Pack Q&A supports multiple inference providers. **No local GPU required** for hosted options!

### Hosted Providers (Recommended)

| Provider | Model | Free Tier | API Key Env Var |
|----------|-------|-----------|-----------------|
| **OpenRouter** | `nvidia/nemotron-3-nano-30b-a3b:free` | Yes | `OPENROUTER_API_KEY` |
| **Together AI** | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` | Credits | `TOGETHER_API_KEY` |
| **Fireworks** | `accounts/fireworks/models/nemotron-nano-3-30b-a3b` | Credits | `FIREWORKS_API_KEY` |

```bash
# OpenRouter (free tier - default)
export OPENROUTER_API_KEY="sk-or-..."
evidenceqa ask "Question?" --provider openrouter

# Together AI
export TOGETHER_API_KEY="..."
evidenceqa ask "Question?" --provider together

# Fireworks AI
export FIREWORKS_API_KEY="..."
evidenceqa ask "Question?" --provider fireworks
```

### Local vLLM (Requires GPU)

For running locally with your own GPU:

| Model | VRAM Required |
|-------|---------------|
| `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8` | ~32 GB |
| `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` | ~60 GB |

```bash
# Start vLLM server
export VLLM_ATTENTION_BACKEND=FLASHINFER
vllm serve nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8 \
    --trust-remote-code \
    --async-scheduling \
    --kv-cache-dtype fp8 \
    --port 8000

# Use local vLLM
evidenceqa ask "Question?" --provider vllm
```

### Environment Variables

```bash
# Override default model for any provider
export EVIDENCEQA_MODEL="nvidia/nemotron-3-nano-30b-a3b:free"
```

## Usage

### Index Command

```bash
evidenceqa index <docs_path> --out <index_path>
```

**Options:**
- `--out`, `-o`: Output path for index database (default: `evidence_index.db`)
- `--max-chunk-tokens`: Maximum tokens per passage (default: 512)
- `--recursive/--no-recursive`: Recursively index subdirectories (default: recursive)

**Supported file types:**
- `.md` - Markdown (split by headings)
- `.txt` - Plain text (split by paragraphs)
- `.pdf` - PDF documents (page-level extraction)

**Example:**
```bash
evidenceqa index ./documents --out my_index.db --max-chunk-tokens 256
```

### Ask Command

```bash
evidenceqa ask "<question>" --index <index_path> [options]
```

**Options:**
- `--index`, `-i`: Path to index database (default: `evidence_index.db`)
- `--top-k`, `-k`: Number of passages to retrieve (default: 30)
- `--max-evidence-tokens`: Maximum tokens in evidence pack (default: 40000)
- `--provider`, `-p`: Inference provider (default: `openrouter`)
  - `openrouter` - Free tier available
  - `together` - Together AI
  - `fireworks` - Fireworks AI
  - `vllm` - Local vLLM server
- `--model`, `-m`: Model name/path (overrides provider default)
- `--base-url`: Custom API URL (overrides provider)
- `--api-key`: API key (reads from env if not set)
- `--verify/--no-verify`: Run verification pass (default: verify)
- `--output`, `-o`: Output format `json|markdown` (default: markdown)
- `--show-evidence`, `-e`: Display evidence pack
- `--save-run`: Save full run artifact to file
- `--timeout`: Request timeout in seconds (default: 120)

**Examples:**

```bash
# Basic question
evidenceqa ask "What were the primary endpoints?"

# Show evidence pack
evidenceqa ask "What adverse events were reported?" --show-evidence

# JSON output
evidenceqa ask "How many sites participated?" --output json

# Save full run for debugging
evidenceqa ask "What was the HbA1c reduction?" --save-run run_001.json

# Skip verification for speed
evidenceqa ask "Quick question?" --no-verify
```

### Info Command

```bash
evidenceqa info --index <index_path>
```

Shows index statistics including document count, passage count, and total tokens.

## Output Format

### Answer JSON Schema

```json
{
  "answer": "The trial enrolled 200 participants [C000001] across 15 clinical sites [C000002].",
  "citations": ["C000001", "C000002"],
  "missing_info": [],
  "confidence": "high"
}
```

### Citation Format

Citations use stable passage IDs in brackets: `[C000001]`

- Multiple citations per sentence allowed
- Citations reference passages in the Evidence Pack
- Invalid citations are flagged by the verifier

### Confidence Levels

- **high**: All claims directly supported by clear passages
- **medium**: Some claims require interpretation
- **low**: Evidence is indirect or missing

## Architecture

### System Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                            evidenceqa CLI                                    │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   INDEX COMMAND                         ASK COMMAND                          │
│   ─────────────                         ───────────                          │
│                                                                              │
│   ┌─────────┐   ┌─────────┐             ┌─────────┐   ┌─────────────────┐   │
│   │ ingest  │──▶│  chunk  │             │  BM25   │──▶│  Evidence Pack  │   │
│   │ (files) │   │ (split) │             │ search  │   │    Builder      │   │
│   └─────────┘   └────┬────┘             └─────────┘   └────────┬────────┘   │
│                      │                                          │            │
│                      ▼                                          ▼            │
│              ┌──────────────┐                         ┌─────────────────┐   │
│              │   SQLite     │◀────── load ───────────│  Prompt Builder │   │
│              │    Index     │                         └────────┬────────┘   │
│              └──────────────┘                                  │            │
│                                                                ▼            │
│                                                   ┌─────────────────────┐   │
│                                                   │   JSON Parser       │   │
│                                                   │   (robust parsing)  │   │
│                                                   └─────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
                                         │
                                         │ OpenAI-compatible API
                                         ▼
              ┌─────────────────────────────────────────────────────┐
              │              Inference Provider                      │
              │  ┌───────────┬───────────┬───────────┬───────────┐  │
              │  │ OpenRouter│ Together  │ Fireworks │   vLLM    │  │
              │  │  (free)   │    AI     │    AI     │  (local)  │  │
              │  └───────────┴───────────┴───────────┴───────────┘  │
              │                                                      │
              │                  Nemotron 3 Nano                     │
              │              (30B params, 3B active)                 │
              └─────────────────────────────────────────────────────┘
```

### Request Flow Detail

```
┌──────────────────────────────────────────────────────────────────────────┐
│                          ASK "What were the adverse events?"              │
└──────────────────────────────────────────────────────────────────────────┘
                                         │
                                         ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  1. RETRIEVE                                                              │
│     ┌─────────────────────────────────────────────────────────────────┐  │
│     │  Query: "adverse events"                                         │  │
│     │  ───────────────────────                                         │  │
│     │  BM25 tokenize → score passages → rank → top-k (default: 30)    │  │
│     │                                                                   │  │
│     │  Result: [C000005: 0.82, C000006: 0.71, C000001: 0.45, ...]     │  │
│     └─────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────┘
                                         │
                                         ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  2. BUILD EVIDENCE PACK                                                   │
│     ┌─────────────────────────────────────────────────────────────────┐  │
│     │  --- PASSAGE C000005 ---                                         │  │
│     │  Source: safety_report.md                                        │  │
│     │  Title: Overall Safety Profile                                   │  │
│     │                                                                   │  │
│     │  The safety profile of XYZ-42 was acceptable with predominantly │  │
│     │  mild adverse events. No deaths occurred during the study...     │  │
│     │  --- END PASSAGE ---                                             │  │
│     │                                                                   │  │
│     │  [... more passages up to max_evidence_tokens ...]               │  │
│     └─────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────┘
                                         │
                                         ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  3. GENERATE (LLM Pass 1)                                                 │
│     ┌─────────────────────────────────────────────────────────────────┐  │
│     │  System: "Answer using ONLY the Evidence Pack. Cite sources."   │  │
│     │  User: Question + Evidence Pack                                  │  │
│     │                                                                   │  │
│     │  → Nemotron 3 Nano generates structured JSON response            │  │
│     └─────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────┘
                                         │
                                         ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  4. VERIFY (LLM Pass 2 - optional)                                        │
│     ┌─────────────────────────────────────────────────────────────────┐  │
│     │  System: "Verify citations support the claims. Fix if needed."  │  │
│     │  User: Draft answer + Cited passages                             │  │
│     │                                                                   │  │
│     │  → Returns {"verdict": "pass"} or corrected answer               │  │
│     └─────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────┘
                                         │
                                         ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  5. OUTPUT                                                                │
│     {                                                                     │
│       "answer": "The most common adverse events were nausea (13.4%),     │
│                  headache (9.7%), and injection site reactions (8.2%)    │
│                  [C000005]. No serious adverse events were attributed    │
│                  to the study drug [C000006].",                          │
│       "citations": ["C000005", "C000006"],                               │
│       "confidence": "high"                                               │
│     }                                                                     │
└──────────────────────────────────────────────────────────────────────────┘
```

### Key Components

| Module | Responsibility |
|--------|----------------|
| `ingest.py` | Read files (md, txt, pdf) |
| `chunking.py` | Deterministic text splitting |
| `index_store.py` | SQLite storage |
| `retrieve.py` | BM25 search |
| `prompt.py` | Prompt templates |
| `llm_client.py` | vLLM API wrapper |
| `verify.py` | Citation verification |
| `json_parser.py` | Robust JSON parsing |

## Why Nemotron 3 Nano?

Nemotron 3 Nano is optimized for agentic workflows:

1. **Hybrid Architecture**: Mamba-Transformer MoE design enables efficient processing of long documents

2. **Native 1M Token Context**: Can process entire document collections without aggressive chunking, reducing "lost in the middle" issues

3. **Instruction Following**: Strong performance on structured output (JSON) and tool-calling patterns

4. **Efficient Inference**: MoE architecture provides good throughput for multi-turn verification workflows

5. **vLLM Integration**: Ready-to-use cookbooks and optimized serving via vLLM

## Development

### Running Tests

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run all tests
pytest

# Run with coverage
pytest --cov=evidenceqa

# Run specific test file
pytest tests/test_chunking.py -v
```

### Project Structure

```
evidenceqa/
├── evidenceqa/
│   ├── __init__.py
│   ├── cli.py           # CLI commands
│   ├── ingest.py        # Document reading
│   ├── chunking.py      # Text splitting
│   ├── index_store.py   # SQLite storage
│   ├── retrieve.py      # BM25 search
│   ├── prompt.py        # Prompt templates
│   ├── llm_client.py    # vLLM client
│   ├── verify.py        # Verification
│   ├── json_parser.py   # JSON parsing
│   ├── citation_parser.py
│   ├── errors.py
│   └── utils.py
├── tests/
├── samples/
├── README.md
└── pyproject.toml
```

## Docker

The project includes Docker support for both development and production use.

### Development with VS Code (Recommended)

1. Install the [Dev Containers extension](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers)
2. Open the project folder in VS Code
3. Click "Reopen in Container" when prompted (or use Command Palette → "Dev Containers: Reopen in Container")

The container includes all dependencies and the package installed in editable mode.

### Development with Docker Compose

```bash
# Start development container
docker compose run --rm dev bash

# Inside the container:
pytest                    # Run tests
evidenceqa --help         # Use CLI
evidenceqa index samples/ --out test.db
```

### Production Container

Build and run the CLI in a minimal container:

```bash
# Build the image
docker build -t evidenceqa .

# Show help
docker run --rm evidenceqa --help

# Index documents (mount local folder)
docker run --rm \
  -v $(pwd)/docs:/data \
  evidenceqa index /data --out /data/index.db

# Ask questions
docker run --rm \
  -v $(pwd)/docs:/data \
  -e OPENROUTER_API_KEY="sk-or-..." \
  evidenceqa ask "What were the primary endpoints?" -i /data/index.db
```

### Docker Compose for Production

```bash
# Set API key in environment
export OPENROUTER_API_KEY="sk-or-..."

# Run CLI commands via compose
docker compose run --rm cli index /data --out /data/index.db
docker compose run --rm cli ask "Question?" -i /data/index.db
```

## Use Cases

Evidence Pack Q&A is designed for scenarios where **traceability matters**:

### Clinical Trials & Drug Development
- Analyze clinical study reports, protocols, and investigator brochures
- Extract safety signals with citations to source documents
- Answer regulatory questions with auditable evidence chains

### Regulatory & Compliance
- Review submission dossiers (IND, NDA, BLA)
- Cross-reference claims against supporting documentation
- Prepare responses to regulatory queries

### Legal & Contract Analysis
- Interrogate contract terms with cited clause references
- Review discovery documents with traceable findings
- Audit compliance with specific policy sections

### Research & Knowledge Management
- Query internal knowledge bases with source attribution
- Literature review with citation tracking
- Technical documentation Q&A

## Troubleshooting

### Connection Errors

```
ERROR [101]: Model Server Unavailable
```

- Verify vLLM server is running: `curl http://localhost:8000/health`
- Check firewall settings
- Ensure correct `--base-url` is specified

### Empty Results

```
No relevant passages found for your question.
```

- Try rephrasing the question with different keywords
- Verify documents were indexed: `evidenceqa info`
- Lower `--top-k` or retrieval threshold

### JSON Parse Errors

```
ERROR [401]: JSON Parse Failure
```

- Increase `--timeout` for complex questions
- Try with `--no-verify` to skip verification
- Check vLLM server logs for truncation issues

## License

MIT License

## References

- [NVIDIA Nemotron 3 Collection](https://huggingface.co/collections/nvidia/nemotron-3-nano-67a77c70e4f2c80702e4c41b)
- [vLLM Documentation](https://docs.vllm.ai/)
- [OpenAI Python SDK](https://github.com/openai/openai-python)
