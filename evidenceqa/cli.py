"""CLI for Evidence Pack Q&A Assistant."""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from evidenceqa import __version__
from evidenceqa.chunking import chunk_documents
from evidenceqa.errors import EvidenceQAError
from evidenceqa.index_store import IndexStore
from evidenceqa.ingest import count_supported_files, walk_directory
from evidenceqa.json_parser import parse_answer
from evidenceqa.llm_client import (
    LLMConfig,
    LLMClient,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    PROVIDER_PRESETS,
    create_client_from_provider,
)
from evidenceqa.prompt import build_answer_prompt, format_evidence_pack
from evidenceqa.retrieve import BM25Retriever, build_evidence_pack
from evidenceqa.verify import verify_answer

# Initialize CLI app
app = typer.Typer(
    name="evidenceqa",
    help="Evidence Pack Q&A Assistant - Answer questions with citations from indexed documents.",
    no_args_is_help=True,
)

console = Console()

# Configure logging
logging.basicConfig(
    level=logging.WARNING,
    format="%(message)s",
    handlers=[RichHandler(console=console, show_time=False, show_path=False)],
)
logger = logging.getLogger(__name__)


class OutputFormat(str, Enum):
    """Output format options."""

    json = "json"
    markdown = "markdown"


def version_callback(value: bool) -> None:
    """Print version and exit."""
    if value:
        console.print(f"evidenceqa version {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        Optional[bool],
        typer.Option("--version", "-v", callback=version_callback, is_eager=True),
    ] = None,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-V", help="Enable verbose logging"),
    ] = False,
) -> None:
    """Evidence Pack Q&A Assistant."""
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)
        logging.getLogger("evidenceqa").setLevel(logging.DEBUG)


@app.command()
def index(
    docs_path: Annotated[
        Path,
        typer.Argument(
            help="Path to directory containing documents to index",
            exists=True,
            file_okay=False,
            dir_okay=True,
            resolve_path=True,
        ),
    ],
    out: Annotated[
        Path,
        typer.Option(
            "--out", "-o",
            help="Output path for index database",
        ),
    ] = Path("evidence_index.db"),
    max_chunk_tokens: Annotated[
        int,
        typer.Option("--max-chunk-tokens", help="Maximum tokens per passage"),
    ] = 512,
    recursive: Annotated[
        bool,
        typer.Option("--recursive/--no-recursive", help="Recursively index subdirectories"),
    ] = True,
) -> None:
    """Index documents from a directory.

    Walks the directory, ingests supported files (.md, .txt, .pdf),
    chunks them into passages, and stores in a SQLite index.
    """
    try:
        # Count files first
        file_count = count_supported_files(docs_path, recursive)
        if file_count == 0:
            console.print(f"[yellow]No supported files found in {docs_path}[/yellow]")
            console.print("Supported formats: .md, .txt, .pdf")
            raise typer.Exit(1)

        console.print(f"[blue]Indexing {file_count} files from {docs_path}[/blue]")

        # Collect documents
        documents = []
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Reading documents...", total=None)

            for path, content, file_type in walk_directory(docs_path, recursive):
                rel_path = path.relative_to(docs_path) if docs_path in path.parents else path
                documents.append((str(rel_path), content, file_type))
                progress.update(task, description=f"Read {len(documents)} documents...")

        if not documents:
            console.print("[yellow]No documents could be read[/yellow]")
            raise typer.Exit(1)

        # Chunk documents
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Chunking documents...", total=None)
            passages = chunk_documents(documents, max_chunk_tokens=max_chunk_tokens)
            progress.update(task, description=f"Created {len(passages)} passages")

        if not passages:
            console.print("[yellow]No passages created from documents[/yellow]")
            raise typer.Exit(1)

        # Create index
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Creating index...", total=None)

            # Remove existing index
            if out.exists():
                out.unlink()

            store = IndexStore.create(out)
            store.add_passages(passages)
            store.set_metadata("created", datetime.now().isoformat())
            store.set_metadata("source_dir", str(docs_path))
            store.close()

        # Summary
        total_tokens = sum(p.token_count for p in passages)
        console.print()
        console.print(Panel(
            f"[green]Index created successfully![/green]\n\n"
            f"  Documents: {len(documents)}\n"
            f"  Passages:  {len(passages)}\n"
            f"  Tokens:    {total_tokens:,}\n"
            f"  Output:    {out}",
            title="Indexing Complete",
        ))

    except EvidenceQAError as e:
        console.print(f"[red]{e.format_full()}[/red]")
        raise typer.Exit(1)
    except Exception as e:
        logger.exception("Unexpected error during indexing")
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


@app.command()
def ask(
    question: Annotated[
        str,
        typer.Argument(help="Question to answer using the evidence pack"),
    ],
    index_path: Annotated[
        Path,
        typer.Option(
            "--index", "-i",
            help="Path to index database",
        ),
    ] = Path("evidence_index.db"),
    top_k: Annotated[
        int,
        typer.Option("--top-k", "-k", help="Number of passages to retrieve"),
    ] = 30,
    max_evidence_tokens: Annotated[
        int,
        typer.Option("--max-evidence-tokens", help="Maximum tokens in evidence pack"),
    ] = 40000,
    provider: Annotated[
        Optional[str],
        typer.Option(
            "--provider", "-p",
            help="Inference provider (openrouter, together, fireworks, vllm)",
        ),
    ] = "openrouter",
    model: Annotated[
        Optional[str],
        typer.Option("--model", "-m", help="Model name/path (overrides provider default)"),
    ] = None,
    base_url: Annotated[
        Optional[str],
        typer.Option("--base-url", help="Custom API URL (overrides provider)"),
    ] = None,
    api_key: Annotated[
        Optional[str],
        typer.Option("--api-key", help="API key (reads from env if not set)"),
    ] = None,
    verify: Annotated[
        bool,
        typer.Option("--verify/--no-verify", help="Run verification pass"),
    ] = True,
    output: Annotated[
        OutputFormat,
        typer.Option("--output", "-o", help="Output format"),
    ] = OutputFormat.markdown,
    show_evidence: Annotated[
        bool,
        typer.Option("--show-evidence", "-e", help="Show evidence pack"),
    ] = False,
    save_run: Annotated[
        Optional[Path],
        typer.Option("--save-run", help="Save full run artifact to file"),
    ] = None,
    timeout: Annotated[
        float,
        typer.Option("--timeout", help="Request timeout in seconds"),
    ] = 120.0,
) -> None:
    """Ask a question using the indexed evidence pack.

    Retrieves relevant passages, sends to LLM with evidence pack,
    and returns an answer with citations.

    Providers (use --provider):
      - openrouter: Free tier available (default)
      - together: Together AI
      - fireworks: Fireworks AI
      - vllm: Local vLLM server
    """
    try:
        # Get model from env or option
        model_name = model or os.environ.get("EVIDENCEQA_MODEL")

        # Load index
        if not index_path.exists():
            console.print(f"[red]Index not found: {index_path}[/red]")
            console.print("Run 'evidenceqa index <docs_path>' first to create an index.")
            raise typer.Exit(1)

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Loading index...", total=None)
            store = IndexStore.load(index_path)
            passages = store.get_all_passages()
            passage_ids = store.get_all_passage_ids()

            if not passages:
                console.print("[red]Index is empty. Re-run indexing.[/red]")
                raise typer.Exit(1)

            progress.update(task, description=f"Loaded {len(passages)} passages")

        # Build retriever and search
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Searching for relevant passages...", total=None)
            retriever = BM25Retriever()
            retriever.build_index(passages)
            search_results = retriever.search(question, top_k=top_k)

            if not search_results:
                console.print("[yellow]No relevant passages found for your question.[/yellow]")
                raise typer.Exit(1)

            progress.update(task, description=f"Found {len(search_results)} relevant passages")

        # Build evidence pack within token limit
        evidence_pack = build_evidence_pack(search_results, max_tokens=max_evidence_tokens)

        # Calculate total evidence tokens
        total_evidence_tokens = sum(sp.passage.token_count for sp in evidence_pack)
        logger.debug(f"Evidence pack: {len(evidence_pack)} passages, ~{total_evidence_tokens} tokens")

        if show_evidence:
            _display_evidence_pack(evidence_pack)
            console.print(f"[dim]Evidence: {len(evidence_pack)} passages, ~{total_evidence_tokens} tokens[/dim]\n")

        # Create LLM client
        if base_url:
            # Custom URL specified - use direct configuration
            config = LLMConfig(
                base_url=base_url,
                api_key=api_key or "dummy",
                model=model_name or DEFAULT_MODEL,
                timeout=timeout,
            )
            llm_client = LLMClient(config)
        else:
            # Use provider preset
            llm_client = create_client_from_provider(
                provider=provider or "openrouter",
                api_key=api_key,
                model=model_name,
                timeout=timeout,
            )

        # Show which provider/model is being used
        console.print(f"[dim]Using provider: {provider or 'openrouter'}, model: {llm_client.config.model}[/dim]")

        # Generate answer
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Generating answer...", total=None)

            system_prompt, user_message = build_answer_prompt(question, evidence_pack)
            raw_response = llm_client.generate(system_prompt, user_message)
            answer = parse_answer(raw_response)

            progress.update(task, description="Answer generated")

        # Verify if requested
        verify_result = None
        if verify:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
            ) as progress:
                task = progress.add_task("Verifying citations...", total=None)
                verify_result = verify_answer(
                    llm_client=llm_client,
                    evidence_pack=evidence_pack,
                    draft_answer=answer,
                )
                answer = verify_result.final_answer
                status = "passed" if verify_result.passed else "corrected"
                progress.update(task, description=f"Verification {status}")

        # Output result
        console.print()
        if output == OutputFormat.json:
            _output_json(question, answer, evidence_pack, verify_result)
        else:
            _output_markdown(question, answer, evidence_pack, verify_result)

        # Save run artifact
        if save_run:
            _save_run_artifact(
                save_run,
                question=question,
                evidence_pack=evidence_pack,
                system_prompt=system_prompt,
                user_message=user_message,
                raw_response=raw_response,
                answer=answer,
                verify_result=verify_result,
            )
            console.print(f"\n[dim]Run artifact saved to {save_run}[/dim]")

        store.close()

    except EvidenceQAError as e:
        console.print(f"[red]{e.format_full()}[/red]")
        raise typer.Exit(1)
    except Exception as e:
        logger.exception("Unexpected error")
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


@app.command()
def info(
    index_path: Annotated[
        Path,
        typer.Option(
            "--index", "-i",
            help="Path to index database",
        ),
    ] = Path("evidence_index.db"),
) -> None:
    """Show information about an index."""
    try:
        if not index_path.exists():
            console.print(f"[red]Index not found: {index_path}[/red]")
            raise typer.Exit(1)

        store = IndexStore.load(index_path)

        passage_count = store.get_passage_count()
        total_tokens = store.get_total_tokens()
        sources = store.get_sources()
        created = store.get_metadata("created")
        source_dir = store.get_metadata("source_dir")

        table = Table(title="Index Information")
        table.add_column("Property", style="cyan")
        table.add_column("Value")

        table.add_row("Index Path", str(index_path))
        table.add_row("Source Directory", source_dir or "Unknown")
        table.add_row("Created", created or "Unknown")
        table.add_row("Documents", str(len(sources)))
        table.add_row("Passages", str(passage_count))
        table.add_row("Total Tokens", f"{total_tokens:,}")

        console.print(table)

        if sources:
            console.print("\n[bold]Indexed Documents:[/bold]")
            for source in sources[:20]:
                console.print(f"  - {source}")
            if len(sources) > 20:
                console.print(f"  ... and {len(sources) - 20} more")

        store.close()

    except EvidenceQAError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)


def _display_evidence_pack(evidence_pack: list) -> None:
    """Display evidence pack to console."""
    console.print("\n[bold]Evidence Pack:[/bold]\n")
    for sp in evidence_pack:
        passage = sp.passage if hasattr(sp, "passage") else sp
        title_str = f" - {passage.title}" if passage.title else ""
        console.print(f"[cyan]{passage.id}[/cyan]{title_str}")
        console.print(f"  Source: {passage.source}")
        # Truncate long text
        text = passage.text[:200] + "..." if len(passage.text) > 200 else passage.text
        console.print(f"  {text}\n")


def _output_json(question: str, answer, evidence_pack: list, verify_result) -> None:
    """Output result as JSON."""
    result = {
        "question": question,
        "answer": answer.answer,
        "citations": answer.citations,
        "missing_info": answer.missing_info,
        "confidence": answer.confidence,
        "evidence_count": len(evidence_pack),
    }
    if verify_result:
        result["verification"] = {
            "passed": verify_result.passed,
            "corrections_made": verify_result.corrections_made,
        }
    console.print_json(json.dumps(result, indent=2))


def _output_markdown(question: str, answer, evidence_pack: list, verify_result) -> None:
    """Output result as markdown."""
    console.print(Panel(
        f"[bold]{question}[/bold]",
        title="Question",
    ))

    console.print(Panel(
        answer.answer,
        title=f"Answer (Confidence: {answer.confidence})",
    ))

    if answer.citations:
        console.print(f"\n[bold]Citations:[/bold] {', '.join(answer.citations)}")

    if answer.missing_info:
        console.print(f"\n[yellow]Missing Information:[/yellow]")
        for info in answer.missing_info:
            console.print(f"  - {info}")

    if verify_result:
        status = "[green]Passed[/green]" if verify_result.passed else "[yellow]Corrected[/yellow]"
        console.print(f"\n[bold]Verification:[/bold] {status}")
        if verify_result.corrections_made:
            for correction in verify_result.corrections_made:
                console.print(f"  - {correction}")


def _save_run_artifact(
    path: Path,
    question: str,
    evidence_pack: list,
    system_prompt: str,
    user_message: str,
    raw_response: str,
    answer,
    verify_result,
) -> None:
    """Save complete run artifact to file."""
    artifact = {
        "timestamp": datetime.now().isoformat(),
        "question": question,
        "evidence_pack": [
            {
                "id": (sp.passage if hasattr(sp, "passage") else sp).id,
                "source": (sp.passage if hasattr(sp, "passage") else sp).source,
                "title": (sp.passage if hasattr(sp, "passage") else sp).title,
                "text": (sp.passage if hasattr(sp, "passage") else sp).text,
                "score": sp.score if hasattr(sp, "score") else None,
            }
            for sp in evidence_pack
        ],
        "prompts": {
            "system": system_prompt,
            "user": user_message,
        },
        "raw_response": raw_response,
        "answer": answer.to_dict(),
    }

    if verify_result:
        artifact["verification"] = {
            "passed": verify_result.passed,
            "corrections_made": verify_result.corrections_made,
            "attempts": verify_result.attempts,
        }

    path.write_text(json.dumps(artifact, indent=2))


if __name__ == "__main__":
    app()
