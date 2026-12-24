import os
import sys
import json
import argparse
from typing import Optional
from dotenv import load_dotenv

# Ensure UTF-8 output on Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown

# Load environment
load_dotenv()

console = Console()

def check_or_prompt_api_key():
    """Checks for API keys, or interactively prompts user if missing."""
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    
    if (gemini_key and gemini_key != "your_gemini_api_key_here") or (openai_key and openai_key != "your_openai_api_key_here"):
        return True
        
    console.print(Panel.fit(
        "[bold yellow]AlphaAgent Configuration[/bold yellow]\n\n"
        "No LLM API key detected in `.env`.\n"
        "To enable strategy code generation and analysis, you need an API key.\n"
        "• [cyan]Google Gemini API key[/cyan] is free at: [u]https://aistudio.google.com/app/apikey[/u]\n"
        "• Or an [cyan]OpenAI API key[/cyan] from: [u]https://platform.openai.com/api-keys[/u]",
        title="API Key Required"
    ))
    
    key_input = console.input("\n[bold green]Enter your Gemini API key (or OpenAI key): [/bold green]").strip()
    if not key_input:
        console.print("[red]No key provided. Exiting.[/red]")
        return False
        
    os.environ["GEMINI_API_KEY"] = key_input
    os.environ["LLM_PROVIDER"] = "gemini"
    os.environ["MODEL_NAME"] = "gemini-3.6-flash"
    with open(".env", "a", encoding="utf-8") as f:
        f.write(f"\nGEMINI_API_KEY={key_input}\nLLM_PROVIDER=gemini\nMODEL_NAME=gemini-3.6-flash\n")
            
    console.print("[green]✓ Key saved to .env successfully![/green]\n")
    return True

def display_metrics_table(metrics: dict, title: str = "Results Scorecard"):
    """Displays key-value metrics inside a rich formatted table."""
    table = Table(title=title, show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="cyan", width=30)
    table.add_column("Value", style="bold green")
    
    for k, v in metrics.items():
        if isinstance(v, dict):
            for sub_k, sub_v in v.items():
                table.add_row(f"{k} -> {sub_k}".replace("_", " ").title(), str(sub_v))
        else:
            table.add_row(str(k).replace("_", " ").title(), str(v))
            
    console.print(table)

def display_sources_table(sources: list):
    """Displays retrieved RAG sources and relevance scores."""
    table = Table(title="Retrieved SEC Filing Disclosures (RAG Context)", show_header=True, header_style="bold cyan")
    table.add_column("#", style="dim", width=4)
    table.add_column("Document Source", style="yellow", width=30)
    table.add_column("Ticker", style="bold green", width=8)
    table.add_column("Relevance Score", style="cyan", width=16)
    table.add_column("Excerpt Preview", style="white")
    
    for idx, s in enumerate(sources, 1):
        preview = s.get("content", "").replace("\n", " ")[:90] + "..."
        table.add_row(
            str(idx),
            s.get("source", "10-K Filing"),
            s.get("ticker", "N/A"),
            str(s.get("score", "N/A")),
            preview
        )
    console.print(table)

def display_telemetry_summary(summary: dict):
    """Displays OpenTelemetry & LangSmith observability telemetry for the run."""
    from src.observability import get_observability_status
    backends = get_observability_status()
    table = Table(title="Observability & Checkpoint Telemetry", show_header=True, header_style="bold blue")
    table.add_column("Dimension", style="cyan", width=28)
    table.add_column("Value", style="white")
    table.add_row("Thread ID (Checkpoint Key)", str(summary.get("thread_id")))
    table.add_row("OTel Trace ID", str(summary.get("trace_id")))
    table.add_row("Total Duration", f"{summary.get('total_duration_ms', 0)} ms")
    table.add_row("LLM Calls", str(summary.get("llm_calls", 0)))
    table.add_row(
        "Token Usage (In / Out / Total)",
        f"{summary.get('input_tokens', 0)} / {summary.get('output_tokens', 0)} / {summary.get('total_tokens', 0)}",
    )
    table.add_row("Node Timings (ms)", json.dumps(summary.get("node_timings_ms", {})))
    table.add_row("Local Trace Store", str(backends.get("local_jsonl_traces") or "Disabled"))
    table.add_row("OTLP Remote Export", str(backends.get("otlp_endpoint") or "Disabled"))
    table.add_row("LangSmith Tracing", "Enabled" if backends.get("langsmith_enabled") else "Disabled")
    console.print(table)


def display_thread_history(thread_id: str):
    """Displays persisted LangGraph superstep checkpoints for a given thread_id."""
    from src.graph import build_alpha_graph

    graph = build_alpha_graph()
    config = {"configurable": {"thread_id": thread_id}}
    snapshots = list(graph.get_state_history(config))
    if not snapshots:
        console.print(f"[yellow]No persisted checkpoints found for thread '{thread_id}'.[/yellow]")
        return

    table = Table(title=f"Persisted Checkpoint History: {thread_id}", show_header=True, header_style="bold cyan")
    table.add_column("Step", style="dim", width=6)
    table.add_column("Checkpoint ID", style="yellow", width=38)
    table.add_column("Source / Next", style="cyan", width=26)
    table.add_column("Intent / Ticker", style="green", width=20)

    for snap in snapshots:
        meta = snap.metadata or {}
        vals = snap.values or {}
        step = meta.get("step", "-")
        cp_id = (snap.config.get("configurable") or {}).get("checkpoint_id", "-")
        next_nodes = ", ".join(snap.next) if snap.next else "END"
        table.add_row(
            str(step),
            str(cp_id),
            f"{meta.get('source', '-')} -> {next_nodes}",
            f"{vals.get('intent', '-')} / {vals.get('ticker', '-')}",
        )
    console.print(table)


def run_agent(
    query: Optional[str],
    debug: bool = False,
    thread_id: Optional[str] = None,
    resume: bool = False,
    show_telemetry: bool = False,
):
    """Executes or resumes a query through the compiled LangGraph workflow."""
    from src.graph import build_alpha_graph, build_run_config
    from src.observability import flush_traces

    graph = build_alpha_graph()
    config, obs_handler = build_run_config(thread_id=thread_id)
    resolved_thread_id = config["configurable"]["thread_id"]

    if resume:
        existing_state = graph.get_state(config)
        if not existing_state or not existing_state.values:
            console.print(f"[red]No persisted checkpoint found to resume for thread '{resolved_thread_id}'.[/red]")
            return
        if not existing_state.next and not query:
            console.print(f"[green]Thread '{resolved_thread_id}' already completed. Showing persisted report:[/green]\n")
            final_state = dict(existing_state.values)
            graph_input = None
        else:
            console.print(f"\n[bold blue]Resuming thread '{resolved_thread_id}' from checkpoint...[/bold blue]\n")
            final_state = dict(existing_state.values)
            graph_input = {"query": query} if query else None
    else:
        initial_state = {
            "query": query or "",
            "intent": "unknown",
            "ticker": "SPY",
            "code": "",
            "execution_output": None,
            "error_log": None,
            "retry_count": 0,
            "max_retries": 3,
            "metrics": None,
            "chart_path": None,
            "sources": None,
            "risk_review": None,
            "risk_review_count": 0,
            "max_risk_reviews": 2,
            "portfolio_spec": None,
            "portfolio_result": None,
            "portfolio_review": None,
            "portfolio_error": None,
            "final_report": "",
            "messages": []
        }
        final_state = dict(initial_state)
        graph_input = initial_state
        console.print(f"\n[bold blue]Running AlphaAgent on query:[/bold blue] '{query}' [dim](thread: {resolved_thread_id})[/dim]\n")

    if debug:
        console.print("[bold magenta]🔍 DEBUG MODE ON: Printing full state transitions after each node[/bold magenta]\n")

    try:
        if graph_input is not None or (resume and graph.get_state(config).next):
            if debug:
                for event in graph.stream(graph_input, config=config):
                    for node_name, state_update in event.items():
                        console.print(Panel(
                            json.dumps({k: str(v)[:200] + ('...' if len(str(v)) > 200 else '') for k, v in state_update.items()}, indent=2),
                            title=f"[bold green]Node Finished: {node_name}[/bold green]",
                            subtitle="State Delta",
                            border_style="cyan"
                        ))
                        final_state.update(state_update)
            else:
                with console.status("[bold green]Executing LangGraph workflow...[/bold green]", spinner="dots") as status:
                    for event in graph.stream(graph_input, config=config):
                        for node_name, state_update in event.items():
                            if node_name == "classify_intent":
                                status.update(f"[cyan]Intent classified:[/cyan] {state_update.get('intent')} for ticker {state_update.get('ticker')}")
                            elif node_name == "filing_rag":
                                status.update("[cyan]Searching SEC 10-K vector store & synthesizing citation report...[/cyan]")
                            elif node_name == "generate_code":
                                status.update(f"[cyan]Generated backtest script...[/cyan] Executing locally")
                            elif node_name == "execute_code":
                                if state_update.get("error_log"):
                                    status.update("[yellow]Execution encountered an error. Triggering self-healing...[/yellow]")
                                else:
                                    status.update("[green]Backtest executed successfully![/green]")
                            elif node_name == "fix_code":
                                status.update(f"[yellow]Self-healing retry #{state_update.get('retry_count')}...[/yellow]")
                            elif node_name == "adversarial_risk_officer":
                                review = state_update.get("risk_review") or {}
                                status.update(f"[magenta]Risk Officer Verdict:[/magenta] {review.get('status')}")
                            elif node_name == "rehedge_code":
                                status.update("[yellow]Re-hedging strategy per Risk Officer directive...[/yellow]")
                            elif node_name == "financial_health":
                                status.update("[cyan]Fetched fundamental data & synthesizing health audit...[/cyan]")
                            elif node_name == "synthesize_report":
                                status.update("[green]Generating final executive summary...[/green]")

                            final_state.update(state_update)
    finally:
        flush_traces()

    # 1. Display Metrics Scorecard (if numerical health or backtest)
    if final_state.get("metrics"):
        console.print("\n")
        display_metrics_table(final_state["metrics"], title=f"Scorecard for {final_state.get('ticker', 'Asset')}")
        
    # 2. Display RAG Sources (if qualitative filing search)
    if final_state.get("sources"):
        console.print("\n")
        display_sources_table(final_state["sources"])

    # 3. Display Equity Curve location if available
    if final_state.get("chart_path") and os.path.exists(final_state["chart_path"]):
        console.print(f"\n📈 [bold green]Equity Curve Plot Saved:[/bold green] [underline]{os.path.abspath(final_state['chart_path'])}[/underline]\n")
        
    # 4. Display Final Synthesis Report
    if final_state.get("final_report"):
        console.print(Panel(
            Markdown(final_state["final_report"]),
            title=f"AlphaAgent Executive Report - {final_state.get('ticker', '')}",
            border_style="green"
        ))

    summary = obs_handler.get_summary()
    if show_telemetry or debug:
        console.print("\n")
        display_telemetry_summary(summary)
    else:
        console.print(
            f"[dim]Thread: {resolved_thread_id} | Trace: {summary.get('trace_id')} | "
            f"Tokens: {summary.get('total_tokens', 0)} | Duration: {summary.get('total_duration_ms', 0)} ms[/dim]"
        )

def main():
    parser = argparse.ArgumentParser(description="AlphaAgent CLI")
    parser.add_argument("-q", "--query", type=str, help="Single query to run directly without interactive prompt")
    parser.add_argument("-d", "--debug", action="store_true", help="Print live state deltas for each node in the graph")
    parser.add_argument("--thread-id", type=str, default=None, help="Thread ID for SQLite checkpoint persistence")
    parser.add_argument("--resume", action="store_true", help="Resume or inspect latest checkpoint for --thread-id")
    parser.add_argument("--history", action="store_true", help="Show persisted checkpoint supersteps for --thread-id")
    parser.add_argument("--list-threads", action="store_true", help="List recent persisted checkpoint threads")
    parser.add_argument("--telemetry", action="store_true", help="Display full OTel/LangSmith observability summary")
    args = parser.parse_args()

    if args.list_threads:
        from src.checkpoint import get_checkpointer
        cp = get_checkpointer()
        threads = cp.list_threads() if hasattr(cp, "list_threads") else []
        if not threads:
            console.print("[yellow]No persisted threads found.[/yellow]")
            return
        table = Table(title="Persisted AlphaAgent Threads", show_header=True, header_style="bold cyan")
        table.add_column("Thread ID", style="yellow", width=20)
        table.add_column("Steps", style="dim", width=8)
        table.add_column("Intent / Ticker", style="green", width=20)
        table.add_column("Query", style="white")
        for t in threads:
            table.add_row(
                str(t.get("thread_id")),
                str(t.get("supersteps")),
                f"{t.get('intent')} / {t.get('ticker')}",
                str(t.get("query") or "")[:70],
            )
        console.print(table)
        return

    if args.history:
        if not args.thread_id:
            console.print("[red]--history requires --thread-id <id>[/red]")
            return
        display_thread_history(args.thread_id)
        return

    if not check_or_prompt_api_key():
        return

    if args.resume:
        if not args.thread_id:
            console.print("[red]--resume requires --thread-id <id>[/red]")
            return
        run_agent(args.query, debug=args.debug, thread_id=args.thread_id, resume=True, show_telemetry=args.telemetry)
        return

    if args.query:
        run_agent(args.query, debug=args.debug, thread_id=args.thread_id, show_telemetry=args.telemetry)
        return

    console.print(Panel.fit(
        "[bold cyan]AlphaAgent: Quant Strategy, Financial Health & SEC 10-K RAG AI[/bold cyan]\n"
        "[dim]Powered by LangChain & LangGraph | Vector RAG & Self-Healing Architecture[/dim]\n\n"
        "Sample commands you can try:\n"
        "  1. [yellow]What specific debt and FAA regulatory risks did Boeing disclose in their 10-K?[/yellow]\n"
        "  2. [yellow]What are Apple's supply chain and TSMC chip manufacturing risks?[/yellow]\n"
        "  3. [yellow]Test a 20 and 50 SMA crossover strategy on NVDA for the last 1 year[/yellow]\n"
        "  4. [yellow]Evaluate financial health and bankruptcy risk of Boeing (BA)[/yellow]\n"
        "Type [bold red]'exit'[/bold red] or [bold red]'quit'[/bold red] to close.",
        title="Welcome to AlphaAgent"
    ))
    
    while True:
        try:
            query = console.input("\n[bold cyan]AlphaAgent > [/bold cyan]").strip()
            if not query:
                continue
            if query.lower() in ["exit", "quit", "q"]:
                console.print("[dim]Goodbye![/dim]")
                break
            run_agent(query, debug=args.debug, thread_id=args.thread_id, show_telemetry=args.telemetry)
        except KeyboardInterrupt:
            console.print("\n[dim]Session interrupted. Goodbye![/dim]")
            break
        except Exception as e:
            console.print(f"\n[bold red]Error running agent:[/bold red] {e}\n")

if __name__ == "__main__":
    main()
