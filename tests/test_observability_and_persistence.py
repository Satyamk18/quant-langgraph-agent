"""
AlphaAgent Observability & Checkpoint Persistence Verification Suite.
Validates:
1. SQLite WAL Checkpoint Saver persistence across graph/saver restarts
2. Mid-workflow interrupt & checkpoint resumption from persisted superstep
3. OpenTelemetry parent-child span waterfall & JSONL trace export
4. LLM token usage & node latency tracking via AlphaObservabilityCallbackHandler
5. Tool-level trace_span instrumentation (AST sandbox & observability status)
"""

import json
import os
import sys
import tempfile
from typing import Any, List, Optional
from unittest.mock import patch

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import src.graph as graph_mod
from src.checkpoint import SqliteCheckpointSaver
from src.observability import (
    flush_traces,
    get_observability_status,
    init_observability,
    trace_span,
)
from src.tools.executor import execute_backtest_code


class _FakeChatModel(BaseChatModel):
    """Minimal BaseChatModel subclass triggering real LangChain LLM callbacks."""

    model_name: str = "fake-gemini-flash"

    @property
    def _llm_type(self) -> str:
        return "fake-gemini"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> ChatResult:
        sys_text = str(messages[0].content) if messages else ""
        if "intent" in sys_text.lower() or "classify" in sys_text.lower():
            content = '{"intent": "backtest", "ticker": "NVDA"}'
        elif "re-hedge" in sys_text.lower() or "risk safeguards" in sys_text.lower():
            content = (
                "```python\n"
                "import json\n"
                "print('===METRICS_JSON_START===')\n"
                "print(json.dumps({'ticker': 'NVDA', 'sharpe_ratio': 1.4, 'max_drawdown': '-8.0%'}))\n"
                "print('===METRICS_JSON_END===')\n"
                "```"
            )
        elif "python" in sys_text.lower() or "backtest" in sys_text.lower():
            content = (
                "```python\n"
                "import json\n"
                "print('===METRICS_JSON_START===')\n"
                "print(json.dumps({'ticker': 'NVDA', 'sharpe_ratio': 1.52, 'max_drawdown': '-9.4%', 'total_strategy_return': '24.0%'}))\n"
                "print('===METRICS_JSON_END===')\n"
                "```"
            )
        else:
            content = "Executive synthesis completed based on verified metrics."

        msg = AIMessage(
            content=content,
            usage_metadata={"input_tokens": 100, "output_tokens": 40, "total_tokens": 140},
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])


def _fake_llm_factory():
    return _FakeChatModel()


def test_sqlite_checkpoint_persistence_across_restarts():
    print("[TEST 1/5] Testing SQLite checkpoint persistence across saver restarts...")
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "checkpoints.sqlite")
        thread_id = "persist-thread-001"

        saver1 = SqliteCheckpointSaver(db_path=db_path)
        graph1 = graph_mod.build_alpha_graph(checkpointer=saver1)
        run_config, _ = graph_mod.build_run_config(thread_id=thread_id)

        initial_state = {
            "query": "Test a 20/50 SMA crossover on NVDA",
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
            "final_report": "",
            "messages": [],
        }

        with patch.object(graph_mod, "get_llm", side_effect=lambda temperature=0.1: _fake_llm_factory()):
            for _ in graph1.stream(initial_state, config=run_config):
                pass
        saver1.close()

        # Simulate brand-new process opening the same SQLite checkpoint database
        saver2 = SqliteCheckpointSaver(db_path=db_path)
        graph2 = graph_mod.build_alpha_graph(checkpointer=saver2)
        lookup_config = {"configurable": {"thread_id": thread_id}}

        snapshot = graph2.get_state(lookup_config)
        assert snapshot is not None
        assert snapshot.values["ticker"] == "NVDA"
        assert snapshot.values["intent"] == "backtest"
        assert snapshot.values["risk_review"]["status"] == "APPROVED"
        assert "Institutional Investment Committee Memorandum" in snapshot.values["final_report"]

        history = list(graph2.get_state_history(lookup_config))
        assert len(history) >= 5, f"Expected >=5 superstep checkpoints, got {len(history)}"

        threads = saver2.list_threads()
        assert any(t["thread_id"] == thread_id for t in threads)
        saver2.close()
        print(f"  -> Passed! Persisted {len(history)} superstep checkpoints across DB reopen.")


def test_checkpoint_interrupt_and_resume():
    print("[TEST 2/5] Testing mid-graph interrupt & checkpoint resume...")
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "resume.sqlite")
        thread_id = "resume-thread-002"

        from langgraph.graph import END, START, StateGraph
        from typing import TypedDict

        class StepState(TypedDict):
            count: int
            log: list[str]

        def step_one(s: StepState):
            return {"count": s["count"] + 1, "log": s["log"] + ["step_one"]}

        def step_two(s: StepState):
            return {"count": s["count"] + 10, "log": s["log"] + ["step_two"]}

        builder = StateGraph(StepState)
        builder.add_node("step_one", step_one)
        builder.add_node("step_two", step_two)
        builder.add_edge(START, "step_one")
        builder.add_edge("step_one", "step_two")
        builder.add_edge("step_two", END)

        saver1 = SqliteCheckpointSaver(db_path=db_path)
        g1 = builder.compile(checkpointer=saver1, interrupt_before=["step_two"])
        cfg = {"configurable": {"thread_id": thread_id}}
        list(g1.stream({"count": 0, "log": []}, config=cfg))

        paused = g1.get_state(cfg)
        assert paused.next == ("step_two",), f"Expected pause before step_two, got {paused.next}"
        assert paused.values["count"] == 1
        saver1.close()

        # Resume in a new saver/graph instance
        saver2 = SqliteCheckpointSaver(db_path=db_path)
        g2 = builder.compile(checkpointer=saver2, interrupt_before=["step_two"])
        list(g2.stream(None, config=cfg))

        done = g2.get_state(cfg)
        assert done.next == ()
        assert done.values["count"] == 11
        assert done.values["log"] == ["step_one", "step_two"]
        saver2.close()
        print("  -> Passed! Resumed interrupted workflow cleanly from persisted checkpoint.")


def test_otel_parent_child_spans_and_tokens():
    print("[TEST 3/5] Testing OpenTelemetry hierarchical spans, token tracking & JSONL export...")
    with tempfile.TemporaryDirectory() as tmpdir:
        trace_file = os.path.join(tmpdir, "traces.jsonl")
        log_file = os.path.join(tmpdir, "alpha.log")
        init_observability(trace_log_path=trace_file, log_path=log_file, force_reinit=True)

        saver = SqliteCheckpointSaver(db_path=os.path.join(tmpdir, "cp.sqlite"))
        graph = graph_mod.build_alpha_graph(checkpointer=saver)
        run_config, obs_handler = graph_mod.build_run_config(thread_id="obs-thread-003")

        initial_state = {
            "query": "Test a 20/50 SMA crossover on NVDA",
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
            "final_report": "",
            "messages": [],
        }

        with patch.object(graph_mod, "get_llm", side_effect=lambda temperature=0.1: _fake_llm_factory()):
            for _ in graph.stream(initial_state, config=run_config):
                pass
        flush_traces()
        saver.close()

        summary = obs_handler.get_summary()
        assert summary["trace_id"] is not None
        assert summary["llm_calls"] == 3, f"Expected 3 LLM calls (intent, codegen, synthesis), got {summary['llm_calls']}"
        assert summary["input_tokens"] == 300
        assert summary["output_tokens"] == 120
        assert summary["total_tokens"] == 420
        assert "classify_intent" in summary["node_timings_ms"]
        assert "execute_code" in summary["node_timings_ms"]

        assert os.path.exists(trace_file)
        with open(trace_file, "r", encoding="utf-8") as f:
            spans = [json.loads(line) for line in f if line.strip()]

        span_names = [s["name"] for s in spans]
        assert any(n.startswith("node.classify_intent") for n in span_names)
        assert any(n.startswith("node.generate_code") for n in span_names)
        assert any(n.startswith("llm.") for n in span_names)
        assert "sandbox.execute_backtest_code" in span_names

        # Verify parent-child hierarchy exists (non-null parent_span_id on child spans)
        trace_ids = {s["trace_id"] for s in spans}
        assert len(trace_ids) == 1, f"Expected unified trace_id across spans, got {trace_ids}"
        assert any(s["parent_span_id"] is not None for s in spans), "Expected parent-child span linkage."
        print(f"  -> Passed! Exported {len(spans)} correlated OTel spans (tokens={summary['total_tokens']}).")


def test_tool_span_instrumentation():
    print("[TEST 4/5] Testing tool-level OTel span instrumentation on sandbox executor...")
    with tempfile.TemporaryDirectory() as tmpdir:
        trace_file = os.path.join(tmpdir, "tool_traces.jsonl")
        init_observability(trace_log_path=trace_file, force_reinit=True)

        with trace_span("test.root", {"alpha_agent.ticker": "TEST"}):
            res = execute_backtest_code("import os; os.system('echo hi')")
            assert res["success"] is False
            assert res["execution_mode"] == "ast_rejected"

        flush_traces()
        with open(trace_file, "r", encoding="utf-8") as f:
            spans = [json.loads(line) for line in f if line.strip()]

        names = [s["name"] for s in spans]
        assert "test.root" in names
        assert "sandbox.execute_backtest_code" in names
        assert "sandbox.ast_security_check" in names
        print(f"  -> Passed! Recorded tool spans: {names}")


def test_observability_status_report():
    print("[TEST 5/5] Testing observability status & OTLP configuration reporting...")
    with patch.dict(
        os.environ,
        {
            "OTEL_EXPORTER_OTLP_ENDPOINT": "https://otlp.nr-data.net:4317",
            "LANGSMITH_TRACING": "true",
            "LANGSMITH_API_KEY": "ls-test-key",
            "LANGSMITH_PROJECT": "alpha-prod",
        },
    ):
        status = get_observability_status()
        assert status["otlp_enabled"] is True
        assert status["otlp_endpoint"] == "https://otlp.nr-data.net:4317"
        assert status["langsmith_enabled"] is True
        assert status["langsmith_project"] == "alpha-prod"
    print("  -> Passed! Observability status correctly reflects OTLP + LangSmith config.")


if __name__ == "__main__":
    print("==================================================================")
    print("RUNNING ALPHA-AGENT OBSERVABILITY & CHECKPOINT PERSISTENCE TESTS")
    print("==================================================================\n")
    test_sqlite_checkpoint_persistence_across_restarts()
    test_checkpoint_interrupt_and_resume()
    test_otel_parent_child_spans_and_tokens()
    test_tool_span_instrumentation()
    test_observability_status_report()
    print("\n==================================================================")
    print("ALL 5 OBSERVABILITY & PERSISTENCE TESTS PASSED (5/5)!")
    print("==================================================================")
