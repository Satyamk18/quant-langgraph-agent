"""
Zero-Trust Code Execution Sandbox for AlphaAgent.
Executes dynamically generated quantitative backtest scripts with Defense-in-Depth:
1. Static AST Security Analysis (blocks dangerous modules, primitives, and dunder escape)
2. Ephemeral Docker Sandbox (resource limits, capability dropping, non-root execution)
3. Graceful Subprocess Fallback (ensures zero downtime during local development)
"""

import os
import sys
import subprocess
import json
import re
import shutil
import time
import uuid
from typing import Dict, Any, Optional

from src.tools.security import validate_code_safety
from src.observability import trace_span

# Cache for Docker daemon availability check (to avoid repeated subprocess overhead)
_DOCKER_STATUS_CACHE: Dict[str, Any] = {"available": None, "last_checked": 0.0}
CACHE_TTL_SECONDS = 30.0

def is_docker_available() -> bool:
    """
    Checks if Docker CLI is installed and the Docker daemon is actively responding.
    Caches result for 30 seconds to minimize system overhead.
    """
    now = time.time()
    if (
        _DOCKER_STATUS_CACHE["available"] is not None
        and (now - _DOCKER_STATUS_CACHE["last_checked"]) < CACHE_TTL_SECONDS
    ):
        return _DOCKER_STATUS_CACHE["available"]

    try:
        res = subprocess.run(
            ["docker", "info"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=3,
            text=True
        )
        is_avail = (res.returncode == 0)
    except Exception:
        is_avail = False

    _DOCKER_STATUS_CACHE["available"] = is_avail
    _DOCKER_STATUS_CACHE["last_checked"] = now
    return is_avail


def is_sandbox_image_ready(image_name: str = "alpha-agent-sandbox:latest") -> bool:
    """Checks if the sandbox Docker image has been built and is locally available."""
    if not is_docker_available():
        return False
    try:
        res = subprocess.run(
            ["docker", "image", "inspect", image_name],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=3,
            text=True
        )
        return (res.returncode == 0)
    except Exception:
        return False


def is_docker_required(require_docker: Optional[bool] = None) -> bool:
    """
    Determines whether fail-closed Docker enforcement is active.
    Enabled explicitly via `require_docker=True`, `ALPHA_REQUIRE_DOCKER_SANDBOX=1/true`,
    or `ALPHA_ENV=production/prod`.
    """
    if require_docker is not None:
        return bool(require_docker)
    if os.getenv("ALPHA_REQUIRE_DOCKER_SANDBOX", "0").strip().lower() in ("1", "true", "yes"):
        return True
    return os.getenv("ALPHA_ENV", "").strip().lower() in ("production", "prod")


def execute_backtest_code(
    code: str,
    output_dir: str = "outputs",
    timeout_seconds: int = 45,
    prefer_docker: bool = True,
    run_id: Optional[str] = None,
    require_docker: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Executes a generated backtest Python script with Zero-Trust security guarantees.
    
    1. Static AST Security Analysis: Rejects unsafe scripts before runtime.
    2. Per-Run Ephemeral Directory Isolation: Scopes script & artifacts to `outputs/<run_id>/`.
    3. Containerized Isolation: Runs inside ephemeral Docker container if available.
    4. Fail-Closed or Fallback: Fails closed if `require_docker` / production mode is active;
       otherwise falls back to a controlled local subprocess in development.
    
    Returns structured execution results and parsed JSON financial metrics.
    Cost: 0 LLM tokens.
    """
    resolved_run_id = re.sub(r"[^A-Za-z0-9_-]", "", run_id or "") or uuid.uuid4().hex[:12]
    docker_required = is_docker_required(require_docker)
    with trace_span(
        "sandbox.execute_backtest_code",
        {
            "sandbox.run_id": resolved_run_id,
            "sandbox.prefer_docker": prefer_docker,
            "sandbox.require_docker": docker_required,
            "sandbox.timeout_seconds": timeout_seconds,
        },
    ) as root_span:
        res = _execute_backtest_code_impl(
            code=code,
            output_dir=output_dir,
            timeout_seconds=timeout_seconds,
            prefer_docker=prefer_docker,
            run_id=resolved_run_id,
            docker_required=docker_required,
        )
        root_span.set_attribute("sandbox.success", bool(res.get("success")))
        root_span.set_attribute("sandbox.execution_mode", str(res.get("execution_mode")))
        return res


def _execute_backtest_code_impl(
    code: str,
    output_dir: str = "outputs",
    timeout_seconds: int = 45,
    prefer_docker: bool = True,
    run_id: Optional[str] = None,
    docker_required: bool = False,
) -> Dict[str, Any]:
    resolved_run_id = run_id or uuid.uuid4().hex[:12]

    # -------------------------------------------------------------
    # Layer 1: Static AST Security Analysis
    # -------------------------------------------------------------
    with trace_span("sandbox.ast_security_check") as ast_span:
        safety = validate_code_safety(code)
        ast_span.set_attribute("sandbox.ast_is_safe", bool(safety["is_safe"]))
    if not safety["is_safe"]:
        return {
            "success": False,
            "error": safety["error_message"],
            "stdout": "",
            "stderr": safety["error_message"],
            "metrics": None,
            "chart_path": None,
            "execution_mode": "ast_rejected",
            "run_id": resolved_run_id,
            "run_dir": None,
        }

    use_docker = (
        prefer_docker
        and os.getenv("DISABLE_DOCKER_SANDBOX", "0").lower() not in ("1", "true")
        and is_docker_available()
        and is_sandbox_image_ready()
    )

    if docker_required and not use_docker:
        err = (
            "ExecutionDeniedError: Production fail-closed policy requires the Docker sandbox "
            "('alpha-agent-sandbox:latest'), but Docker is unavailable, disabled, or the image is missing."
        )
        return {
            "success": False,
            "error": err,
            "stdout": "",
            "stderr": err,
            "metrics": None,
            "chart_path": None,
            "execution_mode": "docker_required_unavailable",
            "run_id": resolved_run_id,
            "run_dir": None,
        }

    abs_output_dir = os.path.abspath(output_dir)
    run_dir = os.path.join(abs_output_dir, resolved_run_id)
    rel_run_dir = os.path.join(output_dir, resolved_run_id)
    os.makedirs(run_dir, exist_ok=True)
    script_path = os.path.join(run_dir, "backtest.py")

    with open(script_path, "w", encoding="utf-8") as f:
        f.write(code)

    stdout = ""
    stderr = ""
    returncode = 0
    execution_mode = "subprocess"

    # -------------------------------------------------------------
    # Layer 2: Ephemeral Docker Execution Sandbox
    # -------------------------------------------------------------
    if use_docker:
        try:
            # Mount per-run isolated directory into /sandbox/outputs
            docker_network = os.getenv("DOCKER_SANDBOX_NETWORK", "bridge")
            docker_cmd = [
                "docker", "run", "--rm",
                "--network", docker_network,
                "--memory", "512m",
                "--cpus", "1.0",
                "--cap-drop", "ALL",
                "-v", f"{run_dir}:/sandbox/outputs:rw",
                "alpha-agent-sandbox:latest",
                "/sandbox/outputs/backtest.py"
            ]
            process = subprocess.run(
                docker_cmd,
                capture_output=True,
                text=True,
                timeout=timeout_seconds
            )
            stdout = process.stdout
            stderr = process.stderr
            returncode = process.returncode
            execution_mode = "docker_sandbox"
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "error": f"Containerized execution timed out after {timeout_seconds} seconds.",
                "stdout": "",
                "stderr": "TimeoutExpired",
                "metrics": None,
                "chart_path": None,
                "execution_mode": "docker_sandbox",
                "run_id": resolved_run_id,
                "run_dir": rel_run_dir,
            }
        except Exception as exc:
            if docker_required:
                err = f"ExecutionDeniedError: Docker sandbox failed under fail-closed policy: {exc}"
                return {
                    "success": False,
                    "error": err,
                    "stdout": "",
                    "stderr": str(exc),
                    "metrics": None,
                    "chart_path": None,
                    "execution_mode": "docker_required_unavailable",
                    "run_id": resolved_run_id,
                    "run_dir": rel_run_dir,
                }
            # In dev mode, gracefully fall back to local subprocess
            use_docker = False

    # -------------------------------------------------------------
    # Layer 3: Controlled Subprocess Sandbox Fallback
    # -------------------------------------------------------------
    if not use_docker:
        execution_mode = "subprocess_fallback"
        # Ensure `outputs/equity_curve.png` inside cwd=run_dir writes into this run's isolated dir
        nested_outputs_dir = os.path.join(run_dir, "outputs")
        os.makedirs(nested_outputs_dir, exist_ok=True)
        try:
            process = subprocess.run(
                [sys.executable, script_path],
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                cwd=run_dir
            )
            stdout = process.stdout
            stderr = process.stderr
            returncode = process.returncode
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "error": f"Execution timed out after {timeout_seconds} seconds.",
                "stdout": "",
                "stderr": "TimeoutExpired",
                "metrics": None,
                "chart_path": None,
                "execution_mode": "subprocess_fallback",
                "run_id": resolved_run_id,
                "run_dir": rel_run_dir,
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Subprocess runner error: {str(e)}",
                "stdout": "",
                "stderr": str(e),
                "metrics": None,
                "chart_path": None,
                "execution_mode": "subprocess_fallback",
                "run_id": resolved_run_id,
                "run_dir": rel_run_dir,
            }

    # -------------------------------------------------------------
    # Result Parsing & Metric Extraction
    # -------------------------------------------------------------
    if returncode != 0:
        return {
            "success": False,
            "error": f"Execution failed with return code {returncode}:\n{stderr}",
            "stdout": stdout,
            "stderr": stderr,
            "metrics": None,
            "chart_path": None,
            "execution_mode": execution_mode,
            "run_id": resolved_run_id,
            "run_dir": rel_run_dir,
        }

    # Parse metrics printed by the script
    metrics = {}
    json_match = re.search(r"===METRICS_JSON_START===(.*?)===METRICS_JSON_END===", stdout, re.DOTALL)
    if json_match:
        try:
            metrics = json.loads(json_match.group(1).strip())
        except json.JSONDecodeError:
            metrics = {"raw_output": stdout}
    else:
        metrics = {"raw_output": stdout}

    canonical_chart = os.path.join(run_dir, "equity_curve.png")
    nested_chart = os.path.join(run_dir, "outputs", "equity_curve.png")
    if not os.path.exists(canonical_chart) and os.path.exists(nested_chart):
        shutil.move(nested_chart, canonical_chart)
    if os.path.isdir(os.path.join(run_dir, "outputs")) and not os.listdir(os.path.join(run_dir, "outputs")):
        os.rmdir(os.path.join(run_dir, "outputs"))

    chart_path: Optional[str] = os.path.join(rel_run_dir, "equity_curve.png")
    if not os.path.exists(canonical_chart):
        chart_path = None

    return {
        "success": True,
        "error": None,
        "stdout": stdout,
        "stderr": stderr,
        "metrics": metrics,
        "chart_path": chart_path,
        "execution_mode": execution_mode,
        "run_id": resolved_run_id,
        "run_dir": rel_run_dir,
    }
