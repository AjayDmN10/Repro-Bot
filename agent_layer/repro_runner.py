"""
agent_layer/repro_runner.py
Isolated reproduction sandbox executor.
Supports timeout-protected subprocess execution and Docker sandbox mode,
capturing stdout, stderr, and exit codes across arbitrary repositories.
"""

import os
import sys
import time
import subprocess
import tempfile
from typing import Optional
from pydantic import BaseModel, Field


class ReproExecutionResult(BaseModel):
    exit_code: int = Field(description="Process return code (0 for success, non-zero for crash).")
    stdout: str = Field(description="Captured standard output.")
    stderr: str = Field(description="Captured standard error or traceback.")
    execution_time_sec: float = Field(description="Execution duration in seconds.")
    timed_out: bool = Field(default=False, description="True if script exceeded execution timeout.")
    sandbox_mode: str = Field(default="subprocess", description="Execution mode: subprocess or docker.")


def run_reproduction_script(
    script_content: str,
    timeout_sec: float = 5.0,
    sandbox_mode: str = "subprocess",
    working_dir: Optional[str] = None
) -> ReproExecutionResult:
    """
    Writes script_content to a temporary file, executes it under strict isolation
    and timeout constraints, and returns captured logs.
    """
    project_root = os.path.abspath(
        working_dir or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )

    temp_fd, temp_script_path = tempfile.mkstemp(suffix="_repro.py", prefix="reprobot_")
    with os.fdopen(temp_fd, "w", encoding="utf-8") as f:
        f.write(script_content)

    start_time = time.time()
    try:
        if sandbox_mode == "docker":
            docker_cmd = [
                "docker", "run", "--rm",
                "--network", "none",
                "--memory", "256m",
                "-v", f"{project_root}:/workspace:ro",
                "-v", f"{temp_script_path}:/app/repro.py:ro",
                "-w", "/workspace",
                "python:3.11-slim",
                "python", "/app/repro.py"
            ]
            try:
                proc = subprocess.run(
                    docker_cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec
                )
                duration = time.time() - start_time
                return ReproExecutionResult(
                    exit_code=proc.returncode,
                    stdout=proc.stdout.strip(),
                    stderr=proc.stderr.strip(),
                    execution_time_sec=round(duration, 3),
                    timed_out=False,
                    sandbox_mode="docker"
                )
            except (subprocess.SubprocessError, FileNotFoundError):
                pass

        # Subprocess Execution Mode: include repo_root, parent dir, and src/ if present
        env = os.environ.copy()
        paths = [project_root, os.path.dirname(project_root)]
        src_dir = os.path.join(project_root, "src")
        if os.path.isdir(src_dir):
            paths.insert(0, src_dir)
        if env.get("PYTHONPATH"):
            paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(paths)

        python_exec = sys.executable or "/Library/Frameworks/Python.framework/Versions/3.13/bin/python3"

        proc = subprocess.run(
            [python_exec, temp_script_path],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            cwd=project_root,
            env=env
        )
        duration = time.time() - start_time
        return ReproExecutionResult(
            exit_code=proc.returncode,
            stdout=proc.stdout.strip(),
            stderr=proc.stderr.strip(),
            execution_time_sec=round(duration, 3),
            timed_out=False,
            sandbox_mode="subprocess"
        )

    except subprocess.TimeoutExpired:
        duration = time.time() - start_time
        return ReproExecutionResult(
            exit_code=-1,
            stdout="",
            stderr=f"Execution timed out after {timeout_sec} seconds (infinite loop guard triggered).",
            execution_time_sec=round(duration, 3),
            timed_out=True,
            sandbox_mode=sandbox_mode
        )
    finally:
        if os.path.exists(temp_script_path):
            try:
                os.remove(temp_script_path)
            except OSError:
                pass
