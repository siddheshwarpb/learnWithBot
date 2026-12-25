import os
import subprocess
import sys
import tempfile

from app.schemas import SandboxResponse


def run_python_sandboxed(code: str, timeout_seconds: float = 2.5) -> SandboxResponse:
    """Execute Python code in an isolated subprocess with stripped env and resource limits.

    Intended only when explicitly enabled via `LEARNWITHBOT_ENABLE_SANDBOX=true`.
    """
    wrapper = (
        "import resource, sys\n"
        "resource.setrlimit(resource.RLIMIT_CPU, (2, 2))\n"
        "resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))\n"
        "exec(compile(sys.stdin.read(), '<sandbox>', 'exec'), {'__name__': '__main__'})\n"
    )
    clean_env = {
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    with tempfile.TemporaryDirectory(prefix="lwb_sandbox_") as tmpdir:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", wrapper],
                input=code,
                cwd=tmpdir,
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
            return SandboxResponse(
                stdout=proc.stdout[:4000],
                stderr=proc.stderr[:4000],
                returncode=proc.returncode,
                timed_out=False,
            )
        except subprocess.TimeoutExpired as exc:
            return SandboxResponse(
                stdout=(exc.stdout or "")[:2000] if isinstance(exc.stdout, str) else "",
                stderr=f"Execution timed out after {timeout_seconds}s.",
                returncode=-1,
                timed_out=True,
            )
        except Exception as exc:
            return SandboxResponse(
                stdout="",
                stderr=f"Sandbox error: {exc}",
                returncode=-1,
                timed_out=False,
            )
