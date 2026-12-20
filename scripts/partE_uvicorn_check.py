"""Part E: start the API with Uvicorn, call /health, and record the result in the verification log.

Docker could not be installed on this machine, so the image build could not be executed; the API is
run locally with Uvicorn instead, as the brief allows. Run from the repo root:
PYTHONPATH=. python scripts/partE_uvicorn_check.py
"""
import json
import subprocess
import sys
import time

import httpx

from src.utils import write_block

COMMAND = [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000"]
server = subprocess.Popen(COMMAND, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
try:
    body, status = None, None
    for _ in range(60):                      # wait up to 30 seconds for the server to start
        try:
            response = httpx.get("http://127.0.0.1:8000/health", timeout=2)
            status, body = response.status_code, response.json()
            break
        except httpx.HTTPError:
            time.sleep(0.5)
finally:
    server.terminate()
    output, _ = server.communicate(timeout=15)

assert status == 200, f"/health did not answer with 200 (got {status})"
server_lines = [line for line in output.splitlines() if line.strip()][:6]
print(f"GET /health -> {status} {json.dumps(body)}")
write_block("docs/verification_log.md", "uvicorn_health", "\n".join([
    "## Container and Uvicorn run",
    "",
    "Docker could not be installed on this machine, so the image build could not be executed. "
    "The `Dockerfile` is committed and the same API was run locally with Uvicorn:",
    "",
    "```",
    "python -m uvicorn app.main:app --host 127.0.0.1 --port 8000",
    *[line for line in server_lines if "http" not in line],
    "```",
    "",
    "Calling `/health` on that server:",
    "",
    "```",
    f"status {status}",
    json.dumps(body, indent=2),
    "```",
]))
print("Wrote docs/verification_log.md")
