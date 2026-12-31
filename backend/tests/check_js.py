"""Checks the JavaScript inside frontend/index.html for syntax errors (needs node)."""
import pathlib
import re
import subprocess
import sys
import tempfile

html = (pathlib.Path(__file__).parents[2] / "frontend" / "index.html").read_text(encoding="utf-8")
scripts = re.findall(r"<script>(.*?)</script>", html, re.S)
if not scripts:
    sys.exit("No inline script found in index.html")
for script in scripts:
    with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8") as f:
        f.write(script)
        f.flush()
        subprocess.run(["node", "--check", f.name], check=True)
print(f"{len(scripts)} script(s) OK")
