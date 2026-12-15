import subprocess
import sys


def test_import_dspy_does_not_load_requests():
    code = "import sys, dspy; print('requests' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "False"
