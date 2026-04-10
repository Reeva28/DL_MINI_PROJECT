#!/usr/bin/env python
"""Quick test of the new --quick mode"""
import subprocess
import sys

# Simulate user just pressing 'q' to quit
process = subprocess.Popen(
    [sys.executable, "predict.py", "--quick"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
    cwd=r"c:\Users\manis\Downloads\deadlock_prediction_output"
)

stdout, stderr = process.communicate(input="q\n", timeout=30)
print(stdout)
if stderr:
    print("STDERR:", stderr)
