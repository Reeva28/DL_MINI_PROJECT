#!/usr/bin/env python
"""Test script for the --quick mode with explain option"""
import subprocess
import sys

# Simulate user selecting explain option
process = subprocess.Popen(
    [sys.executable, "predict.py", "--quick"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
    cwd=r"c:\Users\manis\Downloads\deadlock_prediction_output"
)

stdout, stderr = process.communicate(input="e\nq\n", timeout=30)
print(stdout)
if stderr:
    print("STDERR:", stderr)
