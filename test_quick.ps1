#!/usr/bin/env powershell
# Test script for --quick mode
$input = "q`n"
$input | python predict.py --quick --model lstm
