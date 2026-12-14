"""
conftest.py
===========
Makes options_backtest_suite importable from tests/ subdirectory.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
