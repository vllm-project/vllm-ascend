#!/usr/bin/env python3
"""Veriflow entry point. Usage: python run_veriflow.py -c project1"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from veriflow.cli import main

if __name__ == "__main__":
    sys.exit(main())
