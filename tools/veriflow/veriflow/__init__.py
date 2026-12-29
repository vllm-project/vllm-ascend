"""Veriflow — verification flow framework for LLM serving.

Runs a series of preset test cases (serve a model with vLLM, run an
accuracy / performance / long-stability test tool, then check the result
against acceptance criteria) for one or more customer projects, locally
or across nodes, and produces a pass/fail report an AI agent can act on.
"""

__version__ = "2.0.0"
