# -*- coding: utf-8 -*-
"""CLI entry point for `python -m ledger_verifier`."""
from .hash_chain import _cli

if __name__ == "__main__":
    raise SystemExit(_cli())
