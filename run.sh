#!/usr/bin/env bash
# Opens the live world at http://127.0.0.1:8420
cd "$(dirname "$0")" && exec .venv/bin/python serve.py
