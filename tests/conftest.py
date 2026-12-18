"""Tests never talk to real services: blank credentials before any tastyai module is imported
(some decorators read settings at import time)."""

import os

for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "OPENROUTER_API_KEY"):
    os.environ[key] = ""
