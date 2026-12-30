"""Thin Python client for the semantic cache API."""

from .client import SemanticCacheClient, SemanticCacheError
from .reporting import format_metrics

__all__ = ["SemanticCacheClient", "SemanticCacheError", "format_metrics"]
