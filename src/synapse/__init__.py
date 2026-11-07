"""synapse — cross-session project memory for Kiro.

A local knowledge layer that persists non-derivable project knowledge
(decisions, procedures, gotchas, glossary, relations, bug resolutions, facts)
across Kiro sessions. Backed by Postgres + pgvector with local fastembed
embeddings, exposed as a stdio MCP server and a typer CLI.

v1 scope is the memory/knowledge layer only. Code indexing, tree-sitter and
Neo4j are explicitly deferred.
"""

__version__ = "0.1.0"
