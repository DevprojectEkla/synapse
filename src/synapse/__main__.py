"""`python -m synapse ...`: the entry point used by the Windows service (pythonw has no console script)."""

from .cli import app

if __name__ == "__main__":
    app()
