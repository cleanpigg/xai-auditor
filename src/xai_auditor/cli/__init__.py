"""Command-line interface for XAI-Auditor."""

def main():
    from .main import main as _main
    return _main()

__all__ = ["main"]
