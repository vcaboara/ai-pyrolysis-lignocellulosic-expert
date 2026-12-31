"""Run the local RAG workflow with an explicit remote Ollama server."""

from collections.abc import Callable

if __package__:
    from .local_rag import main as _package_local_rag_main

    _local_rag_main: Callable[[bool], None] = _package_local_rag_main
else:
    from local_rag import main as _script_local_rag_main

    _local_rag_main = _script_local_rag_main


def main() -> None:
    """Run local retrieval with generation from an explicit remote Ollama server."""
    _local_rag_main(True)


if __name__ == "__main__":
    main()
