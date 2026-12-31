import io
import unittest
from contextlib import redirect_stderr
from unittest import mock

from pyrolysis_lignocellulosic_ai_training import remote_rag


class RemoteRagTests(unittest.TestCase):
    def test_remote_cli_requires_an_ollama_url(self):
        stderr = io.StringIO()
        with (
            mock.patch("sys.argv", ["remote_rag.py", "--question", "test"]),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as raised,
        ):
            remote_rag.main()

        self.assertEqual(raised.exception.code, 2)
        self.assertIn("--ollama-url", stderr.getvalue())
