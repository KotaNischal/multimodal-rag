"""Tests the Gemini call loop with a FAKE HTTP client (no network, no API key). Missing third-party modules are stubbed
only when they are not installed, so on your machine the real ones are used.
Run:  python -m unittest tests.test_gemini_retry -v"""
import sys
import types
import unittest


def _stub(name, **attrs):
    if name in sys.modules:
        return
    try:
        __import__(name)
    except ImportError:
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m


class _Client:
    def __init__(self, *a, **k): pass


_stub("httpx", Client=_Client)
_stub("numpy")
if "langchain_core" not in sys.modules:
    try:
        import langchain_core  # noqa: F401
    except ImportError:
        pkg = types.ModuleType("langchain_core"); docs = types.ModuleType("langchain_core.documents")
        docs.Document = type("Document", (), {})
        sys.modules["langchain_core"], sys.modules["langchain_core.documents"] = pkg, docs

from app import gemini_client as gc  # noqa: E402
from app.config import generation_config  # noqa: E402


class FakeResp:
    def __init__(self, status, text="x", body=None):
        self.status_code, self.text, self._body = status, text, body or {}
    def json(self): return self._body


def ok(text):
    return FakeResp(200, body={"candidates": [{"content": {"parts": [{"text": text}]}}]})


class FakeHTTP:
    def __init__(self, rule): self.rule, self.calls = rule, []
    def post(self, url, params=None, json=None, timeout=None):
        model = url.split("/models/")[1].split(":")[0]
        self.calls.append((model, "thinkingConfig" in json["generationConfig"]))
        return self.rule(model, json)


class ConfigTests(unittest.TestCase):
    def test_thinking_config_only_when_requested(self):
        self.assertNotIn("thinkingConfig", generation_config(700, thinking_budget=-1))
        self.assertEqual(generation_config(700, thinking_budget=0)["thinkingConfig"], {"thinkingBudget": 0})
        self.assertNotIn("thinkingConfig", generation_config(700, with_thinking=False, thinking_budget=0))


class GeminiLoopTests(unittest.TestCase):
    def setUp(self):
        gc.set_gemini_api_key("test-key")
        self._orig, self._orig_cfg = gc._HTTP, gc.generation_config
        gc._LAST_ERRORS.clear()

    def tearDown(self):
        gc._HTTP, gc.generation_config = self._orig, self._orig_cfg
        gc.set_gemini_api_key("")

    def test_400_from_thinking_config_is_retried_without_it(self):
        gc.generation_config = lambda mt, with_thinking=True, thinking_budget=None: (
            {"maxOutputTokens": mt, **({"thinkingConfig": {"thinkingBudget": 0}} if with_thinking else {})})
        gc._HTTP = FakeHTTP(lambda m, body: FakeResp(400, "INVALID_ARGUMENT") if "thinkingConfig" in body["generationConfig"] else ok("answer"))
        self.assertEqual(gc._call_chat_models([{"text": "hi"}]), "answer")
        self.assertEqual(gc._HTTP.calls[0], ("gemini-flash-lite-latest", True))
        self.assertEqual(gc._HTTP.calls[1], ("gemini-flash-lite-latest", False))

    def test_quota_errors_fall_through_and_are_reported(self):
        gc._HTTP = FakeHTTP(lambda m, body: FakeResp(429, "quota exceeded"))
        self.assertIsNone(gc._call_chat_models([{"text": "hi"}]))
        status = gc.gemini_status()
        self.assertTrue(any("429" in e for e in status["last_errors"]))
        self.assertGreaterEqual(len({c[0] for c in gc._HTTP.calls}), 3)       # tried every candidate model

    def test_next_model_is_used_after_a_failure(self):
        gc._HTTP = FakeHTTP(lambda m, body: ok("from-" + m) if m == "gemini-flash-latest" else FakeResp(503, "busy"))
        self.assertEqual(gc._call_chat_models([{"text": "hi"}]), "from-gemini-flash-latest")


if __name__ == "__main__":
    unittest.main()
