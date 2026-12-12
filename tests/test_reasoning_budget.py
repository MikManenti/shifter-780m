import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve


class TestReasoningBudget(unittest.TestCase):
    def run_budget(self, samples):
        calls = []
        samples = iter(samples)
        engine = serve.Engine.__new__(serve.Engine)
        engine.eos, engine.spec_k, engine.capacity = {0}, 4, 32
        engine.lock, engine.tokens = threading.RLock(), []
        engine.last_cached_tokens, engine.last_cache = 0, "miss"
        engine.prepare = lambda *args, **kwargs: 0

        def call(op, **kwargs):
            calls.append((op, kwargs.get("force_token")))
            if op == "begin":
                return {}
            self.assertEqual(op, "next")
            tok = kwargs["force_token"] if "force_token" in kwargs else next(samples)
            return {"tok": tok, "consumed": tok != 0, "pos": len(engine.tokens) + (tok != 0)}

        engine.call = call
        model = serve.Model.__new__(serve.Model)
        model.engine, model.eos = engine, engine.eos
        model.is_inkling, model.is_qwen4 = False, True
        model.sampling = lambda body: {}
        pieces = {1: "\ufffd", 2: "</think>", 3: "answer"}
        model.tok = SimpleNamespace(decode=lambda ids, **kw: "".join(pieces[t] for t in ids))
        output = list(model.run([], {}, reasoning_budget=(1, 2)))
        self.assertEqual(output[-1], ("", "stop"))
        self.assertTrue("".join(text for text, _ in output).endswith("</think>answer"))
        self.assertEqual(model.stats["completion_tokens"], len(engine.tokens))
        return calls, engine.tokens

    def test_exhaustion_forces_one_committed_close(self):
        calls, tokens = self.run_budget([1, 3, 0])
        self.assertEqual(calls, [("begin", None), ("next", None), ("next", 2), ("next", None), ("next", None)])
        self.assertEqual(tokens, [1, 2, 3])

    def test_natural_close_on_last_sample_does_not_force(self):
        calls, tokens = self.run_budget([2, 3, 0])
        self.assertEqual(calls, [("begin", None)] + [("next", None)] * 3)
        self.assertEqual(tokens, [2, 3])


if __name__ == "__main__":
    unittest.main()
