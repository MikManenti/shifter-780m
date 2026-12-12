import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve


class TestReasoningBudget(unittest.TestCase):
    def run_budget(self, samples, spec_k=4, stop=None):
        calls = []
        samples = iter(samples)
        engine = serve.Engine.__new__(serve.Engine)
        engine.eos, engine.spec_k, engine.capacity = {0}, spec_k, 32
        engine.lock, engine.tokens = threading.RLock(), []
        engine.last_cached_tokens, engine.last_cache = 0, "miss"
        engine.prepare = lambda *args, **kwargs: 0

        def call(op, **kwargs):
            calls.append((op, kwargs.get("force_token")))
            if op == "begin":
                return {}
            if op == "next_spec":
                toks = [next(samples)]
                return {"toks": toks, "consumed": [toks[0] != 0], "pos": len(engine.tokens) + 1,
                        "drafted": 0, "accepted": 0}
            self.assertEqual(op, "next")
            tok = kwargs["force_token"] if "force_token" in kwargs else next(samples)
            return {"tok": tok, "consumed": tok != 0, "pos": len(engine.tokens) + (tok != 0)}

        engine.call = call
        model = serve.Model.__new__(serve.Model)
        model.engine, model.eos = engine, engine.eos
        model.is_inkling, model.is_qwen4 = False, True
        model.sampling = lambda body: {}
        pieces = {1: "\ufffd", 2: "</think" + ">", 3: "answer"}
        model.tok = SimpleNamespace(decode=lambda ids, **kw: "".join(pieces[t] for t in ids))
        output = list(model.run([], {"stop": stop} if stop else {}, reasoning_budget=(1, 2)))
        self.assertEqual(output[-1], ("", "stop"))
        self.assertTrue("".join(text for text, _ in output).endswith("</think" + ">answer"))
        self.assertEqual(model.stats["completion_tokens"], len(engine.tokens))
        return calls, engine.tokens

    def test_exhaustion_forces_one_committed_close(self):
        calls, tokens = self.run_budget([1, 3, 0])
        self.assertEqual(calls, [("begin", None), ("next", None), ("next", 2),
                                 ("next_spec", None), ("next_spec", None)])
        self.assertEqual(tokens, [1, 2, 3])

    def test_natural_close_on_last_sample_does_not_force(self):
        calls, tokens = self.run_budget([2, 3, 0])
        self.assertEqual(calls, [("begin", None), ("next", None),
                                 ("next_spec", None), ("next_spec", None)])
        self.assertEqual(tokens, [2, 3])

    def test_spec_k_zero_keeps_plain_next(self):
        calls, tokens = self.run_budget([1, 3, 0], spec_k=0)
        self.assertEqual(calls, [("begin", None), ("next", None), ("next", 2),
                                 ("next", None), ("next", None)])
        self.assertEqual(tokens, [1, 2, 3])

    def test_stop_strings_keep_plain_next(self):
        calls, tokens = self.run_budget([1, 3, 0], stop=["zzz"])
        self.assertEqual(calls, [("begin", None), ("next", None), ("next", 2),
                                 ("next", None), ("next", None)])
        self.assertEqual(tokens, [1, 2, 3])

    def test_max_tokens_is_shared_across_the_switch(self):
        calls = []
        samples = iter([1, 2, 3])
        engine = serve.Engine.__new__(serve.Engine)
        engine.eos, engine.spec_k, engine.tokens = {0}, 4, []

        def call(op, **kwargs):
            calls.append((op, kwargs.get("max")))
            if op == "begin":
                return {}
            if op == "next_spec":
                toks = [next(samples) for _ in range(kwargs["max"])]
                return {"toks": toks, "consumed": [True] * len(toks), "pos": 0,
                        "drafted": 0, "accepted": 0}
            return {"tok": next(samples), "consumed": True, "pos": 0}

        engine.call = call
        budget_active = lambda: False
        items = list(engine.generate(3, {}, reasoning_budget=lambda: None,
                                     budget_active=budget_active))
        self.assertEqual(items, [(1, True), (2, True), (3, True)])
        self.assertEqual(calls, [("begin", None), ("next", None), ("next_spec", 2)])


if __name__ == "__main__":
    unittest.main()
