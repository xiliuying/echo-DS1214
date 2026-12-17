import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ruler"))
from measure import parse_cache
from summarize import audit_sample
sys.path.pop(0)


class RulerTest(unittest.TestCase):
    def test_peak_from_decode(self):
        self.assertEqual(parse_cache("no decode")["#full token"], None)
        log = ("Prefill batch, #cached-token: 0, full token usage: 0.04\n"
               "Decode batch, #full token: 3840, full token usage: 0.09, #window_128 token: 256\n"
               "Decode batch, #full token: 4096, full token usage: 0.10, #window_128 token: 512\n")
        self.assertEqual(parse_cache(log), {"#cached-token": 0, "full token usage": 0.1,
                                          "#full token": 4096, "#window_128 token": 512,
                                          "window_128 token usage": None})

    def test_audit_checks_answer_stream_and_usage(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            usage = {"prompt_tokens": 3000, "completion_tokens": 4}
            item = {"index": 1, "input": "query", "outputs": ["1234567"], "token_position_answer": 37}
            answer = "12345678"
            req = {"messages": [{"role": "user", "content": "query"}]}
            (out / "request.json").write_text(json.dumps(req))
            data = [{"choices": [{"delta": {"content": answer}}]}, {"usage": usage}]
            raw = "".join(f"data: {json.dumps(v)}\n\n" for v in data)
            (out / "response.sse").write_text(raw + "data: [DONE]\n")
            log = "#full token: 3072, #window_128 token: 256"
            result = dict(content=answer, ref="1234567", hit=True, single_number=False,
                          usage=usage, log_range=[0, len(log)], cache=parse_cache(log),
                          first_text_s=0.3, total_s=0.5, finish_reason="stop")
            (out / "result.json").write_text(json.dumps(result))
            row = audit_sample(out, item, log.encode())
            self.assertTrue(row["hit"])
            self.assertFalse(row["single_number"])
            with self.assertRaisesRegex(ValueError, "differs"):
                audit_sample(out, item, b"")
            (out / "response.sse").write_text(raw)
            with self.assertRaisesRegex(ValueError, "Missing DONE"):
                audit_sample(out, item, log.encode())
