import json
import unittest
from pathlib import Path

from scripts.inspect_ds1214_config import inspect_config


FIXTURE = Path(__file__).parent / "fixtures" / "ds1214-config.json"


class InspectDs1214ConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(FIXTURE.read_text(encoding="utf-8-sig"))

    def test_reports_model_layout_fields(self):
        report = inspect_config(self.config)

        self.assertEqual(report["model_type"], "deepseek_v41")
        self.assertEqual(report["architectures"], ["DeepseekV41ForCausalLM"])
        self.assertEqual(report["num_hidden_layers"], 40)
        self.assertEqual(report["num_nextn_predict_layers"], 3)
        self.assertEqual(report["compress_ratios_count"], 43)
        self.assertEqual(report["index_topk"], 512)
        self.assertEqual(report["kv_source_layer_ids"], [2, 8, 14, 20])
        self.assertEqual(report["layer_map"][2]["compress_ratio"], 2)
        self.assertTrue(report["layer_map"][2]["kv_source_configured"])
        self.assertTrue(report["layer_map"][2]["index_source_configured"])
        self.assertTrue(report["layer_map"][40]["nextn_prediction_layer_candidate"])
        self.assertFalse(report["errors"])

    def test_rejects_missing_nested_topk(self):
        config = json.loads(json.dumps(self.config))
        del config["text_config"]["index_topk"]

        report = inspect_config(config)

        self.assertTrue(any("index_topk" in error for error in report["errors"]))

    def test_rejects_wrong_architecture(self):
        config = json.loads(json.dumps(self.config))
        config["architectures"] = ["DeepseekV32ForCausalLM"]

        report = inspect_config(config)

        self.assertTrue(any("architectures" in error for error in report["errors"]))

    def test_rejects_source_layer_outside_ratio_table(self):
        config = json.loads(json.dumps(self.config))
        config["text_config"]["index_source_layer_ids"] = [999]

        report = inspect_config(config)

        self.assertTrue(any("index_source_layer_ids" in error for error in report["errors"]))


if __name__ == "__main__":
    unittest.main()
