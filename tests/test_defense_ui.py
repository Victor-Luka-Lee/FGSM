import unittest
from pathlib import Path

import torch
from streamlit.testing.v1 import AppTest


class DefenseTabTests(unittest.TestCase):
    def test_attack_result_flows_into_defense_tab(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
        self.assertEqual(len(app.get("file_uploader")), 2)
        app.button[0].click().run()
        self.assertEqual(app.selectbox[0].value, "JPEG 압축")
        app.button[2].click().run()
        self.assertEqual(len(app.exception), 0)
        result = app.session_state["defense_result"]
        self.assertIsInstance(result["image"], torch.Tensor)
        self.assertEqual(tuple(result["image"].shape), (1, 3, 224, 224))
        self.assertEqual(result["method"], "JPEG 압축")
        self.assertEqual(len(app.get("file_uploader")), 1)


if __name__ == "__main__":
    unittest.main()
