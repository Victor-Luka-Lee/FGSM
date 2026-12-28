import unittest
from pathlib import Path

import torch
from PIL import Image
from streamlit.testing.v1 import AppTest

from app import RESULT_IMAGE


class AttackTabTests(unittest.TestCase):
    def test_attack_button_saves_image_and_session_tensor(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.slider[0].value, 4)
        self.assertEqual(app.radio[0].value, "FGSM")

        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        result = app.session_state["attack_result"]
        self.assertIsInstance(result["image"], torch.Tensor)
        self.assertEqual(tuple(result["image"].shape), (1, 3, 224, 224))
        self.assertEqual(result["epsilon_steps"], 4)
        self.assertEqual(result["method"], "FGSM")
        self.assertEqual(RESULT_IMAGE.read_bytes(), result["png_bytes"])
        with Image.open(RESULT_IMAGE) as opened:
            self.assertEqual(opened.format, "PNG")
            self.assertEqual(opened.size, (224, 224))

    def test_minimum_epsilon_button_shows_trial_table(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
        app.button[1].click().run()
        self.assertEqual(len(app.exception), 0)
        search = app.session_state["epsilon_search"]
        self.assertEqual(search["method"], "FGSM")
        self.assertEqual(search["trials"][0]["epsilon_steps"], 1)
        self.assertEqual(len(app.table), 1)


if __name__ == "__main__":
    unittest.main()
