import io
import math
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from app import (
    NormalizedResNet,
    calculate_psnr,
    fgsm_attack,
    find_minimum_epsilon,
    ifgsm_attack,
    predict_top3,
    predict_topk,
    prepare_image,
    save_attack_png,
    to_png_bytes,
)


class SumModel(torch.nn.Module):
    def forward(self, image):
        total = image.flatten(1).sum(dim=1)
        return torch.stack((total, -total), dim=1)


class FixedModel(torch.nn.Module):
    def forward(self, image):
        return torch.tensor([[0.0, 2.0, 1.0]])


class SixClassModel(torch.nn.Module):
    def forward(self, image):
        return torch.tensor([[0.0, 5.0, 4.0, 3.0, 2.0, 1.0]])


class RecordingModel(SumModel):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, image):
        self.inputs.append(image.detach().clone())
        return super().forward(image)


class ThresholdModel(torch.nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, image):
        margin = image[:, 0, 0, 0] - self.threshold
        return torch.stack((margin, -margin), dim=1)


class AppTests(unittest.TestCase):
    def test_prepare_image_has_exact_size_and_unit_range(self):
        image = Image.new("RGB", (400, 300), (128, 64, 32))
        tensor = prepare_image(image)
        self.assertEqual(tuple(tensor.shape), (1, 3, 224, 224))
        self.assertGreaterEqual(float(tensor.min()), 0)
        self.assertLessEqual(float(tensor.max()), 1)

    def test_normalization_happens_inside_model(self):
        model = NormalizedResNet(SumModel())
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        output = model(mean)
        self.assertTrue(torch.allclose(output, torch.zeros_like(output), atol=1e-3))

    def test_fgsm_stays_within_epsilon_and_unit_range(self):
        image = torch.full((1, 3, 224, 224), 0.5)
        attacked = fgsm_attack(SumModel(), image, target_class=1, epsilon=0.03)
        self.assertEqual(tuple(attacked.shape), tuple(image.shape))
        self.assertGreater(float((attacked - image).abs().max()), 0)
        self.assertLessEqual(float((attacked - image).abs().max()), 0.030001)
        self.assertGreaterEqual(float(attacked.min()), 0)
        self.assertLessEqual(float(attacked.max()), 1)
        self.assertTrue(torch.allclose(attacked, torch.full_like(image, 0.53)))

    def test_ifgsm_runs_ten_quarter_epsilon_steps_with_projection(self):
        image = torch.full((1, 3, 2, 2), 0.5)
        model = RecordingModel()
        attacked = ifgsm_attack(model, image, target_class=1, epsilon=0.04)
        self.assertEqual(len(model.inputs), 10)
        self.assertTrue(torch.allclose(model.inputs[1], torch.full_like(image, 0.51)))
        self.assertTrue(torch.allclose(attacked, torch.full_like(image, 0.54)))
        for step_input in model.inputs:
            self.assertLessEqual(float((step_input - image).abs().max()), 0.040001)
        self.assertGreaterEqual(float(attacked.min()), 0)
        self.assertLessEqual(float(attacked.max()), 1)

    def test_minimum_epsilon_stops_at_first_changed_prediction(self):
        image = torch.full((1, 3, 1, 1), 0.5)
        model = ThresholdModel(0.5 - 2.5 / 255)
        progress = []
        trials = find_minimum_epsilon(
            model, image, ["before", "after"], original_class=0, method="FGSM", on_step=progress.append
        )
        self.assertEqual([row["epsilon_steps"] for row in trials], [1, 2, 3])
        self.assertEqual([row["changed"] for row in trials], [False, False, True])
        self.assertEqual(trials[-1]["class_name"], "after")
        self.assertEqual(progress, [1, 2, 3])

    def test_minimum_epsilon_reports_all_trials_when_no_change(self):
        image = torch.full((1, 3, 1, 1), 0.5)
        trials = find_minimum_epsilon(
            ThresholdModel(0.1), image, ["before", "after"], original_class=0, method="FGSM", max_steps=2
        )
        self.assertEqual([row["epsilon_steps"] for row in trials], [1, 2])
        self.assertFalse(any(row["changed"] for row in trials))

    def test_png_export_keeps_attacked_dimensions(self):
        image = torch.full((1, 3, 224, 224), 0.5)
        data = to_png_bytes(image)
        with Image.open(io.BytesIO(data)) as opened:
            self.assertEqual(opened.format, "PNG")
            self.assertEqual(opened.size, (224, 224))

    def test_psnr_uses_unit_range_and_handles_identical_images(self):
        original = torch.zeros((1, 3, 224, 224))
        attacked = torch.full_like(original, 0.1)
        self.assertAlmostEqual(calculate_psnr(original, attacked), 20.0, places=4)
        self.assertTrue(math.isinf(calculate_psnr(original, original)))

    def test_saved_attack_png_matches_download_bytes(self):
        image = torch.full((1, 3, 224, 224), 0.5)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results" / "adv.png"
            data = save_attack_png(image, path)
            self.assertEqual(path.read_bytes(), data)
            with Image.open(path) as opened:
                self.assertEqual(opened.format, "PNG")
                self.assertEqual(opened.size, (224, 224))

    def test_top3_maps_sorted_probabilities_to_class_names(self):
        results = predict_top3(FixedModel(), torch.zeros((1, 3, 224, 224)), ["a", "b", "c"])
        self.assertEqual([(index, name) for index, name, _ in results], [(1, "b"), (2, "c"), (0, "a")])
        self.assertAlmostEqual(sum(confidence for _, _, confidence in results), 1.0, places=6)
        self.assertGreater(results[0][2], results[1][2])

    def test_top5_returns_five_sorted_class_predictions(self):
        results = predict_topk(
            SixClassModel(), torch.zeros((1, 3, 224, 224)), list("abcdef"), k=5
        )
        self.assertEqual([(index, name) for index, name, _ in results], [(1, "b"), (2, "c"), (3, "d"), (4, "e"), (5, "f")])
        self.assertTrue(all(results[index][2] > results[index + 1][2] for index in range(4)))


if __name__ == "__main__":
    unittest.main()
