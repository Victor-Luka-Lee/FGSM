import unittest

import torch

from app import apply_defense


class DefenseTests(unittest.TestCase):
    def test_bit_depth_rounds_to_requested_levels(self):
        image = torch.tensor([0.0, 0.2, 0.5, 1.0]).view(1, 1, 2, 2).expand(1, 3, 2, 2).clone()
        defended = apply_defense(image, "비트 깊이 감소", bit_depth=3)
        expected = torch.tensor([0.0, 1 / 7, 4 / 7, 1.0]).view(1, 1, 2, 2).expand_as(image)
        self.assertTrue(torch.allclose(defended, expected))

    def test_blur_and_median_reduce_isolated_bright_pixel(self):
        image = torch.zeros((1, 3, 224, 224))
        image[:, :, 112, 112] = 1
        blurred = apply_defense(image, "가우시안 블러", sigma=1.0)
        median = apply_defense(image, "미디언 필터")
        self.assertLess(float(blurred[0, 0, 112, 112]), 1)
        self.assertEqual(float(median[0, 0, 112, 112]), 0)

    def test_jpeg_and_down_up_return_model_sized_unit_tensors(self):
        values = torch.arange(224 * 224).remainder(256).float().view(1, 1, 224, 224) / 255
        image = values.expand(1, 3, 224, 224).clone()
        for method in ("JPEG 압축", "축소 후 확대(50%)"):
            with self.subTest(method=method):
                defended = apply_defense(image, method, jpeg_quality=10)
                self.assertEqual(tuple(defended.shape), (1, 3, 224, 224))
                self.assertGreaterEqual(float(defended.min()), 0)
                self.assertLessEqual(float(defended.max()), 1)
                self.assertFalse(torch.equal(defended, image))


if __name__ == "__main__":
    unittest.main()
