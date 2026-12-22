import unittest

import torch
from torch import nn

from geometry_segmentation.losses import soft_dice_loss
from geometry_segmentation.model import TinySegmenter


class TestSegmenter(unittest.TestCase):
    def test_preserves_even_and_odd_spatial_dimensions(self):
        model = TinySegmenter().eval()
        with torch.inference_mode():
            for height, width in ((64, 64), (63, 65)):
                with self.subTest(height=height, width=width):
                    logits = model(torch.zeros(2, 3, height, width))
                    self.assertEqual(logits.shape, (2, 1, height, width))

    def test_pixel_loss_reaches_encoder_and_decoder(self):
        torch.manual_seed(2029)
        model = TinySegmenter()
        images = torch.rand(2, 3, 32, 32)
        targets = (images[:, :1] > 0.5).float()
        losses = nn.BCEWithLogitsLoss(reduction="none")(model(images), targets)
        self.assertEqual(losses.shape, targets.shape)
        losses.mean().backward()
        for name, param in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(param.grad)
                self.assertTrue(torch.isfinite(param.grad).all())
        self.assertGreater(model.encode_full[0].weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.head.weight.grad.abs().sum().item(), 0)

    def test_soft_dice_averages_per_image_and_backpropagates(self):
        # At probability 0.5, the two soft scores are 1/2 and 2/3.
        logits = torch.zeros(2, 1, 1, 2, requires_grad=True)
        targets = torch.tensor([[[[1., 0.]]], [[[1., 1.]]]])
        loss = soft_dice_loss(logits, targets)
        self.assertAlmostEqual(loss.item(), 1 - (1/2 + 2/3) / 2, places=6)
        loss.backward()
        self.assertTrue((logits.grad[targets == 1] < 0).all())
        self.assertTrue((logits.grad[targets == 0] > 0).all())

    def test_soft_dice_rejects_broadcasting(self):
        with self.assertRaises(ValueError):
            soft_dice_loss(torch.zeros(2, 1, 3, 4), torch.zeros(2, 3, 4))
