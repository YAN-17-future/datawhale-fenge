import unittest

import torch
from torch import nn

from geometry_segmentation.training_checks import check_training, snapshot_parameters


class TestTrainingChecks(unittest.TestCase):
    def setUp(self):
        self.model = nn.BatchNorm2d(1)
        self.initial = snapshot_parameters(self.model)
        self.history = [(0.7, 0.2, 0.3), (0.4, 0.6, 0.75)]

    def step(self):
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1)
        self.model(torch.ones(2, 1, 4, 4)).mean().backward()
        optimizer.step()

    def test_batch_norm_and_gradients_do_not_count_as_an_update(self):
        self.model(torch.ones(2, 1, 4, 4)).mean().backward()
        self.assertGreater(self.model.running_mean.item(), 0)
        self.assertIsNotNone(self.model.bias.grad)
        with self.assertRaisesRegex(RuntimeError, "optimizer.step"):
            check_training(self.model, self.initial, self.history)

    def test_real_step_and_improving_history_pass(self):
        self.step()
        check_training(self.model, self.initial, self.history, require_progress=True)

    def test_single_epoch_exercise_and_empty_run(self):
        self.step()
        check_training(self.model, self.initial, self.history[:1])
        with self.assertRaisesRegex(RuntimeError, "至少需要两轮"):
            check_training(self.model, self.initial, self.history[:1], require_progress=True)
        with self.assertRaisesRegex(ValueError, "epochs"):
            check_training(self.model, self.initial, [])

    def test_detects_nonfinite_values(self):
        self.step()
        for row in [(float("nan"), 0.2, 0.3), (0.7, float("inf"), 0.3)]:
            with self.assertRaisesRegex(RuntimeError, "损失或验证指标"):
                check_training(self.model, self.initial, [row])
        with torch.no_grad():
            self.model.bias.fill_(float("nan"))
        with self.assertRaisesRegex(RuntimeError, "模型参数"):
            check_training(self.model, self.initial, self.history)

    def test_default_run_requires_both_loss_and_iou_to_improve(self):
        self.step()
        for last, message in [((0.8, 0.6, 0.75), "损失"), ((0.4, 0.2, 0.3), "IoU")]:
            with self.assertRaisesRegex(RuntimeError, message):
                check_training(self.model, self.initial, [self.history[0], last], require_progress=True)
