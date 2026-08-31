from __future__ import annotations

import unittest

import torch

from models.ecg_student import TinyECGDSCNN
from models.losses import alignment_pretrain_loss


class StudentModelTest(unittest.TestCase):
    def test_forward_and_head_boundary(self) -> None:
        model = TinyECGDSCNN(num_classes=4, model_dim=64, dropout=0.0)
        logits, embedding = model(torch.randn(3, 12, 1500), return_embedding=True)
        self.assertEqual(tuple(logits.shape), (3, 4))
        self.assertEqual(tuple(embedding.shape), (3, 64))
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith("classifier."))
        trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        self.assertEqual(trainable, 64 * 4 + 4)

    def test_dual_teacher_infonce_backward(self) -> None:
        student_t = torch.randn(4, 16, requires_grad=True)
        student_e = torch.randn(4, 32, requires_grad=True)
        teacher_t = torch.randn(4, 16)
        teacher_e = torch.randn(4, 32)
        loss, parts = alignment_pretrain_loss([(student_t, teacher_t), (student_e, teacher_e)], nce_tau=0.1)
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("nce_loss", parts)
        loss.backward()
        self.assertIsNotNone(student_t.grad)
        self.assertIsNotNone(student_e.grad)


if __name__ == "__main__":
    unittest.main()
