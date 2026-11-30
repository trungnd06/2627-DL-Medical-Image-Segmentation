"""Analytic loss values, masking, gradients, AMP dtype and epoch reductions."""

import math
import unittest

import torch
from torch import nn

from src.engine import run_epoch
from src.losses import BCEDiceLoss, DiceLoss, BinaryFocalLoss, TverskyLoss, build_loss


class LossTests(unittest.TestCase):
    def test_known_formulas_and_tversky_fp_fn_convention(self):
        logits = torch.tensor([[[[0., 0.]]]])
        target = torch.tensor([[[[1., 0.]]]])
        valid = torch.ones_like(logits)
        self.assertAlmostEqual(DiceLoss()(logits, target, valid).item(), 1 - (1+1e-6)/(2+1e-6), places=6)
        self.assertAlmostEqual(BinaryFocalLoss()(logits, target, valid).item(), .125*math.log(2), places=6)
        focal0 = BinaryFocalLoss(alpha=.5, gamma=0)(logits, target, valid)
        self.assertAlmostEqual(focal0.item(), .5*math.log(2), places=6)
        logits = torch.tensor([[[[math.log(4), -math.log(4), math.log(4)]]]])
        truth = torch.tensor([[[[1., 1., 0.]]]])
        # p=[.8,.2,.8], TP=1, FP=.8, FN=1; beta penalizes FN.
        expected = 1-(1+1e-6)/(1+.3*.8+.7*1+1e-6)
        self.assertAlmostEqual(TverskyLoss()(logits, truth, torch.ones_like(truth)).item(), expected, places=6)
        torch.testing.assert_close(TverskyLoss(.5,.5)(logits,truth,torch.ones_like(truth)),
                                   DiceLoss()(logits,truth,torch.ones_like(truth)), atol=1e-6, rtol=1e-6)

    def test_every_loss_ignores_padding_in_value_and_gradient(self):
        for criterion in (BCEDiceLoss(), DiceLoss(), BinaryFocalLoss(), TverskyLoss()):
            with self.subTest(loss=type(criterion).__name__):
                x = torch.tensor([[[[0., 1., 1000., -1000.]]]], requires_grad=True)
                y = torch.tensor([[[[0., 1., 1., 0.]]]])
                valid = torch.tensor([[[[1., 1., 0., 0.]]]])
                torch.testing.assert_close(criterion(x, y, valid), criterion(x[..., :2], y[..., :2], valid[..., :2]))
                criterion(x,y,valid).backward()
                self.assertEqual(x.grad[..., 2:].abs().sum().item(), 0)
                self.assertGreater(x.grad[..., :2].abs().sum().item(), 0)
                with self.assertRaises(ValueError):
                    criterion(x,y,torch.zeros_like(valid))

    def test_extreme_half_logits_and_empty_targets_stay_finite(self):
        for criterion in (BCEDiceLoss(), DiceLoss(), BinaryFocalLoss(), BinaryFocalLoss(gamma=.5), TverskyLoss()):
            for truth in (torch.zeros(2,1,1,2), torch.ones(2,1,1,2)):
                x = torch.tensor([[[[-1000.,1000.]]]]*2, dtype=torch.float16, requires_grad=True)
                loss = criterion(x,truth,torch.ones_like(truth))
                loss.backward()
                self.assertEqual(loss.dtype,torch.float32)
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(torch.isfinite(x.grad).all())

    def test_epoch_reduction_does_not_depend_on_batch_partition(self):
        class Logits(nn.Module):
            def forward(self, x):
                return x[:, :1]
        image = torch.tensor([[[[1.,2.,3.,4.]]], [[[-2.,-1.,0.,2.]]]]).expand(-1,3,-1,-1)
        mask = torch.tensor([[[[1.,0.,0.,0.]]], [[[0.,1.,1.,0.]]]])
        valid = torch.tensor([[[[1.,0.,0.,0.]]], [[[1.,1.,1.,0.]]]])
        def batch(start,stop):
            return dict(image=image[start:stop], mask=mask[start:stop], valid_mask=valid[start:stop],
                        image_id=[str(i) for i in range(start,stop)])
        for criterion in (BCEDiceLoss(), DiceLoss(), BinaryFocalLoss(), TverskyLoss()):
            a,_=run_epoch(Logits(),[batch(0,2)],criterion,torch.device('cpu'), original_resolution=False,progress=False)
            b,_=run_epoch(Logits(),[batch(0,1),batch(1,2)],criterion,torch.device('cpu'), original_resolution=False,progress=False)
            self.assertAlmostEqual(a['loss'],b['loss'],places=6)
            self.assertAlmostEqual(a['loss'],criterion(image[:,:1],mask,valid).item(),places=6)

    def test_config_errors_fail_before_training(self):
        for make in (lambda:DiceLoss(0), lambda:BinaryFocalLoss(-.1), lambda:BinaryFocalLoss(gamma=-1),
                     lambda:TverskyLoss(alpha=0,beta=0),lambda:TverskyLoss(beta=float('nan')),
                     lambda:build_loss({'loss':'unknown'})):
            with self.assertRaises(ValueError):make()
