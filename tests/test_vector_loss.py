import unittest
from unittest.mock import patch

import torch
import distill_v2 as v2


class VectorLossTest(unittest.TestCase):
    def test_matches_pairs(self):
        rng = torch.Generator().manual_seed(123)
        teacher = torch.randn(6, 8, 1, 530, generator=rng)
        xs = [torch.randn(6, c, 1, 530, generator=rng, requires_grad=True)
              for c in (4, 5, 8, 8)]
        indices = v2.sample_positions(6, 530, teacher.device, rng)
        with patch.object(v2, 'sample_positions', return_value=indices):
            loss, metrics = v2.objective(xs, teacher)
        refs = []
        for i in range(0, 6, 2):
            subset = tuple(idx[i:i+2] for idx in indices)
            with patch.object(v2, 'sample_positions', return_value=subset):
                refs.append(v2.objective([x[i:i+2] for x in xs], teacher[i:i+2]))
        for key, value in metrics.items():
            self.assertAlmostEqual(value, sum(m[key] for _, m in refs)/3, places=5)
        ref = sum(l for l, _ in refs)/3
        for a, b in zip(torch.autograd.grad(loss, xs), torch.autograd.grad(ref, xs)):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
