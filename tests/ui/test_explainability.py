
"""
Automated tests for GeneInsight AI
Integrated Gradients implementation.
"""

import unittest

import torch

from application.explainability import (
    integrated_gradients,
    verified_integrated_gradients,
    completeness_tolerance,
    build_context_baseline
)


class ExplainabilityTests(unittest.TestCase):

    def test_linear_model(self):

        x = torch.tensor([
            [2.0, 3.0]
        ])

        baseline = torch.zeros_like(x)

        weights = torch.tensor([
            4.0, -2.0
        ])

        def model(value):

            return (
                value * weights
            ).sum(dim=1)

        attribution, change, residual = (
            integrated_gradients(
                model,
                x,
                baseline
            )
        )

        expected = torch.tensor([
            [8.0, -6.0]
        ])

        self.assertTrue(
            torch.allclose(
                attribution,
                expected,
                atol=1e-6
            )
        )

        self.assertAlmostEqual(
            change, 2.0, places=6
        )

        self.assertLess(
            abs(residual), 1e-6
        )

    def test_nonlinear_model(self):

        x = torch.tensor([
            [2.0, 3.0]
        ])

        baseline = torch.zeros_like(x)

        def model(value):

            return (
                value ** 2
            ).sum(dim=1)

        attribution, _, residual = (
            integrated_gradients(
                model,
                x,
                baseline
            )
        )

        expected = torch.tensor([
            [4.0, 9.0]
        ])

        self.assertTrue(
            torch.allclose(
                attribution,
                expected,
                atol=1e-5
            )
        )

        self.assertLess(
            abs(residual), 1e-5
        )

    def test_identical_baseline(self):

        x = torch.tensor([
            [2.0, 3.0]
        ])

        attribution, change, residual = (
            integrated_gradients(
                lambda value:
                    value.sum(dim=1),
                x,
                x.clone()
            )
        )

        self.assertTrue(
            torch.allclose(
                attribution,
                torch.zeros_like(x)
            )
        )

        self.assertEqual(change, 0.0)

        self.assertEqual(residual, 0.0)

    def test_context_baseline(self):

        x = torch.rand(
            1, 13, 201
        )

        baseline = (
            build_context_baseline(x)
        )

        self.assertTrue(
            torch.equal(
                x[:, :, 100],
                baseline[:, :, 100]
            )
        )

        self.assertTrue(
            torch.all(
                baseline[:, :8, :100]
                == 0.25
            ).item()
        )

        self.assertTrue(
            torch.all(
                baseline[:, :8, 101:]
                == 0.25
            ).item()
        )

        self.assertTrue(
            torch.equal(
                x[:, 8:, :],
                baseline[:, 8:, :]
            )
        )

    def test_completeness_tolerance(self):

        self.assertAlmostEqual(
            completeness_tolerance(0.1),
            0.02
        )

        self.assertAlmostEqual(
            completeness_tolerance(-2.0),
            0.1
        )

    def test_verified_attribution(self):

        x = torch.tensor([
            [1.0, 2.0]
        ])

        result = (
            verified_integrated_gradients(
                lambda value:
                    value.sum(dim=1),
                x,
                torch.zeros_like(x)
            )
        )

        self.assertTrue(
            result["passed"]
        )

        self.assertEqual(
            result["steps"], 128
        )

    def test_invalid_shapes(self):

        with self.assertRaises(ValueError):

            integrated_gradients(
                lambda value:
                    value.sum(dim=1),
                torch.ones(1, 2),
                torch.ones(1, 3)
            )

    def test_model_weights_not_changed(self):

        model = torch.nn.Linear(
            2, 1
        ).eval()

        model.requires_grad_(False)

        before = {
            key: value.clone()
            for key, value
            in model.state_dict().items()
        }

        x = torch.ones(1, 2)

        integrated_gradients(
            model,
            x,
            torch.zeros_like(x)
        )

        for key, value in (
            model.state_dict().items()
        ):

            self.assertTrue(
                torch.equal(
                    before[key],
                    value
                )
            )

        for parameter in model.parameters():

            self.assertIsNone(
                parameter.grad
            )


if __name__ == "__main__":

    unittest.main(verbosity=2)

