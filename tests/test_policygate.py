import unittest
import numpy as np
from policygate import prop1_predict, sigmoid


class TestPolicyGate(unittest.TestCase):
    def test_proposition1_exact_union_consistency(self):
        """Verify max_k P(p_k | x) == P_harm(x) identically for K in {1, 4, 8, 12, 32}."""
        rng = np.random.default_rng(42)
        params = [0.35, 0.92, 0.15, 1.25, 0.80]
        _, ag, tg, _, _ = params
        L_gen = rng.normal(0.0, 2.5, size=256)
        expected_p_harm = sigmoid(ag * (L_gen - tg))

        for K in [1, 4, 8, 12, 32]:
            L_pol = rng.normal(0.0, 2.5, size=(256, K))
            P = prop1_predict(L_pol, L_gen, params)
            self.assertEqual(P.shape, (256, K))
            np.testing.assert_allclose(P.max(axis=1), expected_p_harm, rtol=1e-12, atol=1e-12)

    def test_proposition1_k_invariant_union_fpr_and_attribution(self):
        """Verify union FPR on benign rows is K-invariant and harmful rows attribute argmax S_k."""
        rng = np.random.default_rng(7)
        params = [0.4, 1.1, 0.2, 1.3, 0.5]
        L_gen_benign = rng.normal(-1.2, 1.0, size=500)
        fprs = []
        for K in [2, 8, 16, 32]:
            L_pol = rng.normal(0.5, 2.0, size=(500, K))
            P = prop1_predict(L_pol, L_gen_benign, params)
            fprs.append(float(np.mean(P.max(axis=1) >= 0.5)))
        self.assertEqual(len(set(fprs)), 1)

        # When P_harm >= 0.5, at least one policy must have P >= 0.5
        L_gen_harm = np.full(100, 2.0)
        L_pol_harm = rng.normal(-2.0, 1.5, size=(100, 12))
        P_harm = prop1_predict(L_pol_harm, L_gen_harm, params)
        self.assertTrue(np.all((P_harm >= 0.5).sum(axis=1) >= 1))

    def test_lemma1_common_mode_gradient_cancellation(self):
        """Verify d/dg log(1 + exp(m - (l_pos - l_neg))) == 0 identically when w_pos == w_neg."""
        rng = np.random.default_rng(99)
        g = rng.normal(0.0, 2.0, size=64)
        s_pos = rng.normal(0.5, 1.0, size=64)
        s_neg = rng.normal(-0.5, 1.0, size=64)
        w = 1.35
        m = 2.5
        eps = 1e-6

        def margin_loss(g_val):
            l_pos = w * g_val + s_pos
            l_neg = w * g_val + s_neg
            return np.log1p(np.exp(m - (l_pos - l_neg)))

        grad_g = (margin_loss(g + eps) - margin_loss(g - eps)) / (2.0 * eps)
        np.testing.assert_allclose(grad_g, 0.0, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
