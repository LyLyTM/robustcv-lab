import math
import unittest
from fractions import Fraction as F
from itertools import product

from robustcv_lab.core import (
    Cand, certify_gap, cheb_abs_coeffs, const_cand, example_cands,
    law_abs_mean, law_var, linear_rho, linear_srcv_var, mc_nested,
    nested_cands, nested_states, nested_switches, obs_scores,
    paired_var, psi_moments, selection_probs, sparse_noise, two_point,
)

NOISE = two_point(F(1, 2))


class TestIdentities(unittest.TestCase):
    def test_center_radius_decomposition(self):
        # eq. (5): sup squared error = theta^2 + rho^2 + 2 rho |theta|
        for th in (F(-3, 2), F(0), F(1, 4), F(2)):
            for rho in (F(0), F(1, 3), F(1)):
                c = Cand("x", [(F(1), th, rho, th, rho)])
                self.assertEqual(c.adv_risk(), th * th + rho * rho + 2 * rho * abs(th))
                self.assertEqual(c.adv_risk(), c.q_score() + c.gamma())

    def test_prop1_population_scores(self):
        # E[EACV score] - E xi^2 = Q ; E[DACV score] - E xi^2 = T = R + Pi
        for gamma in (F(0), F(1, 4)):
            for r in (F(1, 2), F(4, 5), F(6, 5)):
                red, full = nested_cands(1, r, gamma)
                states = nested_states(1, r, F(1, 2), gamma)
                for j, cand in enumerate((red, full)):
                    for crit, target in (("eacv", cand.q_score()),
                                         ("dacv", cand.t_score(NOISE)),
                                         ("clean", cand.clean_risk())):
                        mean = sum(p * obs_scores(*cands[j], xi, d)[crit]
                                   for p, cands, xi, d in states)
                        self.assertEqual(mean - F(1, 4), target)

    def test_eacv_endpoint_identity(self):
        # eq. (6): (y-c)^2 + rho^2 = ((y-m)^2 + (y-M)^2)/2, m=c-rho, M=c+rho
        for th, rho, xi in product((F(-1), F(1, 4)), (F(0), F(3, 5)), (F(1, 2), F(-1, 2))):
            w = th + xi  # y - c
            lhs = obs_scores(th, rho, th, rho, xi, F(0))["eacv"]
            rhs = ((w + rho) ** 2 + (w - rho) ** 2) / 2
            self.assertEqual(lhs, rhs)

    def test_plugin_aacv_is_dacv(self):
        # psi = |Y-c| in (16) reproduces DACV score exactly, per obs
        for th, rho, xi in product((F(-1), F(0), F(3, 5)), (F(1, 4), F(1)),
                                   (F(1, 2), F(-1, 2))):
            s = obs_scores(th, rho, th, rho, xi, F(0), psi=abs(th + xi))
            self.assertEqual(s["aacv"], s["dacv"])

    def test_exact_aacv_targets_risk(self):
        # psi = |theta|: E[AACV score] - E xi^2 = R^A exactly
        red, full = nested_cands(1, F(4, 5), F(1, 4))
        states = nested_states(1, F(4, 5), F(1, 2), F(1, 4))
        for j, cand in enumerate((red, full)):
            mean = sum(p * obs_scores(*cands[j], xi, d,
                                      psi=abs(cands[j][0]))["aacv"]
                       for p, cands, xi, d in states)
            self.assertEqual(mean - F(1, 4), cand.adv_risk())

    def test_srcv_unbiased_for_stochastic_risk(self):
        delta_law = ((F(1, 4), F(-4, 5)), (F(1, 2), F(0)), (F(1, 4), F(4, 5)))
        red, full = nested_cands(1, F(4, 5))
        states = nested_states(1, F(4, 5), F(1, 2), delta_law=delta_law)
        for j, cand in enumerate((red, full)):
            mean = sum(p * obs_scores(*cands[j], xi, d)["srcv"]
                       for p, cands, xi, d in states)
            self.assertEqual(mean - F(1, 4), cand.srcv_risk(delta_law))

    def test_gamma_energy_bound(self):
        # Gamma <= 2 sqrt(Q^rho Q^theta), equality iff rho/|theta| const
        c = Cand("het", [(F(1, 2), F(1), F(1, 4), F(1), F(1, 4)),
                         (F(1, 2), F(1, 4), F(1), F(1, 4), F(1))])
        qt, qr = c.energies()
        self.assertLess(float(c.gamma()), 2 * math.sqrt(float(qr * qt)))
        red, full = nested_cands(1, F(4, 5), F(1, 4))
        qt, qr = full.energies()
        self.assertAlmostEqual(float(full.gamma()),
                               2 * math.sqrt(float(qr * qt)), places=12)


class TestNested(unittest.TestCase):
    def test_risks_and_scores_exact(self):
        red, full = nested_cands(1, F(4, 5))
        self.assertEqual((red.adv_risk(), full.adv_risk()), (F(1), F(16, 25)))
        self.assertEqual((red.q_score(), full.q_score()), (F(1), F(16, 25)))
        self.assertEqual(full.t_score(NOISE), F(36, 25))  # DACV already flipped
        self.assertEqual((red.clean_risk(), full.clean_risk()), (F(1), F(0)))

    def test_switch_radii(self):
        sw = nested_switches(b=1.0, sigma=0.5)
        self.assertAlmostEqual(sw["oracle"], 1.0, places=5)
        self.assertAlmostEqual(sw["eacv"], 1.0, places=5)
        self.assertAlmostEqual(sw["srcv_unif"], math.sqrt(3), places=6)
        # two-point noise: r^2 + r = 1 -> r = (sqrt5 - 1)/2
        self.assertAlmostEqual(sw["dacv"], (math.sqrt(5) - 1) / 2, places=6)
        self.assertIsNone(sw["clean"])  # clean CV never switches

    def test_dacv_switch_bracket_exact(self):
        for r, full_better in ((F(3, 5), True), (F(2, 3), False)):
            red, full = nested_cands(1, r)
            self.assertEqual(full.t_score(NOISE) < red.t_score(NOISE), full_better)
            self.assertLess(full.adv_risk(), red.adv_risk())  # oracle: full

    def test_omitted_covariate_opposite_failures(self):
        # gamma = 1/4: oracle switch sqrt(17)/4 - 1/4 ~ 0.781,
        # DACV ~0.618 (too early), EACV = 1 (too late), AACV exact.
        sw = nested_switches(b=1.0, sigma=0.5, gamma=0.25)
        self.assertAlmostEqual(sw["oracle"], math.sqrt(17) / 4 - 0.25, places=5)
        self.assertLess(sw["dacv"], sw["oracle"])
        self.assertGreater(sw["eacv"], sw["oracle"])
        self.assertAlmostEqual(sw["aacv_exact"], sw["oracle"], places=9)

    def test_selection_probs_exact(self):
        # r = 4/5 < 1: oracle = full. DACV P(full) -> 0, EACV -> 1.
        red, full = nested_cands(1, F(4, 5))
        states = nested_states(1, F(4, 5), F(1, 2))
        risks = (red.adv_risk(), full.adv_risk())
        p8 = selection_probs(states, risks, 8,
                             criteria=("clean", "dacv", "eacv", "aacv"),
                             psi_mode="exact")
        self.assertEqual(p8["dacv"][0][1], F(37, 256))
        self.assertEqual(p8["eacv"][0][1], F(219, 256))
        self.assertEqual(p8["aacv"][0], p8["eacv"][0])  # theta_full = 0
        self.assertEqual(p8["clean"][0][1], F(511, 512))
        for crit in p8:
            self.assertEqual(sum(p8[crit][0]), 1)

    def test_selection_probs_vs_brute_force(self):
        red, full = nested_cands(1, F(4, 5), F(1, 4))
        states = nested_states(1, F(4, 5), F(1, 2), F(1, 4))
        risks = (red.adv_risk(), full.adv_risk())
        n = 3
        exact = selection_probs(states, risks, n, criteria=("dacv", "eacv"))
        brute = {c: [F(0), F(0)] for c in exact}
        for draw in product(range(len(states)), repeat=n):
            w = F(1)
            for i in draw:
                w *= states[i][0]
            for crit in exact:
                totals = [sum(obs_scores(*states[i][1][j], states[i][2],
                                         states[i][3])[crit] for i in draw)
                          for j in range(2)]
                lo = min(totals)
                win = [j for j in range(2) if totals[j] == lo]
                for j in win:
                    brute[crit][j] += w / len(win)
        for crit in exact:
            self.assertEqual(exact[crit][0], tuple(brute[crit]))

    def test_clean_cv_wrong_side_grows(self):
        # r = 6/5 > 1: oracle = reduced, clean CV picks full w.p. -> 1
        red, full = nested_cands(1, F(6, 5))
        states = nested_states(1, F(6, 5), F(1, 2))
        res = selection_probs(states, (red.adv_risk(), full.adv_risk()), 8,
                              criteria=("clean", "dacv", "eacv"))
        self.assertEqual(res["clean"][0][1], F(511, 512))
        self.assertEqual(res["dacv"][0][1], F(0))
        self.assertEqual(res["eacv"][0][1], F(37, 256))


class TestExamples(unittest.TestCase):
    def test_example1a_eacv_fails_dacv_ok(self):
        a, b = example_cands("ex1a")
        noise = two_point(1)
        self.assertEqual((a.adv_risk(), b.adv_risk()), (F(1), F(25, 16)))
        self.assertLess(b.q_score(), a.q_score())       # EACV picks b (wrong)
        self.assertLess(a.t_score(noise), b.t_score(noise))  # DACV picks a

    def test_example1b_dacv_fails_eacv_ok(self):
        a, b = example_cands("ex1b")  # a = 1/4 analogue of paper's sqrt(a)
        noise = two_point(1)
        self.assertEqual((a.adv_risk(), b.adv_risk()), (F(1, 16), F(1, 4)))
        self.assertLess(a.q_score(), b.q_score())
        self.assertGreater(a.t_score(noise), b.t_score(noise))  # DACV wrong

    def test_example2_both_fail(self):
        a, b = example_cands("ex2")  # paper's exact numbers
        noise = two_point(1)
        self.assertEqual((a.adv_risk(), b.adv_risk()), (F(1), F(36, 25)))
        self.assertEqual((a.q_score(), b.q_score()), (F(1), F(18, 25)))
        self.assertEqual((a.t_score(noise), b.t_score(noise)), (F(3), F(48, 25)))

    def test_sharp_ratio_eacv_two(self):
        # Thm 3: EACV worst ratio 2. Oracle constant theta=1 (R=Q=1);
        # rival theta=rho=s has Q=2s^2 just below 1 but R=4s^2 -> 2.
        oracle = const_cand("o", 1)
        self.assertEqual((oracle.adv_risk(), oracle.q_score()), (F(1), F(1)))
        for s in (F(2, 3), F(7, 10), F(70, 99)):
            rival = Cand("r", [(F(1), s, s, s, s)])
            self.assertLess(rival.q_score(), oracle.q_score())  # EACV picks rival
            self.assertGreater(rival.adv_risk(), oracle.adv_risk())
        s = F(70, 99)
        rival = Cand("r", [(F(1), s, s, s, s)])
        self.assertGreater(float(rival.adv_risk()), 1.99)  # ratio -> 2

    def test_sharp_ratio_dacv(self):
        # Thm 3: DACV worst ratio 1 + 2 sqrt(u), u = sigma^2 / R*.
        # Oracle theta=0, rho=s; rival constant t with t^2 just below
        # T_oracle = s^2 + 2 s sigma (two-point noise, E|xi| = sigma).
        s, sigma = F(1, 2), F(1, 2)
        oracle = Cand("o", [(F(1), F(0), s, F(0), s)])
        noise = two_point(sigma)
        self.assertEqual(oracle.t_score(noise), F(3, 4))
        u = float(sigma ** 2 / oracle.adv_risk())
        self.assertAlmostEqual(1 + 2 * math.sqrt(u), 3.0, places=12)
        rival = const_cand("r", F(6, 7))  # R = 36/49 < 3/4 = T_oracle
        self.assertLess(rival.t_score(noise), oracle.t_score(noise))
        self.assertGreater(rival.adv_risk(), oracle.adv_risk())


class TestCorrectionsAndNoise(unittest.TestCase):
    def test_cheb_coeffs_approx_abs(self):
        for J in (1, 2, 4, 8):
            g = cheb_abs_coeffs(J)
            err = max(abs(sum(g[m] * u ** (2 * m) for m in range(J + 1)) - abs(u))
                      for u in [i / 50 for i in range(-50, 51)])
            self.assertLess(err, 2.0 / (math.pi * (2 * J + 1)) + 0.02)

    def test_psi_bias_variance_tradeoff(self):
        # sigma = 1/2, B = 3/2: bias at theta=0 shrinks with J,
        # variance at theta=1/2 explodes.
        b0 = [psi_moments(0.0, 0.5, 1.5, J)[0] for J in range(5)]
        self.assertTrue(all(x > y > 0 for x, y in zip(b0, b0[1:])))
        v = [psi_moments(0.5, 0.5, 1.5, J)[1] for J in range(5)]
        self.assertGreater(v[4], 10 * v[1])
        # plug-in bias at theta=0 is exactly sigma; soft-threshold
        # unbiased at 0 but biased -sigma for |theta| >= sigma... here
        self.assertEqual(psi_moments(0.0, 0.5, 1.5, 0, "plugin")[0], 0.5)
        self.assertEqual(psi_moments(0.0, 0.5, 1.5, 0, "soft")[0], 0.0)
        self.assertEqual(psi_moments(1.0, 0.5, 1.5, 0, "soft")[0], -0.5)

    def test_noise_law_same_variance_different_pi(self):
        # Pi proportional to E|xi| at theta=0; sparse noise kills it
        # at fixed variance.
        cand = Cand("o", [(F(1), F(0), F(4, 5), F(0), F(4, 5))])
        self.assertEqual(cand.pi(two_point(F(1, 2))), F(4, 5))
        for p in (1.0, 0.25, 0.01):
            law = sparse_noise(0.5, p)
            self.assertAlmostEqual(float(law_var(law)), 0.25, places=12)
            self.assertAlmostEqual(float(law_abs_mean(law)),
                                   0.5 * math.sqrt(p), places=12)

    def test_geometry(self):
        beta = (F(1), F(1), F(1), F(1))
        self.assertEqual(linear_rho(beta, F(1, 2), "box"), F(2))
        self.assertAlmostEqual(linear_rho(beta, F(1, 2), "l2"), 1.0, places=12)
        self.assertEqual(linear_srcv_var(beta, F(1, 2), "box_unif"), F(1, 3))
        self.assertEqual(linear_srcv_var(beta, F(1, 2), "l2_unif"), F(1, 6))
        self.assertEqual(linear_srcv_var(beta, F(1, 2), "box_corner"), F(1))

    def test_certificate(self):
        red, full = nested_cands(1, F(1, 2), F(1, 4))
        true, exact, energy = certify_gap(full, red)
        self.assertEqual(true, F(1, 2))
        self.assertEqual(exact, true)  # Gamma_red = 0, bound tight here
        self.assertAlmostEqual(energy, float(true), places=12)
        # bound is tight whenever Gamma_j = 0 (reduced has rho = 0);
        # slack appears only through the energy bound on a
        # heterogeneous winner, or finite-sample uncertainty.
        red2, full2 = nested_cands(1, F(3, 4), F(1, 4))
        true2, exact2, _ = certify_gap(full2, red2)
        self.assertEqual(exact2, true2)
        het = Cand("het", [(F(1, 2), F(1), F(1, 4), F(1), F(1, 4)),
                           (F(1, 2), F(1, 4), F(1), F(1, 4), F(1))])
        _t, exact3, energy3 = certify_gap(het, red)
        self.assertLess(energy3, float(exact3))

    def test_paired_var_srcv_common_draws(self):
        # Same delta across candidates (paper) vs population-mean score:
        # paired difference mean = SRCV risk difference exactly.
        delta_law = ((F(1, 2), F(-4, 5)), (F(1, 2), F(4, 5)))
        red, full = nested_cands(1, F(4, 5))
        states = nested_states(1, F(4, 5), F(1, 2), delta_law=delta_law)
        mu, var = paired_var(states, "srcv")
        self.assertEqual(mu, red.srcv_risk(delta_law) - full.srcv_risk(delta_law))
        self.assertGreater(var, 0)

    def test_mc_nested_direction(self):
        acc, oracle_full = mc_nested(n1=200, n2=200, r=0.8, reps=60, seed=3)
        self.assertTrue(oracle_full)
        self.assertGreater(acc["eacv"], acc["dacv"])
        self.assertGreater(acc["clean"], 0.9)


if __name__ == "__main__":
    unittest.main()
