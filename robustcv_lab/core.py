"""Exact finite analogue of robust cross-validation under covariate
perturbations (SRCV / DACV / EACV / AACV).

Reference: Zheng, Xu & Yang, "Robust Cross-Validation for Regression
under Covariate Perturbations", arXiv:2612.26949 (submitted 16 Dec 2026).
Sections read: abstract and HTML Sections 1-5 (robust losses Def. 1,
SRCV (1), DACV (2), nested-linear failure Sec. 4.1, center-radius
decomposition (5), EACV (6)-(7), population scores Prop. 1 (8)-(9),
risk bounds Props. 2-3, sharp ratios Thm. 3 (13), Examples 1-2,
AACV (16) and the two known-error corrections of Sec. 5.2).

Finite analogue.  A candidate predictor, at a clean covariate x whose
admissible perturbed inputs form a set A(x), is summarised by the
endpoints m <= M of its prediction range over A(x): center
c = (M+m)/2, radius rho = (M-m)/2, center error theta = f(x) - c.
Squared adversarial risk is (|theta| + rho)^2 exactly (eq. (5)).
Candidates are finite populations of atoms (prob, theta, rho,
clean_err, sens): clean_err = f(x) - f_hat(x) (equals theta when the
clean prediction is the center, e.g. linear predictors on symmetric
attack sets), sens = d f_hat / d delta for a scalar perturbation
delta of the attacked coordinate (rho = |sens| * r there).
Noise xi and perturbation delta are finite laws.  Everything in the
population/selection layer is fractions.Fraction; floats appear only
in switch-radius bisection, Chebyshev corrections and Gaussian MC.
"""
from __future__ import annotations

import math
import random
from fractions import Fraction
from itertools import product

F = Fraction


# ---------------------------------------------------------------- laws
def two_point(sigma):
    """xi = +/- sigma with prob 1/2 each; Var = sigma^2, E|xi| = sigma."""
    return ((F(1, 2), F(sigma)), (F(1, 2), -F(sigma)))


def sparse_noise(sigma, p):
    """xi = 0 w.p. 1-p, +/- sigma/sqrt(p) w.p. p/2 (float law).

    Var = sigma^2 for every p but E|xi| = sigma*sqrt(p) -> 0.
    Returned with float atoms; only used for E|xi| / Pi comparisons.
    """
    a = float(sigma) / math.sqrt(float(p))
    return ((1.0 - float(p), 0.0), (float(p) / 2, a), (float(p) / 2, -a))


def law_mean(law):
    return sum(p * v for p, v in law)


def law_var(law):
    mu = law_mean(law)
    return sum(p * (v - mu) ** 2 for p, v in law)


def law_abs_mean(law):
    return sum(p * abs(v) for p, v in law)


# ------------------------------------------------------------ candidates
class Cand:
    """Finite population of atoms (prob, theta, rho, clean_err, sens)."""

    def __init__(self, name, atoms):
        self.name = name
        self.atoms = tuple(atoms)
        assert sum(a[0] for a in self.atoms) == 1

    def clean_risk(self):
        return sum(p * ce * ce for p, th, rho, ce, s in self.atoms)

    def adv_risk(self):
        """R^A = E[(|theta| + rho)^2]  (eq. (5) averaged)."""
        return sum(p * (abs(th) + rho) ** 2 for p, th, rho, ce, s in self.atoms)

    def q_score(self):
        """Q = E[theta^2 + rho^2]: EACV population target (eq. (8))."""
        return sum(p * (th * th + rho * rho) for p, th, rho, ce, s in self.atoms)

    def gamma(self):
        """Gamma = 2 E[rho |theta|]: interaction EACV omits."""
        return sum(p * 2 * rho * abs(th) for p, th, rho, ce, s in self.atoms)

    def pi(self, noise):
        """Pi = 2 E[rho (|theta+xi| - |theta|)]: DACV noise penalty."""
        tot = F(0)
        for p, th, rho, ce, s in self.atoms:
            e = sum(q * abs(th + xi) for q, xi in noise)
            tot += p * 2 * rho * (e - abs(th))
        return tot

    def t_score(self, noise):
        """T = R^A + Pi: DACV population target (Prop. 1)."""
        return self.adv_risk() + self.pi(noise)

    def srcv_risk(self, delta_law):
        """E[(theta - sens*delta)^2]: stochastic robust risk (target of
        SRCV up to the candidate-independent E xi^2)."""
        vd = law_var(delta_law)
        md = law_mean(delta_law)
        return sum(p * ((th - s * md) ** 2 + s * s * vd)
                   for p, th, rho, ce, s in self.atoms)

    def energies(self):
        """(Q^theta, Q^rho) of Sec. 6.1; Gamma <= 2 sqrt(Q^rho Q^theta)."""
        qt = sum(p * th * th for p, th, rho, ce, s in self.atoms)
        qr = sum(p * rho * rho for p, th, rho, ce, s in self.atoms)
        return qt, qr


def const_cand(name, theta):
    return Cand(name, [(F(1), F(theta), F(0), F(theta), F(0))])


def nested_cands(b, r, gamma=F(0)):
    """Discrete nested-linear analogue of Sec. 4.1.

    f = X1 + b X2 + gamma X3, X2, X3 in {-1, 1} uniform independent,
    attack |delta| <= r on X2 only.  Reduced f1 = X1 (rho = 0,
    theta = b X2 + gamma X3); full f2 = X1 + b X2 (center error
    gamma X3, rho = b r, sens = b).  gamma = 0 is the paper's
    correctly specified case; gamma > 0 a shared omitted covariate.
    """
    b, r, gamma = F(b), F(r), F(gamma)
    red, full = [], []
    for x2 in (1, -1):
        for x3 in (1, -1):
            p = F(1, 4)
            red.append((p, b * x2 + gamma * x3, F(0), b * x2 + gamma * x3, F(0)))
            full.append((p, gamma * x3, b * r, gamma * x3, b))
    return Cand("reduced", red), Cand("full", full)


def example_cands(which):
    """Examples 1-2 of Sec. 4.3: X = 0, f = 0, A(0) = [-1, 1].

    Returns (cand1, cand2) with exact rational parameters:
    ex1a: f1 = 1, f2 = (5/4)(1+z)/2   (b = 5/4 in (1, sqrt2))
    ex1b: f1 = z/2, f2 = sqrt(1/2) -> use a = 1/4, f2 = 1/2 instead
          (same structure: R1 = a^2 < a = R2, theta1 = 0, rho1 = a)
    ex2:  f1 = z, f2 = 3(z-1)/5       (paper's exact numbers)
    Atom: (prob, theta, rho, clean_err, sens); clean_err = -f_hat(0).
    """
    if which == "ex1a":      # f2 range [0, 5/4]: c = 5/8, rho = 5/8
        return (const_cand("f1=1", -1),
                Cand("f2=5(1+z)/8", [(F(1), F(-5, 8), F(5, 8), F(-5, 8), F(5, 8))]))
    if which == "ex1b":      # a = 1/4: f1 = z/4, f2 = 1/2
        return (Cand("f1=z/4", [(F(1), F(0), F(1, 4), F(0), F(1, 4))]),
                const_cand("f2=1/2", F(-1, 2)))
    if which == "ex2":       # f2 range [-6/5, 0]: c = -3/5, rho = 3/5
        return (Cand("f1=z", [(F(1), F(0), F(1), F(0), F(1))]),
                Cand("f2=3(z-1)/5", [(F(1), F(3, 5), F(3, 5), F(3, 5), F(3, 5))]))
    raise ValueError(which)


# ------------------------------------------------------- per-obs scores
def obs_scores(theta, rho, clean_err, sens, xi, delta, psi=None):
    """Validation scores for one observation, exact Fractions.

    clean: (Y - f_hat(x))^2 = (clean_err + xi)^2
    srcv:  (Y - f_hat(x+delta))^2 = (theta + xi - sens*delta)^2
    dacv:  (|Y-c| + rho)^2,  Y-c = theta + xi
    eacv:  (Y-c)^2 + rho^2  (= mean of squared endpoint residuals)
    aacv:  eacv + 2 rho psi  (psi estimates |theta|; psi=|theta| exact,
           psi=|Y-c| plug-in reproduces DACV identically)
    """
    w = theta + xi
    out = {
        "clean": (clean_err + xi) ** 2,
        "srcv": (w - sens * delta) ** 2,
        "dacv": (abs(w) + rho) ** 2,
        "eacv": w * w + rho * rho,
    }
    if psi is not None:
        out["aacv"] = out["eacv"] + 2 * rho * psi
    return out


def nested_states(b, r, sigma, gamma=F(0), delta_law=None):
    """Joint validation states for the nested analogue.

    Each state: (prob, [(theta, rho, clean_err, sens) per candidate],
    xi, delta).  Candidates share (X2, X3, xi, delta) as in the paper
    (same validation draws across candidates).
    """
    b, r, gamma = F(b), F(r), F(gamma)
    if delta_law is None:
        delta_law = ((F(1), F(0)),)
    states = []
    for x2 in (1, -1):
        for x3 in (1, -1):
            for q, xi in two_point(sigma):
                for pd, delta in delta_law:
                    p = F(1, 4) * q * pd
                    cands = [(b * x2 + gamma * x3, F(0), b * x2 + gamma * x3, F(0)),
                             (gamma * x3, b * r, gamma * x3, b)]
                    states.append((p, cands, xi, delta))
    return states


def _count_vectors(k, n):
    if k == 1:
        yield (n,)
        return
    for first in range(n + 1):
        for rest in _count_vectors(k - 1, n - first):
            yield (first,) + rest


def selection_probs(states, risks, n, criteria=("clean", "srcv", "dacv", "eacv"),
                    psi_mode=None):
    """Exact P(select each candidate) for validation size n.

    Enumerates count vectors over joint states (multinomial weights,
    Fraction).  Ties split uniformly.  psi_mode: None, 'exact'
    (psi = |theta|) or 'plugin' (psi = |Y-c|, equals DACV).
    Returns {criterion: (probs tuple, expected excess adv. risk)}.
    """
    k = len(risks)
    # per-state score vectors
    per_state = []
    for p, cands, xi, delta in states:
        row = {}
        for crit in criteria:
            vals = []
            for theta, rho, ce, sens in cands:
                psi = None
                if crit == "aacv":
                    psi = abs(theta) if psi_mode == "exact" else abs(theta + xi)
                vals.append(obs_scores(theta, rho, ce, sens, xi, delta, psi)[crit])
            row[crit] = vals
        per_state.append((p, row))
    # merge states with identical score vectors (probabilities add)
    merged = {}
    for p, row in per_state:
        key = tuple(tuple(row[c]) for c in criteria)
        if key in merged:
            merged[key][0] += p
        else:
            merged[key] = [p, row]
    per_state = [(p, row) for p, row in merged.values()]
    best = min(risks)
    acc = {c: [F(0)] * k for c in criteria}
    excess = {c: F(0) for c in criteria}
    fact = [math.factorial(i) for i in range(n + 1)]
    # scale scores to integers (common denominator) for fast totals
    denom = 1
    for _p, row in per_state:
        for crit in criteria:
            for v in row[crit]:
                denom = denom * v.denominator // math.gcd(denom, v.denominator)
    int_scores = [{crit: [int(v * denom) for v in row[crit]]
                   for crit in criteria} for _p, row in per_state]
    pow_p = [[p ** c / fact[c] for c in range(n + 1)] for p, _r in per_state]
    for counts in _count_vectors(len(per_state), n):
        w = F(fact[n])
        for i, c in enumerate(counts):
            if c:
                w *= pow_p[i][c]
        if w == 0:
            continue
        nz = [(i, c) for i, c in enumerate(counts) if c]
        for crit in criteria:
            totals = [sum(c * int_scores[i][crit][j] for i, c in nz)
                      for j in range(k)]
            lo = min(totals)
            winners = [j for j in range(k) if totals[j] == lo]
            for j in winners:
                acc[crit][j] += w / len(winners)
                excess[crit] += w * (risks[j] - best) / len(winners)
    return {c: (tuple(acc[c]), excess[c]) for c in criteria}


def paired_var(states, crit, psi_mode=None):
    """Var of paired score difference (cand0 - cand1), exact."""
    diffs = []
    for p, cands, xi, delta in states:
        vals = []
        for theta, rho, ce, sens in cands:
            psi = None
            if crit == "aacv":
                psi = abs(theta) if psi_mode == "exact" else abs(theta + xi)
            vals.append(obs_scores(theta, rho, ce, sens, xi, delta, psi)[crit])
        diffs.append((p, vals[0] - vals[1]))
    mu = sum(p * d for p, d in diffs)
    return mu, sum(p * (d - mu) ** 2 for p, d in diffs)


# --------------------------------------------------------- switch radii
def switch_radius(score_red, score_full, lo=0.0, hi=4.0):
    """Float bisection: r where score_full(r) - score_red(r) crosses 0
    upward (full better below, reduced better above)."""
    flo = score_full(lo) - score_red(lo)
    fhi = score_full(hi) - score_red(hi)
    if flo > 0 or fhi < 0:
        return None
    for _ in range(80):
        mid = (lo + hi) / 2
        if score_full(mid) - score_red(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def nested_switches(b=1.0, sigma=0.5, gamma=0.0):
    """Population switch radii (float) for every criterion, nested
    analogue with two-point noise +/- sigma and uniform[-r, r]
    stochastic perturbation (Var = r^2/3, as in the paper's SRCV
    switch near sqrt(3) when b = 1)."""
    def mk(r):
        return nested_cands(F(b).limit_denominator(10 ** 6),
                            F(r).limit_denominator(10 ** 6),
                            F(gamma).limit_denominator(10 ** 6))
    noise = two_point(F(sigma).limit_denominator(10 ** 6))
    out = {}
    out["oracle"] = switch_radius(lambda r: float(mk(r)[0].adv_risk()),
                                  lambda r: float(mk(r)[1].adv_risk()))
    out["clean"] = switch_radius(lambda r: float(mk(r)[0].clean_risk()),
                                 lambda r: float(mk(r)[1].clean_risk()))
    out["srcv_unif"] = switch_radius(
        lambda r: float(mk(r)[0].srcv_risk(((F(1), F(0)),))),
        lambda r: gamma ** 2 + b * b * r * r / 3)
    out["dacv"] = switch_radius(lambda r: float(mk(r)[0].t_score(noise)),
                                lambda r: float(mk(r)[1].t_score(noise)))
    out["eacv"] = switch_radius(lambda r: float(mk(r)[0].q_score()),
                                lambda r: float(mk(r)[1].q_score()))
    out["aacv_exact"] = out["oracle"]
    return out


# ------------------------------------------- AACV correction estimators
def cheb_abs_coeffs(J):
    """Even Chebyshev expansion of |u| on [-1, 1] truncated at J
    (Sec. 5.2.1): G_J(u) = sum_m g_{2m} u^{2m}, float coefficients."""
    # T_{2j}(u) coefficients via recurrence
    polys = [[1.0], [0.0, 1.0]]
    for _ in range(2, 2 * J + 1):
        prev, prev2 = polys[-1], polys[-2]
        cur = [0.0] * (len(prev) + 1)
        for i, c in enumerate(prev):
            cur[i + 1] += 2 * c
        for i, c in enumerate(prev2):
            cur[i] -= c
        polys.append(cur)
    g = [0.0] * (J + 1)
    g[0] += 2.0 / math.pi
    for j in range(1, J + 1):
        coef = (4.0 / math.pi) * ((-1) ** (j + 1)) / (4 * j * j - 1)
        for i, c in enumerate(polys[2 * j]):
            if i % 2 == 0:
                g[i // 2] += coef * c
    return g


def _even_monomial_unbiased(W, sigma, m):
    """h_m(W) with E[h_m(theta+xi)] = theta^{2m} for xi = +/- sigma.

    Triangular system from E[W^{2k}] = sum_j C(2k, 2j) theta^{2j}
    sigma^{2(k-j)}; solved recursively (float)."""
    if m == 0:
        return 1.0
    val = W ** (2 * m)
    for j in range(m):
        val -= math.comb(2 * m, 2 * j) * sigma ** (2 * (m - j)) * \
            _even_monomial_unbiased(W, sigma, j)
    return val


def psi_cheb(W, sigma, B, J):
    """AACV correction: B * G_J(theta/B) with theta^{2m} replaced by
    its unbiased two-point-noise estimate (analogue of (18))."""
    g = cheb_abs_coeffs(J)
    return B * sum(g[m] * _even_monomial_unbiased(W, sigma, m) / B ** (2 * m)
                   for m in range(J + 1))


def psi_moments(theta, sigma, B, J, kind="cheb"):
    """(bias, var) of a psi estimator at center error theta, xi=+-sigma."""
    vals = []
    for xi in (sigma, -sigma):
        W = theta + xi
        if kind == "cheb":
            vals.append(psi_cheb(W, sigma, B, J))
        elif kind == "plugin":
            vals.append(abs(W))
        elif kind == "soft":
            vals.append(max(abs(W) - sigma, 0.0))
        elif kind == "exact":
            vals.append(abs(theta))
    mu = sum(vals) / 2
    var = sum((v - mu) ** 2 for v in vals) / 2
    return mu - abs(theta), var


# ------------------------------------------------------------- geometry
def linear_rho(beta, r, geometry):
    """Radius of beta . x' over attack set around x (exact for box,
    float for L2 ball).  beta: tuple of Fractions."""
    if geometry == "box":
        return r * sum(abs(b) for b in beta)
    if geometry == "l2":
        return float(r) * math.sqrt(sum(float(b) ** 2 for b in beta))
    raise ValueError(geometry)


def linear_srcv_var(beta, r, geometry):
    """Var(beta . delta): uniform box [-r, r]^d vs uniform L2 ball
    (E delta_j^2 = r^2/(d+2)) vs corner (Rademacher) box."""
    d = len(beta)
    s2 = sum(b * b for b in beta)
    if geometry == "box_unif":
        return r * r * s2 / 3
    if geometry == "box_corner":
        return r * r * s2
    if geometry == "l2_unif":
        return r * r * s2 / (d + 2)
    raise ValueError(geometry)


# -------------------------------------------------------- certificates
def certify_gap(cand_k, cand_j):
    """Population energy certificate (Sec. 6.1, Prop. 5 analogue):
    R_j - R_k = (Q_j - Q_k) + Gamma_j - Gamma_k
              >= (Q_j - Q_k) - Gamma_k,
    and Gamma_k <= 2 sqrt(Q_k^rho Q_k^theta).  Returns (true gap,
    certified lower bound using exact Gamma_k, certified bound using
    the energy bound).  Positive bound certifies k strictly better."""
    true = cand_j.adv_risk() - cand_k.adv_risk()
    exact = (cand_j.q_score() - cand_k.q_score()) - cand_k.gamma()
    qt, qr = cand_k.energies()
    energy = float(cand_j.q_score() - cand_k.q_score()) - 2 * math.sqrt(float(qr * qt))
    return true, exact, energy


# ------------------------------------------------------------- Gaussian MC
def mc_nested(n1=200, n2=200, r=0.8, sigma=0.5, reps=400, seed=7,
              gamma=0.0):
    """Paper-scale nested-linear MC (float): OLS reduced/full on n1,
    validation criteria on n2.  SRCV delta ~ U[-r, r]; AACV uses the
    oracle psi = |theta| (labelled as such).  Returns selection
    accuracy vs the limiting oracle (full iff (r+gamma)^2 < 1+gamma^2
    in adv. risk with b = 1) and mean scores."""
    rng = random.Random(seed)
    oracle_full = (r + gamma) ** 2 < 1 + gamma ** 2
    wins = {c: 0 for c in ("clean", "srcv", "dacv", "eacv", "aacv")}
    for _ in range(reps):
        # training: OLS without intercept, X ~ N(0, I), Y = X1+X2+gamma X3+xi
        s11 = s12 = s22 = t1 = t2 = 0.0
        for _i in range(n1):
            x1, x2, x3 = rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)
            y = x1 + x2 + gamma * x3 + rng.gauss(0, sigma)
            s11 += x1 * x1; s12 += x1 * x2; s22 += x2 * x2
            t1 += x1 * y; t2 += x2 * y
        alpha = t1 / s11
        det = s11 * s22 - s12 * s12
        beta1 = (t1 * s22 - t2 * s12) / det
        beta2 = (t2 * s11 - t1 * s12) / det
        scores = {c: [0.0, 0.0] for c in wins}
        for _i in range(n2):
            x1, x2, x3 = rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)
            y = x1 + x2 + gamma * x3 + rng.gauss(0, sigma)
            delta = rng.uniform(-r, r)
            # reduced: center alpha x1, rho 0 ; full: center beta1 x1+beta2 x2
            c_red, c_full = alpha * x1, beta1 * x1 + beta2 * x2
            rho_full = abs(beta2) * r
            theta_full = (x1 + x2 + gamma * x3) - c_full
            scores["clean"][0] += (y - c_red) ** 2
            scores["clean"][1] += (y - c_full) ** 2
            scores["srcv"][0] += (y - c_red) ** 2
            scores["srcv"][1] += (y - (beta1 * x1 + beta2 * (x2 + delta))) ** 2
            scores["dacv"][0] += (y - c_red) ** 2
            scores["dacv"][1] += (abs(y - c_full) + rho_full) ** 2
            scores["eacv"][0] += (y - c_red) ** 2
            scores["eacv"][1] += (y - c_full) ** 2 + rho_full ** 2
            scores["aacv"][0] += (y - c_red) ** 2
            scores["aacv"][1] += (y - c_full) ** 2 + rho_full ** 2 + \
                2 * rho_full * abs(theta_full)
        for c in wins:
            pick_full = scores[c][1] < scores[c][0]
            if pick_full == oracle_full:
                wins[c] += 1
    return {c: wins[c] / reps for c in wins}, oracle_full
