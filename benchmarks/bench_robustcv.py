"""15 benchmark tables for robustcv-lab. Run: python3 benchmarks/bench_robustcv.py"""
import math
import sys
from fractions import Fraction as F
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from robustcv_lab.core import (
    Cand, certify_gap, const_cand, example_cands, law_abs_mean, law_var,
    linear_rho, linear_srcv_var, mc_nested, nested_cands, nested_states,
    nested_switches, obs_scores, paired_var, psi_moments, selection_probs,
    sparse_noise, two_point,
)

NOISE = two_point(F(1, 2))


def fl(x, nd=4):
    return f"{float(x):.{nd}f}"


print("== Bang 1. Nested-linear (b=1, sigma=1/2 hai diem): risk/score theo r ==")
print("r      R_red R_full  Q_full  T_full(DACV)  clean_full  oracle  DACV  EACV")
for r in (F(0), F(1, 4), F(1, 2), F(3, 5), F(2, 3), F(4, 5), F(1), F(6, 5), F(3, 2), F(2)):
    red, full = nested_cands(1, r)
    pick = lambda a, b: "full" if b < a else ("red" if a < b else "tie")
    print(f"{fl(r,2)}  {fl(red.adv_risk())} {fl(full.adv_risk())}  {fl(full.q_score())}  "
          f"{fl(full.t_score(NOISE))}        {fl(full.clean_risk())}      "
          f"{pick(red.adv_risk(), full.adv_risk()):5s} {pick(red.t_score(NOISE), full.t_score(NOISE)):5s} "
          f"{pick(red.q_score(), full.q_score())}")

print("\n== Bang 2. Ban kinh lat (switch radius) theo sigma, nested b=1 ==")
print("sigma  oracle  clean   SRCV(unif)  DACV    EACV   DACV(Gauss, E|xi|=sigma*sqrt(2/pi))")
for sigma in (0.0, 0.25, 0.5, 1.0, 2.0):
    sw = nested_switches(1.0, sigma)
    # Gaussian DACV: r^2 + 2 r sigma sqrt(2/pi) = 1
    c = sigma * math.sqrt(2 / math.pi)
    g = -c + math.sqrt(c * c + 1)
    print(f"{sigma:.2f}   {sw['oracle']:.4f}  {str(sw['clean']):6s}  {sw['srcv_unif']:.4f}      "
          f"{sw['dacv']:.4f}  {sw['eacv']:.4f}  {g:.4f}")

print("\n== Bang 3. Vi du 1-2 cua bai bao (Muc 4.3), nhieu hai diem +-1 ==")
for ex in ("ex1a", "ex1b", "ex2"):
    a, b = example_cands(ex)
    n1 = two_point(1)
    print(f"{ex}: R=({fl(a.adv_risk())},{fl(b.adv_risk())}) Q=({fl(a.q_score())},{fl(b.q_score())}) "
          f"T=({fl(a.t_score(n1))},{fl(b.t_score(n1))}) oracle=cand1 "
          f"EACV={'cand1' if a.q_score()<b.q_score() else 'cand2'} "
          f"DACV={'cand1' if a.t_score(n1)<b.t_score(n1) else 'cand2'}")

print("\n== Bang 4. Ti so sac Dinh ly 3: EACV -> 2, DACV -> 1+2sqrt(u) ==")
oracle_e = const_cand("o", 1)  # R=Q=1
for s in (F(1, 2), F(2, 3), F(7, 10), F(70, 99)):
    rival = Cand("r", [(F(1), s, s, s, s)])  # Q=2s^2, R=4s^2
    print(f"EACV rival theta=rho={fl(s,3)} Q_rival={fl(rival.q_score())} "
          f"Q_oracle=1.0000 R_ratio={fl(rival.adv_risk()/oracle_e.adv_risk())} "
          f"EACV={'rival(sai)' if rival.q_score()<1 else 'oracle'}")
for sigma in (F(1, 4), F(1, 2), F(1), F(2)):
    s = F(1, 2)
    oracle_d = Cand("o", [(F(1), F(0), s, F(0), s)])
    t = oracle_d.t_score(two_point(sigma))
    u = float(sigma ** 2 / oracle_d.adv_risk())
    print(f"DACV sigma={fl(sigma,2)} u={u:.3f} T_oracle={fl(t)} "
          f"worst_ratio={1+2*math.sqrt(u):.4f} (=T_oracle/R*={fl(t/oracle_d.adv_risk())})")

print("\n== Bang 5. Xac suat chon dung chinh xac theo n2 (liet ke vector dem) ==")
for r in (F(4, 5), F(6, 5)):
    red, full = nested_cands(1, r)
    states = nested_states(1, r, F(1, 2))
    risks = (red.adv_risk(), full.adv_risk())
    oracle = 1 if risks[1] < risks[0] else 0
    print(f"r={fl(r,2)} oracle={'full' if oracle else 'reduced'}")
    for n in (1, 2, 4, 8, 12):
        res = selection_probs(states, risks, n,
                              criteria=("clean", "dacv", "eacv", "aacv"),
                              psi_mode="exact")
        print(f"  n2={n:2d} " + "  ".join(
            f"{c}={fl(res[c][0][oracle],3)}" for c in res) +
            f"  E[excess DACV]={fl(res['dacv'][1],3)} EACV={fl(res['eacv'][1],3)}")

print("\n== Bang 6. SRCV: mot draw delta vs trung binh hoa (Rao-Blackwell), r=4/5 ==")
for name, dlaw in (("delta=+-r", ((F(1, 2), F(-4, 5)), (F(1, 2), F(4, 5)))),
                   ("delta 3 diem", ((F(1, 4), F(-4, 5)), (F(1, 2), F(0)), (F(1, 4), F(4, 5))))):
    red, full = nested_cands(1, F(4, 5))
    states = nested_states(1, F(4, 5), F(1, 2), delta_law=dlaw)
    risks = (red.adv_risk(), full.adv_risk())
    mu, var = paired_var(states, "srcv")
    print(f"{name}: SRCV risk red={fl(red.srcv_risk(dlaw))} full={fl(full.srcv_risk(dlaw))} "
          f"paired diff mean={fl(mu)} var={fl(var)}")
    for n in (2, 4, 8):
        res = selection_probs(states, risks, n, criteria=("srcv",))
        print(f"  n2={n} P(SRCV chon full)={fl(res['srcv'][0][1],3)}")

print("\n== Bang 7. Bo sot bien chung gamma: DACV lat som, EACV lat muon ==")
print("gamma  oracle  DACV    EACV    AACV(exact)  SRCV(unif)")
for gamma in (0.0, 0.125, 0.25, 0.5, 0.75):
    sw = nested_switches(1.0, 0.5, gamma)
    print(f"{gamma:.3f}  {sw['oracle']:.4f}  {sw['dacv']:.4f}  {sw['eacv']:.4f}  "
          f"{sw['aacv_exact']:.4f}       {sw['srcv_unif']:.4f}")

print("\n== Bang 8. Uoc luong psi cho AACV: bias/var theo theta (sigma=1/2, B=3/2) ==")
print("theta  plugin(bias,var)   soft(bias,var)    " +
      "  ".join(f"chebJ{J}(bias,var)" for J in range(5)))
for th in (0.0, 0.25, 0.5, 1.0, 1.5):
    cells = [psi_moments(th, 0.5, 1.5, 0, "plugin"), psi_moments(th, 0.5, 1.5, 0, "soft")]
    cells += [psi_moments(th, 0.5, 1.5, J) for J in range(5)]
    print(f"{th:.2f}   " + "  ".join(f"({b:+.3f},{v:.3f})" for b, v in cells))

print("\n== Bang 9. Chung chi (certificate) gamma=1/4: gap that vs can duoi ==")
print("r     gap R_red-R_full  can exact  can energy  chung chi duoc?")
for r in (F(1, 4), F(1, 2), F(5, 8), F(3, 4), F(7, 8)):
    red, full = nested_cands(1, r, F(1, 4))
    true, exact, energy = certify_gap(full, red)
    print(f"{fl(r,3)}  {fl(true)}            {fl(exact)}     {energy:.4f}      "
          f"{'full tot hon' if exact > 0 else 'im lang'}")
het = Cand("het", [(F(1, 2), F(1), F(1, 4), F(1), F(1, 4)),
                   (F(1, 2), F(1, 4), F(1), F(1, 4), F(1))])
red, _ = nested_cands(1, F(1, 2), F(1, 4))
true, exact, energy = certify_gap(het, red)
print(f"winner di the: gap={fl(true)} can exact={fl(exact)} can energy={energy:.4f} "
      f"(energy long hon {float(exact)-energy:.4f})")

print("\n== Bang 10. Nhieu ho ung vien K: P(chon oracle), E[excess] chinh xac ==")
# candidates theta_j = 1 - rho_j/2 ... frontier; xi hai diem, states chi xi
for K in (2, 4, 8, 16):
    cands = []
    for j in range(K):
        rho = F(j, 2 * (K - 1)) if K > 1 else F(0)     # rho in [0, 1/2]
        theta = 1 - rho - F(j * j, 4 * (K - 1) ** 2)   # R dip o giua
        cands.append(Cand(f"c{j}", [(F(1), theta, rho, theta, rho)]))
    risks = tuple(c.adv_risk() for c in cands)
    oracle = min(range(K), key=lambda j: risks[j])
    states = []
    for q, xi in two_point(F(1, 2)):
        states.append((q, [(c.atoms[0][1], c.atoms[0][2], c.atoms[0][3],
                            c.atoms[0][4]) for c in cands], xi, F(0)))
    for n in (4, 12):
        res = selection_probs(states, risks, n, criteria=("dacv", "eacv"))
        print(f"K={K:2d} n2={n:2d} oracle=c{oracle} R*={fl(risks[oracle],3)} "
              f"P(DACV)={fl(res['dacv'][0][oracle],3)} P(EACV)={fl(res['eacv'][0][oracle],3)} "
              f"E[excess DACV]={fl(res['dacv'][1],3)} EACV={fl(res['eacv'][1],3)}")

print("\n== Bang 11. Sai so uoc luong training (beta_hat-1=eps) theo n1, r=4/5 ==")
print("n1   E[R_full]  E[Q_full]  E[T_full]  P(R_full<1)  (red: R=Q=T=1)")
for n1 in (1, 2, 4, 8, 16, 64):
    eR = eQ = eT = pwin = F(0)
    for k in range(n1 + 1):
        p = F(math.comb(n1, k), 2 ** n1)
        eps = F(2 * k - n1, 2 * n1)          # sigma=1/2
        rho = F(4, 5) * abs(1 + eps)
        cand = Cand("full", [(F(1, 2), eps, rho, eps, 1 + eps),
                             (F(1, 2), -eps, rho, -eps, 1 + eps)])
        eR += p * cand.adv_risk(); eQ += p * cand.q_score()
        eT += p * cand.t_score(NOISE)
        if cand.adv_risk() < 1:
            pwin += p
    print(f"{n1:3d}  {fl(eR)}     {fl(eQ)}     {fl(eT)}     {fl(pwin,3)}")

print("\n== Bang 12. Hinh hoc tan cong: box vs L2, dac vs thua (||beta||_2=1) ==")
for name, beta in (("thua (1,0,0,0)", (F(1), F(0), F(0), F(0))),
                   ("dac (1/2 x4)", (F(1, 2),) * 4),
                   ("dac 16 chieu 1/4", (F(1, 4),) * 16)):
    r = F(1, 2)
    print(f"{name}: rho_box={fl(linear_rho(beta, r, 'box'),3)} "
          f"rho_L2={linear_rho(beta, r, 'l2'):.3f} "
          f"SRCVvar box_unif={fl(linear_srcv_var(beta, r, 'box_unif'),3)} "
          f"box_corner={fl(linear_srcv_var(beta, r, 'box_corner'),3)} "
          f"L2_unif={fl(linear_srcv_var(beta, r, 'l2_unif'),3)}")

print("\n== Bang 13. Ung vien phi tuyen: clean pred != center ==")
# f=0, A=[-1,1], f_hat(z)=z^2: range [0,1], c=1/2, rho=1/2, theta=1/2,
# clean f_hat(0)=0. So sanh const -1/4 (theta=1/4).
quad = Cand("z^2", [(F(1), F(1, 2), F(1, 2), F(0), F(0))])
const = const_cand("const-1/4", F(1, 4))
print(f"quad: clean={fl(quad.clean_risk())} R={fl(quad.adv_risk())} Q={fl(quad.q_score())} "
      f"T={fl(quad.t_score(NOISE))}")
print(f"const: clean={fl(const.clean_risk())} R={fl(const.adv_risk())} Q={fl(const.q_score())} "
      f"T={fl(const.t_score(NOISE))}")
print("clean CV chon quad (sai, clean=0), oracle/EACV/DACV chon const")

print("\n== Bang 14. Luat nhieu cung phuong sai, khac E|xi|: Pi cua DACV ==")
cand = Cand("o", [(F(1), F(0), F(4, 5), F(0), F(4, 5))])
print(f"hai diem +-1/2: Var={fl(law_var(NOISE))} E|xi|={fl(law_abs_mean(NOISE))} Pi={fl(cand.pi(NOISE))}")
for p in (0.25, 0.04, 0.01):
    law = sparse_noise(0.5, p)
    print(f"thua p={p}: Var={float(law_var(law)):.4f} E|xi|={float(law_abs_mean(law)):.4f} "
          f"Pi={2*0.8*float(law_abs_mean(law)):.4f}")
print(f"Gauss sigma=1/2: E|xi|={0.5*math.sqrt(2/math.pi):.4f} Pi={1.6*0.5*math.sqrt(2/math.pi):.4f}")
print(f"Laplace Var=1/4: E|xi|={0.5/math.sqrt(2):.4f} Pi={1.6*0.5/math.sqrt(2):.4f}")

print("\n== Bang 15. MC quy mo bai bao nested Gaussian n1=n2=200, 400 reps ==")
print("r     oracle  clean  SRCV   DACV   EACV   AACV(psi oracle)")
for r in (0.5, 0.678, 0.8, 0.95, 1.0, 1.2, 1.732):
    acc, oracle_full = mc_nested(200, 200, r, 0.5, reps=400, seed=7)
    print(f"{r:.3f}  {'full' if oracle_full else 'red ':6s}  " +
          "  ".join(f"{acc[c]:.3f}" for c in ("clean", "srcv", "dacv", "eacv", "aacv")))
for r in (0.7, 0.9):
    acc, oracle_full = mc_nested(200, 200, r, 0.5, reps=400, seed=11, gamma=0.25)
    print(f"gamma=1/4 r={r} (oracle {'full' if oracle_full else 'red'}): " +
          "  ".join(f"{c}={acc[c]:.3f}" for c in acc))
