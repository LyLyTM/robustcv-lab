"""robustcv-lab: exact finite analogue of robust cross-validation."""
from .core import (  # noqa: F401
    Cand, certify_gap, cheb_abs_coeffs, const_cand, example_cands,
    law_abs_mean, law_mean, law_var, linear_rho, linear_srcv_var,
    mc_nested, nested_cands, nested_states, nested_switches,
    obs_scores, paired_var, psi_cheb, psi_moments, selection_probs,
    sparse_noise, switch_radius, two_point,
)

__version__ = "0.1.0"
