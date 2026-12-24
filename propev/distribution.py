"""Points mixture distribution, tail probabilities and market blending."""

import os
import json
import time
import unicodedata
import numpy as np
import pandas as pd
import scipy.stats as stats
import scipy.optimize as opt
import scipy.special as sp
from typing import Dict, Any, Tuple, Optional, List, Union

from . import config as cfg
from .pricing import compute_market_overround, devig_market
from .model import _build_raw_minutes_mixture_weights


# %% [Cell 4] Self-Consistent Mixture Engine & Exact Tail Probability Uncertainty
def build_minutes_distribution(
    rolling_min_15: float,
    rolling_min_std_15: float,
    is_b2b: int,
    is_home: int,
    abs_margin_dev: float,
    minutes_model: Dict[str, Any],
    foul_trouble_drag: float = 0.0,
    foul_risk_factor: float = 1.0,
    teammate_min_bonus: float = 0.0,
    rolling_min_40: Optional[float] = None,
    expected_margin: float = 0.0
) -> Tuple[np.ndarray, np.ndarray, float]:
    min_grid = np.linspace(1.0, 58.0, 115)
    weights, target_mean = _build_raw_minutes_mixture_weights(
        min_grid, rolling_min_15, rolling_min_std_15, is_b2b, is_home, abs_margin_dev,
        minutes_model, foul_trouble_drag=foul_trouble_drag, foul_risk_factor=foul_risk_factor,
        teammate_min_bonus=teammate_min_bonus, rolling_min_40=rolling_min_40,
        expected_margin=expected_margin
    )

    cal_x = minutes_model.get('pit_cal_x')
    cal_y = minutes_model.get('pit_cal_y')
    if cal_x is not None and cal_y is not None:
        raw_cdf = np.concatenate([[0.0], np.cumsum(weights)])
        cal_cdf = np.interp(raw_cdf, cal_x, cal_y)
        cal_weights = np.clip(np.diff(cal_cdf), 0.0, None)
        w_sum = float(cal_weights.sum())
        if w_sum > 1e-9:
            weights = cal_weights / w_sum

    realized_mean = float(np.dot(min_grid, weights))
    return min_grid, weights, realized_mean


def compute_minutes_mean_std_error(
    rolling_min_15: float,
    is_b2b: int,
    is_home: int,
    abs_margin_dev: float,
    minutes_model: Dict[str, Any],
    rolling_min_40: Optional[float] = None
) -> float:
    """
    Computes the standard error of the OLS expected minutes projection so
    epistemic uncertainty in projected minutes propagates into total rate uncertainty.
    """
    ols_cov = minutes_model.get('ols_cov')
    if ols_cov is None:
        return 0.45
    cov_arr = np.asarray(ols_cov, dtype=float)
    r_min_40 = float(rolling_min_40) if rolling_min_40 is not None and not np.isnan(rolling_min_40) else float(rolling_min_15)
    if cov_arr.shape[0] == 6:
        min_anchor = 0.65 * float(rolling_min_15) + 0.35 * r_min_40
        min_trend = float(rolling_min_15) - r_min_40
        x_vec = np.array([1.0, min_anchor, min_trend, float(is_b2b), float(is_home), float(abs_margin_dev)])
    else:
        x_vec = np.array([1.0, float(rolling_min_15), float(is_b2b), float(is_home), float(abs_margin_dev)])
    var_m = float(x_vec @ cov_arr @ x_vec)
    return float(np.sqrt(np.clip(var_m, 0.04, 2.25)))


def continuous_minutes_pit(obs_min: float, min_grid: np.ndarray, min_weights: np.ndarray, rng=None) -> float:
    """
    Computes a randomized/de-rounded piecewise-linear CDF evaluation for observed
    minutes on the discrete grid, handling integer-rounded NBA boxscore minutes
    and overtime games without discrete step spikes.
    """
    val = float(obs_min)
    if rng is not None and abs(val - round(val)) < 1e-4:
        val = val + float(rng.uniform(-0.49, 0.49))

    step = float(min_grid[1] - min_grid[0]) if len(min_grid) > 1 else 0.5
    edges = np.concatenate([[min_grid[0] - 0.5 * step], min_grid + 0.5 * step])
    cdf_edges = np.concatenate([[0.0], np.cumsum(min_weights)])
    if val <= edges[0]:
        u_val = float(rng.uniform(0.0, max(1e-4, cdf_edges[1]))) if rng is not None else 0.0
        return float(np.clip(u_val, 0.0, 1.0))
    if val >= edges[-1]:
        u_val = float(rng.uniform(min(0.9999, cdf_edges[-2]), 1.0)) if rng is not None else 1.0
        return float(np.clip(u_val, 0.0, 1.0))
    return float(np.interp(val, edges, cdf_edges))


def inflate_alpha_for_param_uncertainty(
    alpha: float,
    eta_std: float,
    min_mean_rel_std: float = 0.0,
    market_blend_weight: float = 0.0
) -> float:
    """
    Propagates combined epistemic uncertainty (GLM linear predictor variance +
    expected minutes OLS mean variance, discounted by market-blend shrinkage `(1 - w)^2`)
    into the NB2 dispersion parameter `alpha`.
    """
    effective_model_weight = float(np.clip(1.0 - float(market_blend_weight), 0.15, 1.0))
    total_eta_var = (effective_model_weight ** 2) * ((float(eta_std) ** 2) + (float(min_mean_rel_std) ** 2))
    var_mult = float(np.exp(min(total_eta_var, 0.025)) - 1.0)
    return float(np.clip(alpha + var_mult * (1.0 + alpha), 0.005, 0.25))


def compute_dynamic_market_blend_weight(
    base_blend_weight: float,
    over_odds: int,
    under_odds: int,
    eta_std: float = 0.03,
    prior_games_count: float = 50.0,
    z_divergence: float = 0.0,
    has_injury_catalyst: bool = False
) -> float:
    """
    Dynamically adapts the market blend weight to:
      1. Market liquidity / tightness (overround/vig)
      2. Model epistemic precision (eta_std and sample depth)
      3. Bayesian outlier damping: when raw model diverges sharply from the market
         (> 0.85 SD) WITHOUT an explicit teammate injury/usage catalyst, blend weight
         smoothly increases toward the market to protect against unmodeled news.
    """
    overround = compute_market_overround(over_odds, under_odds)
    vig_adjustment = np.clip((0.0476 - overround) * 2.2, -0.10, 0.08)
    uncertainty_ratio = float(np.clip((float(eta_std) - 0.028) * 3.5, -0.06, 0.12))
    sample_penalty = float(np.clip((35.0 - float(prior_games_count)) / 350.0, 0.0, 0.08))
    if cfg.INJURY_FIX_BLEND:
        # Injury news is public and already in the line: no extra trust in the model.
        has_injury_catalyst = False
    if not has_injury_catalyst and float(z_divergence) > 0.85:
        outlier_damping = float(np.clip((float(z_divergence) - 0.85) * 0.10, 0.0, 0.14))
    elif has_injury_catalyst:
        outlier_damping = -0.04
    else:
        outlier_damping = 0.0
    w_dyn = float(base_blend_weight) + vig_adjustment + uncertainty_ratio + sample_penalty + outlier_damping
    # Upper bound raised from 0.78: on real lines the market deserves ~0.9 weight, and
    # the old cap silently overrode that calibration (see propev/calibration.py).
    return float(np.clip(w_dyn, 0.12, 0.98))


def compute_mixture_pmf(
    mu_grid: np.ndarray, min_weights: np.ndarray, alpha: float, max_pts: int = 125
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = 1.0 / alpha
    pts_support = np.arange(0, max_pts + 1)
    mu_col = np.clip(np.asarray(mu_grid, dtype=float)[:, None], 1e-4, None)
    p_col = n / (n + mu_col)

    grid_pmfs = stats.nbinom.pmf(pts_support[None, :], n, p_col)
    mix_pmf = np.dot(min_weights, grid_pmfs)
    mix_pmf /= mix_pmf.sum()
    mix_cdf = np.cumsum(mix_pmf)
    return pts_support, mix_pmf, mix_cdf


def mixture_tail_probs(
    mu_grid: np.ndarray, min_weights: np.ndarray, prop_line: float, alpha: float
) -> Tuple[float, float, float]:
    n = 1.0 / alpha
    mu_arr = np.clip(np.asarray(mu_grid, dtype=float), 1e-4, None)
    p_vec = n / (n + mu_arr)

    prob_over_grid = stats.nbinom.sf(prop_line, n, p_vec)
    if float(prop_line).is_integer():
        prob_push_grid = stats.nbinom.pmf(int(prop_line), n, p_vec)
    else:
        prob_push_grid = np.zeros_like(prob_over_grid)
    prob_under_grid = np.clip(1.0 - prob_over_grid - prob_push_grid, 0.0, 1.0)

    return (
        float(np.dot(min_weights, prob_over_grid)),
        float(np.dot(min_weights, prob_under_grid)),
        float(np.dot(min_weights, prob_push_grid))
    )


def mixture_tail_prob_std_error(
    mu_blended_grid: np.ndarray,
    min_weights: np.ndarray,
    prop_line: float,
    alpha: float,
    eta_std: float,
    min_mean_rel_std: float,
    eff_blend_weight: float
) -> Tuple[float, float]:
    """
    Computes exact central finite-difference standard errors (se_over, se_under)
    across the full 115-point minutes-and-rate mixture under a +/- 1 SD shift in
    effective epistemic log-rate uncertainty.
    """
    sigma_eta_eff = float(np.clip(
        (1.0 - float(eff_blend_weight)) * np.sqrt(float(eta_std) ** 2 + float(min_mean_rel_std) ** 2),
        1e-4, 0.15
    ))
    up_scale = float(np.exp(sigma_eta_eff))
    dn_scale = float(np.exp(-sigma_eta_eff))
    p_o_up, p_u_up, _ = mixture_tail_probs(mu_blended_grid * up_scale, min_weights, prop_line, alpha)
    p_o_dn, p_u_dn, _ = mixture_tail_probs(mu_blended_grid * dn_scale, min_weights, prop_line, alpha)
    se_over = float(np.clip(0.5 * abs(p_o_up - p_o_dn), 0.002, 0.045))
    se_under = float(np.clip(0.5 * abs(p_u_dn - p_u_up), 0.002, 0.045))
    return se_over, se_under


def solve_market_scale_on_mixture(
    mu_base_grid: np.ndarray, min_weights: np.ndarray, prop_line: float, mkt_prob_over: float, alpha: float
) -> float:
    target_p = float(np.clip(mkt_prob_over, 1e-4, 1.0 - 1.0e-4))

    def obj(scale_c):
        p_over, _, p_push = mixture_tail_probs(mu_base_grid * scale_c, min_weights, prop_line, alpha)
        cond_p_over = p_over / max(1e-6, 1.0 - p_push)
        return cond_p_over - target_p

    return float(opt.brentq(obj, 0.02, 8.0, xtol=1e-7))


def distribution_quantile(pts_support: np.ndarray, mix_cdf: np.ndarray, q: float) -> float:
    """
    Continuity-corrected quantile on the half-integer prop-line scale:
    `mix_cdf[k] = P(Y <= k) = P(Y < k + 0.5)`, so bin upper edges sit at `k + 0.5`.
    """
    edges = np.concatenate([[-0.5], pts_support.astype(float) + 0.5])
    cdf_edges = np.concatenate([[0.0], np.clip(mix_cdf, 0.0, 1.0)])
    return float(max(0.0, np.interp(float(np.clip(q, 0.0, 1.0)), cdf_edges, edges)))


def distribution_median(pts_support: np.ndarray, mix_cdf: np.ndarray) -> float:
    return distribution_quantile(pts_support, mix_cdf, 0.50)


def check_data_staleness(
    df_player_sub: pd.DataFrame, df_team_sub: pd.DataFrame, reference_date=None, max_age_days: int = 14
) -> Tuple[bool, int, int, str, str]:
    p_last = pd.Timestamp(df_player_sub['GAME_DATE'].max()).tz_localize(None)
    t_last = pd.Timestamp(df_team_sub['GAME_DATE'].max()).tz_localize(None)
    if reference_date is None:
        p_age = 0
        t_age = 0
        is_stale = False
    else:
        ref = pd.Timestamp(reference_date).tz_localize(None)
        p_age = int((ref - p_last).days)
        t_age = int((ref - t_last).days)
        is_stale = (p_age > max_age_days) or (t_age > max_age_days) or (p_age < 0) or (t_age < 0)
    return is_stale, p_age, t_age, str(p_last.date()), str(t_last.date())


def test_market_blend_self_consistency() -> None:
    min_grid = np.linspace(1.0, 58.0, 115)
    weights = stats.norm.pdf(min_grid, loc=34.0, scale=4.0)
    weights /= weights.sum()
    mu_base = 0.82 * min_grid
    alpha = 0.045

    for line, odds_o, odds_u in [(27.5, -115, -105), (28.0, -110, -110), (28.0, -130, +110), (24.5, +105, -125)]:
        mkt_p_o, mkt_p_u = devig_market(odds_o, odds_u)
        c_mkt = solve_market_scale_on_mixture(mu_base, weights, line, mkt_p_o, alpha)
        p_over_w1, p_under_w1, p_push_w1 = mixture_tail_probs(mu_base * c_mkt, weights, line, alpha)
        cond_over = p_over_w1 / (1.0 - p_push_w1)
        cond_under = p_under_w1 / (1.0 - p_push_w1)
        assert abs(cond_over - mkt_p_o) < 1e-5, (
            f"Self-consistency failed at line={line}: got {cond_over:.6f}, expected {mkt_p_o:.6f}"
        )
        assert abs(cond_under - mkt_p_u) < 1e-5, (
            f"Under symmetry failed at line={line}: got {cond_under:.6f}, expected {mkt_p_u:.6f}"
        )

    c_fair = solve_market_scale_on_mixture(mu_base, weights, 27.5, 0.50, alpha)
    pts_sup, _, fair_cdf = compute_mixture_pmf(mu_base * c_fair, weights, alpha)
    med_27_5 = distribution_median(pts_sup, fair_cdf)
    assert abs(med_27_5 - 27.5) < 1e-4, f"Continuity-corrected median failed: got {med_27_5:.4f}, expected 27.5000"
    print("Unit Test Passed: market_blend_weight=1.0 reproduces conditional market P(Over)/P(Under) & exact half-point median.")
