"""Feature merge, negative-binomial GLM, minutes model and training."""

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

from .config import DEFAULT_PLAYER_ARCHETYPES, HAS_STATSMODELS, smf
from .players import get_player_name_by_id, normalize_pid_series, normalize_pid_str


# %% [Cell 3] Leak-Free Merge, Role-Aware Empirical Minutes Model, GLM & Exact Parameter Uncertainty
class FallbackNBModel:
    def __init__(self, feature_cols, season_levels, player_levels, l2_reg=1.5):
        self.feature_cols = feature_cols
        self.season_levels = season_levels
        self.player_levels = player_levels
        self.l2_reg = float(l2_reg)
        self.params = pd.Series(dtype=float)
        self.cov_matrix = None
        self.design_names = []
        self.mle_retvals = {'converged': False}
        self._eb_player_var = {}

    def _build_design(self, df):
        n_rows = len(df)
        cols = [np.ones(n_rows)]
        names = ['Intercept']
        for c in self.feature_cols:
            cols.append(df[c].values.astype(float))
            names.append(c)
        for s in self.season_levels[1:]:
            cols.append((df['SEASON'].astype(str) == s).values.astype(float))
            names.append(f"C(SEASON)[T.{s}]")
        pid_col = normalize_pid_series(df['PLAYER_ID']).values
        for p in self.player_levels[1:]:
            cols.append((pid_col == p).astype(float))
            names.append(f"C(PLAYER_ID)[T.{p}]")
        return np.column_stack(cols), names

    def fit(self, df, offset):
        X, names = self._build_design(df)
        y = df['PTS'].values.astype(float)
        off = np.asarray(offset, dtype=float)
        k = X.shape[1]

        reg_vec = np.full(k, self.l2_reg, dtype=float)
        reg_vec[0] = 1e-4
        for idx_name, col_name in enumerate(names):
            if col_name.startswith("C(PLAYER_ID)"):
                reg_vec[idx_name] = 1e-4

        y_init = np.log(np.clip(y, 1.0, None)) - off
        beta_init, _, _, _ = np.linalg.lstsq(X, y_init, rcond=None)
        theta_init = np.concatenate([beta_init, [np.log(0.045)]])

        def nll_and_grad(theta):
            beta = theta[:-1]
            log_alpha = np.clip(theta[-1], np.log(1e-4), np.log(2.0))
            alpha = np.exp(log_alpha)
            r = 1.0 / alpha
            eta = np.clip(X @ beta + off, -5.0, 6.0)
            mu = np.exp(eta)

            ll = (
                sp.gammaln(y + r) - sp.gammaln(r) - sp.gammaln(y + 1.0)
                + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu))
            )
            pen = 0.5 * float(np.sum(reg_vec * (beta ** 2)))
            resid_weight = r * (y - mu) / (r + mu)
            grad_beta = -(X.T @ resid_weight) + (reg_vec * beta)

            d_ll_dr = sp.digamma(y + r) - sp.digamma(r) + np.log(r / (r + mu)) + 1.0 - ((r + y) / (r + mu))
            grad_log_alpha = -np.sum(d_ll_dr * (-r))
            return -float(np.sum(ll)) + pen, np.concatenate([grad_beta, [grad_log_alpha]])

        res = opt.minimize(nll_and_grad, theta_init, jac=True, method='L-BFGS-B', options={'maxiter': 350})
        beta_hat = res.x[:-1]
        alpha_hat = float(np.exp(np.clip(res.x[-1], np.log(1e-4), np.log(2.0))))
        r_hat = 1.0 / alpha_hat

        mu_hat = np.exp(np.clip(X @ beta_hat + off, -5.0, 6.0))
        w_diag = (mu_hat * r_hat) / (r_hat + mu_hat)
        xtwx = (X.T * w_diag) @ X + np.diag(reg_vec)
        self.cov_matrix = np.linalg.inv(xtwx)
        self.design_names = names

        param_dict = {name: float(val) for name, val in zip(names, beta_hat)}
        param_dict['alpha'] = alpha_hat
        self.params = pd.Series(param_dict)
        self.mle_retvals = {'converged': bool(res.success)}
        return self

    def cov_params(self):
        return pd.DataFrame(self.cov_matrix, index=self.design_names, columns=self.design_names)

    def predict(self, df, offset=None):
        X, _ = self._build_design(df)
        beta = self.params[self.design_names].values
        eta = X @ beta
        if offset is not None:
            eta = eta + np.asarray(offset, dtype=float)
        return pd.Series(np.exp(eta), index=df.index)


def fit_nb_glm(formula, df, offset):
    df_fit = df.copy()
    df_fit['PLAYER_ID'] = normalize_pid_series(df_fit['PLAYER_ID'])
    df_fit['SEASON'] = df_fit['SEASON'].astype(str)

    candidate_cols = [
        'LOG_BASE_PPM_SCALED', 'PACE_SCALED', 'DEF_SCALED',
        'FORM_PPM_SCALED', 'FORM_USAGE_SCALED', 'MARGIN_SCALED',
        'ABS_MARGIN_SCALED', 'ZONE_MATCHUP_SCALED', 'LOG_MIN_DEV',
        'HOME_GAME', 'IS_B2B', 'IS_WELL_RESTED'
    ]
    feature_cols = [c for c in candidate_cols if c in formula and c in df_fit.columns]
    season_levels = sorted(df_fit['SEASON'].unique()) if 'C(SEASON)' in formula else [str(df_fit['SEASON'].iloc[0])]
    player_levels = sorted(df_fit['PLAYER_ID'].unique())

    if HAS_STATSMODELS:
        sm_model = smf.negativebinomial(formula=formula, data=df_fit, offset=offset).fit(disp=0, maxiter=250)
        return sm_model
    return FallbackNBModel(feature_cols, season_levels, player_levels).fit(df_fit, offset)


def _stabilize_cov_submatrix(raw_cov: np.ndarray, max_eig: float = 0.0004) -> np.ndarray:
    """
    Replaces NaN/Inf entries and clips eigenvalues of a parameter covariance
    submatrix so rank-deficient or zero-variance indicators cannot cause singular
    covariance explosions during inference.
    """
    mat = np.nan_to_num(np.asarray(raw_cov, dtype=float), nan=0.0, posinf=max_eig, neginf=0.0)
    mat = 0.5 * (mat + mat.T)
    try:
        eigvals, eigvecs = np.linalg.eigh(mat)
        eigvals_clipped = np.clip(eigvals, 1e-7, max_eig)
        return (eigvecs * eigvals_clipped) @ eigvecs.T
    except Exception:
        return np.diag(np.clip(np.diag(mat), 1e-7, max_eig))


def compute_linear_predictor_std_vec(model, df_rows: pd.DataFrame) -> np.ndarray:
    """
    Computes linear predictor standard error across rows while using empirical Bayes
    posterior fixed-effect variances (`model._eb_player_var`) and spectral covariance
    stabilization so uncertainty is reference-player invariant.
    """
    try:
        cov_df = model.cov_params()
        eb_var_map = getattr(model, '_eb_player_var', None)
        pid_str = normalize_pid_series(df_rows['PLAYER_ID']).values
        season_str = df_rows['SEASON'].astype(str).values if 'SEASON' in df_rows.columns else None

        if eb_var_map:
            non_player_names = [
                c for c in cov_df.index
                if c != 'alpha' and not c.startswith('C(PLAYER_ID)')
            ]
            cov_sub = _stabilize_cov_submatrix(cov_df.loc[non_player_names, non_player_names].values)
            X_sub = np.zeros((len(df_rows), len(non_player_names)), dtype=float)
            for j, name in enumerate(non_player_names):
                if name == 'Intercept':
                    X_sub[:, j] = 1.0
                elif name in df_rows.columns:
                    X_sub[:, j] = df_rows[name].values.astype(float)
                elif name.startswith('C(SEASON)[T.') and season_str is not None:
                    lvl = name[len('C(SEASON)[T.'):-1]
                    X_sub[:, j] = (season_str == lvl).astype(float)
            var_covar = np.einsum('ij,jk,ik->i', X_sub, cov_sub, X_sub)
            var_player = np.array([float(eb_var_map.get(p, 0.0015)) for p in pid_str], dtype=float)
            return np.sqrt(np.clip(var_covar + var_player, 1e-5, 0.025))

        beta_names = [c for c in cov_df.index if c != 'alpha']
        cov_sub = _stabilize_cov_submatrix(cov_df.loc[beta_names, beta_names].values)
        n_rows = len(df_rows)
        X = np.zeros((n_rows, len(beta_names)), dtype=float)

        for j, name in enumerate(beta_names):
            if name == 'Intercept':
                X[:, j] = 1.0
            elif name in df_rows.columns:
                X[:, j] = df_rows[name].values.astype(float)
            elif name.startswith('C(SEASON)[T.') and season_str is not None:
                lvl = name[len('C(SEASON)[T.'):-1]
                X[:, j] = (season_str == lvl).astype(float)
            elif name.startswith('C(PLAYER_ID)[T.'):
                lvl = normalize_pid_str(name[len('C(PLAYER_ID)[T.'):-1])
                X[:, j] = (pid_str == lvl).astype(float)

        var_eta = np.einsum('ij,jk,ik->i', X, cov_sub, X)
        return np.sqrt(np.clip(var_eta, 1e-5, 0.025))
    except Exception:
        return np.full(len(df_rows), 0.03, dtype=float)


def compute_linear_predictor_std(model, df_row: pd.DataFrame, weights: Optional[np.ndarray] = None) -> float:
    if len(df_row) == 1:
        return float(compute_linear_predictor_std_vec(model, df_row)[0])
    rep_row = df_row.iloc[[0]].copy()
    if 'LOG_MIN_DEV' in rep_row.columns:
        if weights is not None and len(weights) == len(df_row):
            rep_row['LOG_MIN_DEV'] = float(np.dot(df_row['LOG_MIN_DEV'].values.astype(float), weights))
        else:
            rep_row['LOG_MIN_DEV'] = 0.0
    return float(compute_linear_predictor_std_vec(model, rep_row)[0])


def merge_player_and_team_features(df_players: pd.DataFrame, df_teams: pd.DataFrame) -> pd.DataFrame:
    p_df = df_players.sort_values('GAME_DATE').copy()
    p_df['PLAYER_ID'] = normalize_pid_series(p_df['PLAYER_ID'])
    p_df['SEASON'] = p_df['SEASON'].astype(str)

    t_base = df_teams.sort_values('GAME_DATE').copy()
    t_base['SEASON'] = t_base['SEASON'].astype(str)
    for z_col in ['OPP_FTA_RATE_REL', 'OPP_RIM_DEF_MULT', 'OPP_MID_DEF_MULT', 'OPP_THREE_DEF_MULT', 'OPP_PULLUP3_DEF_MULT', 'OPP_CS3_DEF_MULT']:
        if z_col not in t_base.columns:
            t_base[z_col] = 1.0

    t_opp = t_base.rename(columns={
        'TEAM_ABBREVIATION': 'OPPONENT',
        'ROLLING_PACE': 'OPP_ROLLING_PACE',
        'ROLLING_DEF': 'OPP_ROLLING_DEF',
        'ROLLING_NET': 'OPP_ROLLING_NET',
    })
    opp_cols = [
        'GAME_DATE', 'OPPONENT', 'OPP_ROLLING_PACE', 'OPP_ROLLING_DEF', 'OPP_ROLLING_NET',
        'OPP_FTA_RATE_REL', 'OPP_RIM_DEF_MULT', 'OPP_MID_DEF_MULT', 'OPP_THREE_DEF_MULT',
        'OPP_PULLUP3_DEF_MULT', 'OPP_CS3_DEF_MULT'
    ]
    df_merged = pd.merge_asof(
        p_df,
        t_opp[opp_cols],
        by='OPPONENT',
        on='GAME_DATE',
        direction='backward',
        allow_exact_matches=False
    )

    t_own = t_base.rename(columns={
        'ROLLING_PACE': 'OWN_ROLLING_PACE',
        'ROLLING_NET': 'OWN_ROLLING_NET'
    })
    df_merged = pd.merge_asof(
        df_merged.sort_values('GAME_DATE'),
        t_own[['GAME_DATE', 'TEAM_ABBREVIATION', 'OWN_ROLLING_PACE', 'OWN_ROLLING_NET']],
        by='TEAM_ABBREVIATION',
        on='GAME_DATE',
        direction='backward',
        allow_exact_matches=False
    ).sort_values(['PLAYER_ID', 'GAME_DATE']).reset_index(drop=True)

    df_merged['GAME_PACE_PROXY'] = 0.5 * (df_merged['OWN_ROLLING_PACE'] + df_merged['OPP_ROLLING_PACE'])
    df_merged['EXPECTED_MARGIN'] = (
        (df_merged['OWN_ROLLING_NET'] - df_merged['OPP_ROLLING_NET'])
        + np.where(df_merged['HOME_GAME'] == 1, 2.5, -2.5)
    ).clip(lower=-18.0, upper=18.0)
    df_merged['ABS_MARGIN_PROXY'] = df_merged['EXPECTED_MARGIN'].abs()

    df_merged['ROLLING_ABS_MARGIN_15'] = (
        df_merged.groupby('PLAYER_ID')['ABS_MARGIN_PROXY']
        .transform(lambda x: x.shift(1).rolling(15, min_periods=3).mean())
        .fillna(df_merged['ABS_MARGIN_PROXY'])
    )
    df_merged['ABS_MARGIN_DEV'] = df_merged['ABS_MARGIN_PROXY'] - df_merged['ROLLING_ABS_MARGIN_15']

    # Compute 4-Zone Tracking Matchup Scalar for every player-game row
    pid_ints = pd.to_numeric(df_merged['PLAYER_ID'], errors='coerce').fillna(-1).astype(int)
    rim_s = pid_ints.map(lambda p: DEFAULT_PLAYER_ARCHETYPES.get(p, {}).get('rim_share', 0.35)).values
    mid_s = pid_ints.map(lambda p: DEFAULT_PLAYER_ARCHETYPES.get(p, {}).get('mid_share', 0.28)).values
    pu3_s = pid_ints.map(lambda p: DEFAULT_PLAYER_ARCHETYPES.get(p, {}).get('pullup_three_share', 0.18)).values
    cs3_s = pid_ints.map(lambda p: DEFAULT_PLAYER_ARCHETYPES.get(p, {}).get('catch_shoot_three_share', 0.19)).values
    norm_s = np.clip(rim_s + mid_s + pu3_s + cs3_s, 1e-6, None)

    zone_scalar_vec = (
        (rim_s / norm_s) * df_merged['OPP_RIM_DEF_MULT'].fillna(1.0).values
        + (mid_s / norm_s) * df_merged['OPP_MID_DEF_MULT'].fillna(1.0).values
        + (pu3_s / norm_s) * df_merged['OPP_PULLUP3_DEF_MULT'].fillna(1.0).values
        + (cs3_s / norm_s) * df_merged['OPP_CS3_DEF_MULT'].fillna(1.0).values
    )
    df_merged['ZONE_MATCHUP_SCALAR'] = np.clip(zone_scalar_vec, 0.88, 1.15)
    df_merged['LOG_ZONE_MATCHUP'] = np.log(df_merged['ZONE_MATCHUP_SCALAR'])

    return df_merged


def compute_scaler_params(df: pd.DataFrame) -> Dict[str, Tuple[float, float]]:
    cols = [
        'LOG_BASE_PPM', 'GAME_PACE_PROXY', 'OPP_ROLLING_DEF',
        'REL_FORM_PPM', 'REL_FORM_USAGE', 'EXPECTED_MARGIN',
        'ABS_MARGIN_PROXY', 'LOG_ZONE_MATCHUP'
    ]
    params = {}
    for c in cols:
        if c in df.columns:
            mean_val = float(df[c].mean())
            std_val = float(df[c].std())
            params[c] = (mean_val, std_val if std_val > 1e-8 else 1.0)
        else:
            params[c] = (0.0, 1.0)
    return params


def apply_scaling(df: pd.DataFrame, scaler_params: Dict[str, Tuple[float, float]]) -> pd.DataFrame:
    df = df.copy()
    mapping = {
        'LOG_BASE_PPM_SCALED': 'LOG_BASE_PPM',
        'PACE_SCALED': 'GAME_PACE_PROXY',
        'DEF_SCALED': 'OPP_ROLLING_DEF',
        'FORM_PPM_SCALED': 'REL_FORM_PPM',
        'FORM_USAGE_SCALED': 'REL_FORM_USAGE',
        'MARGIN_SCALED': 'EXPECTED_MARGIN',
        'ABS_MARGIN_SCALED': 'ABS_MARGIN_PROXY',
        'ZONE_MATCHUP_SCALED': 'LOG_ZONE_MATCHUP',
    }
    for scaled_col, raw_col in mapping.items():
        if raw_col in df.columns and raw_col in scaler_params:
            mean_val, std_val = scaler_params[raw_col]
            df[scaled_col] = (df[raw_col] - mean_val) / std_val
        else:
            df[scaled_col] = 0.0
    return df


def _build_raw_minutes_mixture_weights(
    min_grid: np.ndarray,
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
) -> Tuple[np.ndarray, float]:
    """
    Constructs a 4-regime minutes distribution (early exit/injury, blowout/garbage-time,
    regulation, overtime) with role-aware blowout sensitivity: high-minute starters sit
    early in blowouts whereas lower-minute rotation/6th-man players retain or gain
    garbage-time floor.
    """
    ols_p = minutes_model['ols_params']
    mean_foul_drag = float(minutes_model.get('mean_foul_drag', 0.0))
    r_min_40 = float(rolling_min_40) if rolling_min_40 is not None and not np.isnan(rolling_min_40) else float(rolling_min_15)
    min_anchor = 0.65 * float(rolling_min_15) + 0.35 * r_min_40
    min_trend = float(rolling_min_15) - r_min_40

    starter_exposure = float(np.clip((min_anchor - 22.0) / 11.0, 0.15, 1.15))

    target_mean = (
        ols_p.get('Intercept', 0.0)
        + ols_p.get('ROLLING_MIN_ANCHOR', ols_p.get('ROLLING_MIN_15', 1.0)) * min_anchor
        + ols_p.get('MIN_TREND_15_40', 0.0) * min_trend
        + ols_p.get('IS_B2B', -0.95) * is_b2b
        + ols_p.get('HOME_GAME', 0.0) * is_home
        + ols_p.get('ABS_MARGIN_DEV', 0.0) * abs_margin_dev * starter_exposure
        - (float(foul_trouble_drag) - mean_foul_drag)
        + float(teammate_min_bonus)
    )
    target_mean = float(np.clip(target_mean, 6.0, 42.5))

    foul_early_bump = max(0.0, (float(foul_risk_factor) - 1.25) * 0.015)
    w_early = float(np.clip(minutes_model['base_p_early'] + foul_early_bump, 0.005, 0.12))
    dog_excess = max(0.0, -float(expected_margin) - 7.5) * 0.0025 * starter_exposure
    w_blowout = float(np.clip(
        minutes_model['base_p_blowout'] + minutes_model['blowout_slope'] * abs_margin_dev * starter_exposure + dog_excess,
        0.04, 0.35
    ))
    w_ot = float(np.clip(
        minutes_model['base_p_ot'] * np.exp(-0.04 * max(0.0, abs_margin_dev)),
        0.01, 0.12
    ))

    non_reg_sum = w_early + w_blowout + w_ot
    if non_reg_sum > 0.80:
        scale_nr = 0.80 / non_reg_sum
        w_early *= scale_nr
        w_blowout *= scale_nr
        w_ot *= scale_nr
        non_reg_sum = 0.80
    w_reg = 1.0 - non_reg_sum

    early_loc = minutes_model['early_loc_mins']
    early_sd = minutes_model['early_sd_mins']
    blowout_loc = max(10.0, target_mean + rolling_min_std_15 * minutes_model['z_shift_blowout'] * starter_exposure)
    ot_loc = min(52.0, target_mean + rolling_min_std_15 * minutes_model['z_shift_ot'])

    approx_reg_loc = (
        target_mean - w_early * early_loc - w_blowout * blowout_loc - w_ot * ot_loc
    ) / w_reg
    between_var_mins = (
        w_early * ((early_loc - target_mean) ** 2)
        + w_blowout * ((blowout_loc - target_mean) ** 2)
        + w_reg * ((approx_reg_loc - target_mean) ** 2)
        + w_ot * ((ot_loc - target_mean) ** 2)
    )
    target_var_mins = (rolling_min_std_15 ** 2) * 1.02
    rem_var = max((0.40 * rolling_min_std_15) ** 2, target_var_mins - 0.65 * between_var_mins)
    comp_sd = float(np.clip(np.sqrt(rem_var), 1.0, rolling_min_std_15 * 0.85))

    p_early = stats.norm.pdf(min_grid, loc=early_loc, scale=early_sd)
    p_early /= p_early.sum()
    p_blow = stats.norm.pdf(min_grid, loc=blowout_loc, scale=comp_sd)
    p_blow /= p_blow.sum()
    p_ot = stats.norm.pdf(min_grid, loc=ot_loc, scale=comp_sd)
    p_ot /= p_ot.sum()

    non_reg_mean = (
        w_early * float(np.dot(min_grid, p_early))
        + w_blowout * float(np.dot(min_grid, p_blow))
        + w_ot * float(np.dot(min_grid, p_ot))
    )
    desired_reg_mean = float(np.clip((target_mean - non_reg_mean) / w_reg, 8.0, 46.0))

    reg_loc = desired_reg_mean
    for _ in range(2):
        pdf = stats.norm.pdf(min_grid, loc=reg_loc, scale=comp_sd)
        pdf_sum = pdf.sum()
        if pdf_sum <= 1e-12:
            break
        pdf_norm = pdf / pdf_sum
        cur_m = float(np.dot(min_grid, pdf_norm))
        reg_loc = float(np.clip(reg_loc - (cur_m - desired_reg_mean), 1.0, 56.0))

    p_reg = stats.norm.pdf(min_grid, loc=reg_loc, scale=comp_sd)
    p_reg /= p_reg.sum()

    weights = (w_early * p_early) + (w_blowout * p_blow) + (w_reg * p_reg) + (w_ot * p_ot)
    weights /= weights.sum()
    return weights, target_mean


def fit_empirical_minutes_model(df_train: pd.DataFrame) -> Dict[str, Any]:
    r_min_15 = df_train['ROLLING_MIN_15'].values.astype(float)
    r_min_40 = (
        df_train['ROLLING_MIN_40'].fillna(df_train['ROLLING_MIN_15']).values.astype(float)
        if 'ROLLING_MIN_40' in df_train.columns else r_min_15
    )
    min_anchor = 0.65 * r_min_15 + 0.35 * r_min_40
    min_trend = r_min_15 - r_min_40

    X_ols = np.column_stack([
        np.ones(len(df_train)),
        min_anchor,
        min_trend,
        df_train['IS_B2B'].values,
        df_train['HOME_GAME'].values,
        df_train['ABS_MARGIN_DEV'].values,
    ])
    y_ols = df_train['MINUTES'].values
    ridge_pen = np.diag([1e-2, 1e-2, 25.0, 150.0, 10.0, 10.0])
    beta_ols = np.linalg.solve(X_ols.T @ X_ols + ridge_pen, X_ols.T @ y_ols)
    b2b_slope = float(beta_ols[3]) if float(df_train['IS_B2B'].std()) > 1e-4 else -0.95
    ols_params = {
        'Intercept': float(beta_ols[0]),
        'ROLLING_MIN_ANCHOR': float(beta_ols[1]),
        'ROLLING_MIN_15': float(beta_ols[1]),
        'MIN_TREND_15_40': float(np.clip(beta_ols[2], -0.20, 0.35)),
        'IS_B2B': b2b_slope,
        'HOME_GAME': float(beta_ols[4]),
        'ABS_MARGIN_DEV': float(beta_ols[5]),
    }

    fitted_mins = np.clip(X_ols @ beta_ols, 6.0, 42.0)
    residuals = y_ols - fitted_mins
    dof = max(1, len(y_ols) - X_ols.shape[1])
    sigma2_ols = float(np.sum(residuals ** 2) / dof)
    ols_cov = sigma2_ols * np.linalg.inv(X_ols.T @ X_ols + ridge_pen)

    player_std = df_train['ROLLING_MIN_STD_15'].clip(lower=1.5).values
    z_res = residuals / player_std

    is_early_exit = (y_ols < 0.38 * fitted_mins) | (z_res < -2.8)
    is_blowout = (~is_early_exit) & (z_res < -1.05)
    is_ot = (~is_early_exit) & (z_res > 1.40)

    base_p_early = float(is_early_exit.mean())
    base_p_blowout = float(is_blowout.mean())
    base_p_ot = float(is_ot.mean())

    margin_var = float(df_train['ABS_MARGIN_DEV'].var())
    blowout_slope = (
        float(np.cov(is_blowout.astype(float), df_train['ABS_MARGIN_DEV'])[0, 1] / margin_var)
        if margin_var > 1e-4 else 0.0
    )

    early_loc_mins = float(y_ols[is_early_exit].mean()) if is_early_exit.sum() >= 3 else 7.0
    early_sd_mins = float(y_ols[is_early_exit].std()) if is_early_exit.sum() >= 3 else 3.0

    z_shift_blowout = float(z_res[is_blowout].mean()) if is_blowout.sum() >= 5 else -1.35
    z_shift_ot = float(z_res[is_ot].mean()) if is_ot.sum() >= 5 else 1.60

    non_early_z_var = float(np.var(z_res[~is_early_exit])) if (~is_early_exit).sum() >= 10 else 0.85
    w_non_early = max(1e-6, 1.0 - base_p_early)
    p_b_cond = base_p_blowout / w_non_early
    p_o_cond = base_p_ot / w_non_early
    p_r_cond = (1.0 - base_p_early - base_p_blowout - base_p_ot) / w_non_early

    z_shift_reg_cond = -(p_b_cond * z_shift_blowout + p_o_cond * z_shift_ot) / max(1e-6, p_r_cond)
    between_non_early_var = (
        p_b_cond * (z_shift_blowout ** 2) + p_r_cond * (z_shift_reg_cond ** 2) + p_o_cond * (z_shift_ot ** 2)
    )
    within_z_sd = float(np.sqrt(np.clip(non_early_z_var - between_non_early_var, 0.25, 0.75)))

    pf_arr = df_train['ROLLING_PF_PER_36'].values if 'ROLLING_PF_PER_36' in df_train.columns else np.full(len(df_train), 2.6)
    fta_arr = df_train['OPP_FTA_RATE_REL'].values if 'OPP_FTA_RATE_REL' in df_train.columns else np.full(len(df_train), 1.0)
    foul_rf_vec = (pf_arr.astype(float) / 3.0) * fta_arr.astype(float)
    foul_dr_vec = np.where(foul_rf_vec > 1.25, np.clip((foul_rf_vec - 1.25) * 2.5, 0.0, 4.5), 0.0)
    mean_foul_drag = float(np.mean(foul_dr_vec)) if len(foul_dr_vec) > 0 else 0.0

    base_model = {
        'ols_params': ols_params,
        'ols_cov': ols_cov,
        'base_p_early': base_p_early,
        'base_p_blowout': base_p_blowout,
        'base_p_ot': base_p_ot,
        'blowout_slope': blowout_slope,
        'early_loc_mins': early_loc_mins,
        'early_sd_mins': early_sd_mins,
        'z_shift_blowout': z_shift_blowout,
        'z_shift_ot': z_shift_ot,
        'within_z_sd': within_z_sd,
        'mean_foul_drag': mean_foul_drag,
        'pit_cal_x': None,
        'pit_cal_y': None,
        'train_raw_pits': [],
    }

    min_grid = np.linspace(1.0, 58.0, 115)
    step = float(min_grid[1] - min_grid[0])
    edges = np.concatenate([[min_grid[0] - 0.5 * step], min_grid + 0.5 * step])
    cal_rng = np.random.default_rng(101)
    raw_pits = []

    r_std_arr = df_train['ROLLING_MIN_STD_15'].values
    b2b_arr = df_train['IS_B2B'].values
    home_arr = df_train['HOME_GAME'].values
    mdev_arr = df_train['ABS_MARGIN_DEV'].values
    exp_m_arr = df_train['EXPECTED_MARGIN'].values if 'EXPECTED_MARGIN' in df_train.columns else np.zeros(len(df_train))

    for i in range(len(df_train)):
        obs_m = float(y_ols[i])
        if abs(obs_m - round(obs_m)) < 1e-4:
            obs_m = obs_m + float(cal_rng.uniform(-0.49, 0.49))

        w_i, _ = _build_raw_minutes_mixture_weights(
            min_grid,
            float(r_min_15[i]),
            float(r_std_arr[i]),
            int(b2b_arr[i]),
            int(home_arr[i]),
            float(mdev_arr[i]),
            base_model,
            foul_trouble_drag=float(foul_dr_vec[i]),
            foul_risk_factor=float(foul_rf_vec[i]),
            rolling_min_40=float(r_min_40[i]),
            expected_margin=float(exp_m_arr[i])
        )
        cdf_edges = np.concatenate([[0.0], np.cumsum(w_i)])
        raw_pits.append(float(np.interp(np.clip(obs_m, edges[0], edges[-1]), edges, cdf_edges)))

    if len(raw_pits) >= 30:
        quant_grid = np.linspace(0.0, 1.0, 101)
        emp_quantiles = 0.78 * np.quantile(raw_pits, quant_grid) + 0.22 * quant_grid
        emp_quantiles[0] = 0.0
        emp_quantiles[-1] = 1.0
        emp_quantiles = np.maximum.accumulate(emp_quantiles + np.linspace(0.0, 1e-5, len(quant_grid)))
        emp_quantiles /= emp_quantiles[-1]
        base_model['pit_cal_x'] = emp_quantiles
        base_model['pit_cal_y'] = quant_grid
        base_model['train_raw_pits'] = list(raw_pits[-400:])

    return base_model


def estimate_player_alphas(df_fit: pd.DataFrame, model, prior_strength: float = 15.0) -> Dict[str, float]:
    """
    Estimates player-specific NB2 dispersion parameters shrunk toward an
    archetype-informed prior (`alpha_prior_i`) that accounts for 3PT perimeter
    volatility vs. FTA/interior scoring stability.
    """
    global_alpha = float(model.params['alpha'])
    df_temp = df_fit.copy()
    df_temp['PLAYER_ID'] = normalize_pid_series(df_temp['PLAYER_ID'])
    offset_col = df_temp['GLM_OFFSET'] if 'GLM_OFFSET' in df_temp.columns else df_temp['LOG_MINUTES']
    df_temp['MU_HAT'] = model.predict(df_temp, offset=offset_col)

    player_alphas = {}

    for pid, group in df_temp.groupby('PLAYER_ID'):
        pid_clean = normalize_pid_str(pid)
        pid_int = int(pid_clean) if pid_clean.isdigit() else -1
        arch = DEFAULT_PLAYER_ARCHETYPES.get(pid_int, {'rim_share': 0.35, 'mid_share': 0.28, 'three_share': 0.37})
        fta_ratio = float(group['FTA_TO_FGA'].mean()) if 'FTA_TO_FGA' in group.columns else 0.28
        arch_mult = float(np.clip(1.0 + 0.30 * (arch['three_share'] - 0.36) - 0.25 * (fta_ratio - 0.28), 0.78, 1.28))
        log_prior_i = np.log(max(global_alpha * arch_mult, 1e-4))

        y = group['PTS'].values.astype(int)
        mu = np.clip(group['MU_HAT'].values.astype(float), 0.5, None)

        def neg_penalized_ll(log_alpha):
            alpha_val = np.exp(log_alpha)
            n_val = 1.0 / alpha_val
            p_val = n_val / (n_val + mu)
            ll = np.sum(stats.nbinom.logpmf(y, n_val, p_val))
            penalty = -0.5 * prior_strength * ((log_alpha - log_prior_i) ** 2)
            return -(ll + penalty)

        res = opt.minimize_scalar(
            neg_penalized_ll,
            bounds=(np.log(0.005), np.log(0.25)),
            method='bounded'
        )
        raw_a = float(np.exp(res.x)) if res.success else float(np.exp(log_prior_i))
        player_alphas[pid_clean] = float(np.clip(0.88 * raw_a, 0.005, 0.25))

    return player_alphas


def _set_model_param_dict(model, updates_dict: Dict[str, float]) -> None:
    """
    Safely updates parameters on both statsmodels NegativeBinomialResultsWrapper
    (including clearing/updating any cached `_cache['params']`) and FallbackNBModel.
    """
    new_params = model.params.copy()
    for k, v in updates_dict.items():
        if k in new_params.index:
            new_params.loc[k] = float(v)
    if hasattr(model, '_results') and hasattr(model._results, 'params'):
        if isinstance(model._results.params, pd.Series):
            model._results.params = new_params.copy()
        else:
            model._results.params = new_params.values.copy()
        if hasattr(model._results, '_cache') and isinstance(model._results._cache, dict):
            model._results._cache['params'] = model._results.params
    if hasattr(model, '_cache') and isinstance(model._cache, dict):
        model._cache['params'] = new_params.copy()
    if not hasattr(model, '_results'):
        model.params = new_params


def apply_empirical_bayes_player_shrinkage(
    df_fit: pd.DataFrame, model, prior_variance: float = 0.0015
) -> Dict[str, float]:
    """
    Centers treatment-coded C(PLAYER_ID) parameters around the precision-weighted
    grand mean, shrinks residual player fixed effects toward 0 using exact NB2
    Fisher information, and applies Empirical Bayes t-statistic precision shrinkage
    to GLM covariate slopes.
    """
    alpha = float(model.params.get('alpha', 0.045))
    df_temp = df_fit.copy()
    df_temp['PLAYER_ID'] = normalize_pid_series(df_temp['PLAYER_ID'])
    offset_col = df_temp['GLM_OFFSET'] if 'GLM_OFFSET' in df_temp.columns else df_temp['LOG_MINUTES']
    mu_hat = np.clip(np.asarray(model.predict(df_temp, offset=offset_col), dtype=float), 0.5, None)
    df_temp['FISHER_INFO'] = mu_hat / (1.0 + alpha * mu_hat)

    info_by_pid = df_temp.groupby('PLAYER_ID')['FISHER_INFO'].sum().to_dict()
    all_pids = sorted(df_temp['PLAYER_ID'].unique())
    if not all_pids:
        return {}

    ref_pid = all_pids[0]
    raw_effects = {ref_pid: 0.0}
    for pid in all_pids[1:]:
        key = f"C(PLAYER_ID)[T.{pid}]"
        raw_effects[pid] = float(model.params.get(key, 0.0))

    total_info = sum(info_by_pid.get(p, 1.0) for p in all_pids)
    grand_mean = sum(info_by_pid.get(p, 1.0) * raw_effects[p] for p in all_pids) / max(1e-6, total_info)

    shrunk_centered = {}
    eb_player_var = {}
    prior_prec = 1.0 / max(1e-6, prior_variance)
    for pid in all_pids:
        info_i = float(info_by_pid.get(pid, 1.0))
        obs_var_i = 1.0 / max(1e-4, info_i)
        weight_i = prior_variance / (prior_variance + obs_var_i)
        shrunk_centered[pid] = weight_i * (raw_effects[pid] - grand_mean)
        eb_player_var[pid] = 1.0 / (info_i + prior_prec)

    new_ref = shrunk_centered[ref_pid]
    updates = {}
    if 'Intercept' in model.params.index:
        updates['Intercept'] = float(model.params['Intercept']) + grand_mean + new_ref
    for pid in all_pids[1:]:
        key = f"C(PLAYER_ID)[T.{pid}]"
        if key in model.params.index:
            updates[key] = float(shrunk_centered[pid] - new_ref)

    try:
        cov_df = model.cov_params()
    except Exception:
        cov_df = None

    slope_priors = {
        'PACE_SCALED': 0.85,
        'DEF_SCALED': 0.85,
        'ZONE_MATCHUP_SCALED': 0.80,
        'MARGIN_SCALED': 0.65,
        'ABS_MARGIN_SCALED': 0.55,
        'FORM_USAGE_SCALED': 0.60,
        'FORM_PPM_SCALED': 0.40,
        'LOG_MIN_DEV': 0.55,
    }
    for cov_name, base_prior_w in slope_priors.items():
        if cov_name in model.params.index:
            beta_val = float(model.params[cov_name])
            if cov_df is not None and cov_name in cov_df.index:
                se_val = float(np.sqrt(max(1e-10, cov_df.loc[cov_name, cov_name])))
                t_sq = (beta_val / se_val) ** 2
                eb_w = float(np.clip(t_sq / (t_sq + 1.0), 0.25, 0.95))
                shrink_mult = 0.50 * base_prior_w + 0.50 * eb_w
            else:
                shrink_mult = base_prior_w
            if cov_name == 'LOG_MIN_DEV':
                updates[cov_name] = float(np.clip(beta_val * shrink_mult, -0.18, 0.05))
            elif cov_name == 'ABS_MARGIN_SCALED':
                updates[cov_name] = float(np.clip(beta_val * shrink_mult, -0.06, 0.02))
            else:
                updates[cov_name] = float(beta_val * shrink_mult)

    if 'IS_B2B' in model.params.index:
        if float(df_fit['IS_B2B'].std()) <= 1e-4 or abs(float(model.params['IS_B2B'])) < 1e-5:
            updates['IS_B2B'] = -0.032
        else:
            updates['IS_B2B'] = float(np.clip(0.75 * float(model.params['IS_B2B']), -0.08, 0.0))

    for k_name in model.params.index:
        if k_name.startswith("C(SEASON)[T."):
            updates[k_name] = 0.25 * float(model.params[k_name])

    _set_model_param_dict(model, updates)
    model._eb_player_var = eb_player_var
    return shrunk_centered


def prepare_and_train(df_players: pd.DataFrame, df_teams: pd.DataFrame):
    df_merged = merge_player_and_team_features(df_players, df_teams)

    required_cols = [
        'LOG_BASE_PPM', 'GAME_PACE_PROXY', 'OPP_ROLLING_DEF', 'REL_FORM_PPM', 'REL_FORM_USAGE',
        'ROLLING_MIN_15', 'ROLLING_MIN_STD_15', 'ABS_MARGIN_DEV', 'PTS', 'MINUTES'
    ]
    df_clean = df_merged.dropna(subset=required_cols).copy()
    df_clean = df_clean[df_clean['MINUTES'] > 0].reset_index(drop=True)

    if 'ROLLING_MIN_40' not in df_clean.columns:
        df_clean['ROLLING_MIN_40'] = df_clean['ROLLING_MIN_15']
    df_clean['ROLLING_MIN_ANCHOR'] = 0.65 * df_clean['ROLLING_MIN_15'] + 0.35 * df_clean['ROLLING_MIN_40']

    df_clean['LOG_MINUTES'] = np.log(df_clean['MINUTES'].clip(lower=1.0))
    df_clean['LOG_MIN_DEV'] = np.log(
        df_clean['MINUTES'].clip(lower=4.0) / df_clean['ROLLING_MIN_ANCHOR'].clip(lower=10.0)
    ).fillna(0.0).clip(lower=-1.2, upper=0.6)
    df_clean['GLM_OFFSET'] = df_clean['LOG_MINUTES'] + df_clean['LOG_BASE_PPM']
    df_clean['SEASON'] = df_clean['SEASON'].astype(str)
    df_clean['PLAYER_ID'] = normalize_pid_series(df_clean['PLAYER_ID'])

    scaler_params = compute_scaler_params(df_clean)
    df_clean = apply_scaling(df_clean, scaler_params)

    has_multi_season = df_clean['SEASON'].nunique() > 1
    formula = (
        "PTS ~ PACE_SCALED + DEF_SCALED + ZONE_MATCHUP_SCALED + FORM_PPM_SCALED + FORM_USAGE_SCALED "
        "+ MARGIN_SCALED + ABS_MARGIN_SCALED + LOG_MIN_DEV "
        f"+ HOME_GAME + IS_B2B {'+ C(SEASON) ' if has_multi_season else ''}+ C(PLAYER_ID)"
    )

    print(f"Training pooled model on {len(df_clean)} player games across {df_clean['PLAYER_ID'].nunique()} players...")
    model = fit_nb_glm(formula, df_clean, offset=df_clean['GLM_OFFSET'])

    assert model.mle_retvals['converged'] is True, "Model failed to converge. Check predictor scaling."
    apply_empirical_bayes_player_shrinkage(df_clean, model)
    player_alphas = estimate_player_alphas(df_clean, model)
    minutes_model = fit_empirical_minutes_model(df_clean)

    print(f"Model converged: {model.mle_retvals['converged']} | Global Alpha: {model.params['alpha']:.4f}")
    return df_clean, model, scaler_params, player_alphas, minutes_model


def pool_coverage_report(target_pids, df_players: pd.DataFrame, df_train: pd.DataFrame) -> None:
    raw = set(normalize_pid_series(df_players['PLAYER_ID']))
    trained = set(normalize_pid_series(df_train['PLAYER_ID']))
    missing = []

    for pid in map(normalize_pid_str, target_pids):
        if pid not in trained:
            missing.append(pid)
            reason = "dropped after fetch (merge/dropna)" if pid in raw else "never fetched (API failure?)"
            print(f"MISSING {get_player_name_by_id(pid)} ({pid}): {reason}")

    if missing:
        raise RuntimeError(f"{len(missing)} pool player(s) not trained. Check API logs.")
