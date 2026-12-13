import numpy as np

# 画像「利回り」データ（単位: %、全64年分）
HISTORICAL_YIELD_RATES_PCT = [
    16.4, 23.3, 24.2, -19.4, 26.9, 16.3, 28.9, -6.2,
    19.4, 9.5, -0.7, 11.4, 29.6, 13.4, 0.0, 12.8,
    23.4, -38.5, 3.5, 13.6, 3.0, 9.0, 26.4, -23.4,
    -13.0, -10.1, 19.5, 26.7, 31.0, 20.3, 34.1, -1.5,
    7.1, 4.5, 26.3, -6.6, 27.3, 12.4, 2.0, 14.6,
    26.3, 1.4, 17.3, 14.8, -9.7, 25.8, 12.3, 1.1,
    -11.5, 19.1, 31.6, -29.7, -17.4, 15.6, 10.8, 0.1,
    -11.4, 7.7, 20.1, -13.1, 9.1, 13.0, 18.9, -11.8,
]


def run_nisa_mc_simulation(
    ages: list,
    base_assets: list,
    inv_start: int,
    inv_end: int,
    monthly_inv: float,
    deterministic_nisa_yield_pct: float,
    is_dead_flags: list | None = None,
    n_trials: int = 5000,
    seed: int = 42,
) -> dict:
    """
    画像の利回りデータ（%）から1年ごとに独立抽選（5,000試行）し、
    インフレ率（年2%）を取り入れた実効利回りで各年の金融資産残高、年ごとの運用利益、
    累計運用利益（各年齢時点での上位10%・中央値・下位10%）および決定論的基準の利益推移を返す。
    """
    num_years = len(ages)
    if num_years == 0:
        return {
            "mc_p10": [], "mc_p50": [], "mc_p90": [],
            "yearly_profit_p10": [], "yearly_profit_p50": [], "yearly_profit_p90": [],
            "cum_profit_p10": [], "cum_profit_p50": [], "cum_profit_p90": [],
            "det_yearly_profit": [], "det_cum_profit": [],
            "final_nisa_p50": 0.0,
        }

    base_arr = np.asarray(base_assets, dtype=float)
    annual_deltas = np.empty(num_years, dtype=np.float64)
    annual_deltas[0] = base_arr[0] - 200.0
    if num_years > 1:
        annual_deltas[1:] = base_arr[1:] - base_arr[:-1]

    rng = np.random.default_rng(seed)
    pool = np.asarray(HISTORICAL_YIELD_RATES_PCT, dtype=np.float64) / 100.0
    sampled_rates = rng.choice(pool, size=(n_trials, num_years), replace=True)

    # 決定論的NISA積立・運用分（積立終了後も運用継続・インフレ調整後実効利回り）
    det_r_base = float(deterministic_nisa_yield_pct) / 100.0
    det_nisa = 0.0
    non_nisa_cf = np.zeros(num_years, dtype=np.float64)
    annual_contrib = np.zeros(num_years, dtype=np.float64)
    det_yearly_profit = np.zeros(num_years, dtype=np.float64)
    det_cum_profit = np.zeros(num_years, dtype=np.float64)
    running_det_profit = 0.0

    for idx, age in enumerate(ages):
        is_dead = bool(is_dead_flags[idx]) if is_dead_flags and idx < len(is_dead_flags) else False
        contrib = (monthly_inv * 12.0) if (inv_start <= age < inv_end and not is_dead) else 0.0
        annual_contrib[idx] = contrib

        if age >= inv_start:
            eff_r = det_r_base * ((1.0 / 1.02) ** (age - inv_start))
        else:
            eff_r = det_r_base

        prev_nisa = det_nisa
        profit_this_year = (prev_nisa + contrib) * eff_r
        next_nisa = prev_nisa + contrib + profit_this_year
        nisa_delta = next_nisa - prev_nisa
        det_nisa = next_nisa

        det_yearly_profit[idx] = profit_this_year
        running_det_profit += profit_this_year
        det_cum_profit[idx] = running_det_profit

        non_nisa_cf[idx] = annual_deltas[idx] - nisa_delta

    # 5,000試行のシミュレーション（インフレ率2%を取り入れた実効利回り・積立終了後も運用継続）
    cash_bal = np.full(n_trials, 200.0, dtype=np.float64)
    nisa_bal = np.zeros(n_trials, dtype=np.float64)
    total_assets_matrix = np.zeros((n_trials, num_years), dtype=np.float64)
    yearly_profit_matrix = np.zeros((n_trials, num_years), dtype=np.float64)
    cum_profit_matrix = np.zeros((n_trials, num_years), dtype=np.float64)
    running_profit = np.zeros(n_trials, dtype=np.float64)

    for idx, age in enumerate(ages):
        base_for_yield = nisa_bal + annual_contrib[idx]

        # 投資開始年齢からの経過年数に応じたインフレデフレーターを適用
        if age >= inv_start:
            deflator = (1.0 / 1.02) ** (age - inv_start)
        else:
            deflator = 1.0

        eff_sampled_rates = sampled_rates[:, idx] * deflator
        yearly_gain = base_for_yield * eff_sampled_rates
        yearly_profit_matrix[:, idx] = yearly_gain

        running_profit += yearly_gain
        cum_profit_matrix[:, idx] = running_profit

        nisa_bal = np.maximum(0.0, base_for_yield + yearly_gain)
        cash_bal = cash_bal + non_nisa_cf[idx]

        deficit_mask = cash_bal < 0.0
        if np.any(deficit_mask):
            nisa_bal[deficit_mask] = np.maximum(0.0, nisa_bal[deficit_mask] + cash_bal[deficit_mask])
            cash_bal[deficit_mask] = 0.0

        total_assets_matrix[:, idx] = np.maximum(0.0, cash_bal + nisa_bal)

    # 各年齢時点での5,000試行分布から10%・50%・90%パーセンタイルを算出
    p10, p50, p90 = np.percentile(total_assets_matrix, [10, 50, 90], axis=0)
    yp10, yp50, yp90 = np.percentile(yearly_profit_matrix, [10, 50, 90], axis=0)
    cp10, cp50, cp90 = np.percentile(cum_profit_matrix, [10, 50, 90], axis=0)
    final_nisa_p50 = float(np.percentile(nisa_bal, 50))

    return {
        "mc_p10": np.round(p10).astype(int).tolist(),
        "mc_p50": np.round(p50).astype(int).tolist(),
        "mc_p90": np.round(p90).astype(int).tolist(),
        "yearly_profit_p10": np.round(yp10, 1).tolist(),
        "yearly_profit_p50": np.round(yp50, 1).tolist(),
        "yearly_profit_p90": np.round(yp90, 1).tolist(),
        "cum_profit_p10": np.round(cp10).astype(int).tolist(),
        "cum_profit_p50": np.round(cp50).astype(int).tolist(),
        "cum_profit_p90": np.round(cp90).astype(int).tolist(),
        "det_yearly_profit": np.round(det_yearly_profit, 1).tolist(),
        "det_cum_profit": np.round(det_cum_profit).astype(int).tolist(),
        "final_nisa_p50": final_nisa_p50,
    }