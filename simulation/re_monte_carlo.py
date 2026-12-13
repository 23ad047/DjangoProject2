from pathlib import Path
import numpy as np

# エリア A〜F と表のレンジ（低, 基準, 高）および物件価格下落率（低, 中, 高）の対応定義
AREA_MC_CONFIG = {
    "A": {
        "label": "都心・中核",
        "yield": 0.040,
        "vacancy": (2.0, 3.0, 4.0),          # (低, 基準, 高) [%]
        "rent_drop": (-1.0, 0.3, 1.0),       # (低, 基準, 高) [%]
        "price_drop": (0.005, 0.011, 0.020), # (低: 0.5%, 中: 1.1%, 高: 2.0%)
    },
    "B": {
        "label": "主要都市",
        "yield": 0.050,
        "vacancy": (3.0, 5.0, 7.0),
        "rent_drop": (-0.5, 0.5, 1.2),
        "price_drop": (0.008, 0.015, 0.028), # (低: 0.8%, 中: 1.5%, 高: 2.8%)
    },
    "C": {
        "label": "準主要",
        "yield": 0.060,
        "vacancy": (5.0, 7.0, 10.0),
        "rent_drop": (-0.3, 0.5, 1.5),
        "price_drop": (0.010, 0.020, 0.030), # (低: 1.0%, 中: 2.0%, 高: 3.0%)
    },
    "D": {
        "label": "地方中核",
        "yield": 0.070,
        "vacancy": (6.0, 9.0, 17.0),
        "rent_drop": (0.0, 0.7, 1.7),
        "price_drop": (0.012, 0.025, 0.035), # (低: 1.2%, 中: 2.5%, 高: 3.5%)
    },
    "E": {
        "label": "地方",
        "yield": 0.085,
        "vacancy": (10.0, 13.0, 25.0),
        "rent_drop": (0.0, 0.8, 2.2),
        "price_drop": (0.015, 0.030, 0.045), # (低: 1.5%, 中: 3.0%, 高: 4.5%)
    },
    "F": {
        "label": "過疎",
        "yield": 0.120,
        "vacancy": (12.0, 20.0, 40.0),
        "rent_drop": (0.0, 1.0, 3.0),
        "price_drop": (0.020, 0.047, 0.081), # (低: 2.0%, 中: 4.7%, 高: 8.1%)
    },
}

DEFAULT_PATTERN_PATH = Path(__file__).resolve().parent / "data" / "re_mc_patterns_5000_v3.npz"
_CACHED_PATTERNS = None


def generate_and_save_patterns(
    output_path: Path = DEFAULT_PATTERN_PATH,
    n_trials: int = 5000,
    max_years: int = 99,
    seed: int = 42,
) -> dict:
    """
    1年ごとに空室率と家賃下落率を三角分布で独立抽選し、
    各エリア（A〜F）の『物件価格1万円・表面利回り100%あたりの年次純家賃係数』と
    5,000試行分のローン金利（2.0%〜3.0%）を事前計算して .npz に保存する。
    """
    rng = np.random.default_rng(seed)
    arrays_to_save = {}

    for area_key, cfg in AREA_MC_CONFIG.items():
        v_low, v_mode, v_high = cfg["vacancy"]
        d_low, d_mode, d_high = cfg["rent_drop"]

        vac_rates = rng.triangular(v_low, v_mode, v_high, size=(n_trials, max_years)) / 100.0
        drop_rates = rng.triangular(d_low, d_mode, d_high, size=(n_trials, max_years)) / 100.0

        retention = np.ones((n_trials, max_years), dtype=np.float32)
        if max_years > 1:
            retention[:, 1:] = np.cumprod(1.0 - drop_rates[:, 1:], axis=1)

        net_rent_factors = (retention * (1.0 - vac_rates) * 0.88).astype(np.float32)
        arrays_to_save[area_key] = net_rent_factors

    arrays_to_save["loan_rates"] = rng.uniform(0.02, 0.03, size=(n_trials,)).astype(np.float32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **arrays_to_save)
    return arrays_to_save


def load_patterns(pattern_path: Path = DEFAULT_PATTERN_PATH) -> dict:
    """事前生成済みパターンをメモリにロード（未生成時は自動生成して保存）"""
    global _CACHED_PATTERNS
    if _CACHED_PATTERNS is not None:
        return _CACHED_PATTERNS

    if not pattern_path.exists():
        _CACHED_PATTERNS = generate_and_save_patterns(output_path=pattern_path)
    else:
        with np.load(pattern_path) as data:
            _CACHED_PATTERNS = {key: data[key] for key in data.files}

    return _CACHED_PATTERNS


def _calc_deterministic_property_prices_arr(
    re_price: float,
    price_drop_rate: float,
    num_sim_years: int,
    re_start_idx: int,
    active_years: int,
    elapsed: np.ndarray,
    inflation_rate: float,
) -> np.ndarray:
    """指定された単一の物件価格下落率で、モンテカルロなしの決定論的物件価格推移配列を算出する"""
    prop_arr = np.zeros((num_sim_years,), dtype=np.float64)
    if re_price > 0 and active_years > 0:
        deflators = (1.0 / (1.0 + inflation_rate)) ** elapsed
        raw_prices = float(re_price) * ((1.0 - float(price_drop_rate)) ** elapsed)
        prop_arr[re_start_idx : re_start_idx + active_years] = raw_prices * deflators
    return prop_arr


def get_re_mc_simulation(
    area_key: str,
    re_price: float,
    re_down_payment: float = 0.0,
    re_loan_term: int = 30,
    num_sim_years: int = 96,
    re_start_idx: int = 10,
    re_interest_rate: float = 0.02,
    inflation_rate: float = 0.02,
    is_vacancy_accident: bool = False,
    is_death_50_accident: bool = False,
    death_50_start_idx: int | None = None,
) -> dict:
    """
    ・キャッシュフロー：5,000試行モンテカルロを維持
    ・物件価格：表の「下落率（低・中・高）」の3パターンで決定論的に算出
    ・ローン残債：ローン金利 2% 固定で決定論的に算出
    ・不動産純資産額：3パターンの物件価格それぞれから固定ローン残債を引いた3パターンを算出
    ※ 頭金なし（物件価格の全額ローン）で計算する。
    """
    patterns = load_patterns()
    area = area_key if area_key in AREA_MC_CONFIG else "B"
    cfg = AREA_MC_CONFIG[area]
    gross_yield = cfg["yield"]
    drop_low, drop_mid, drop_high = cfg["price_drop"]

    factors = patterns[area]  # shape: (5000, max_years)
    n_trials, max_years = factors.shape

    cf_matrix = np.zeros((n_trials, num_sim_years), dtype=np.float64)

    drop_rates_pct = {
        "low": round(drop_low * 100, 1),
        "mid": round(drop_mid * 100, 1),
        "high": round(drop_high * 100, 1),
    }

    if re_price <= 0 or re_start_idx >= num_sim_years:
        zeros = [0.0] * num_sim_years
        return {
            "cf_matrix": cf_matrix,
            "p10": zeros,
            "p50": zeros,
            "p90": zeros,
            "mean": zeros,
            "property_prices": zeros,
            "property_prices_low_drop": zeros,
            "property_prices_mid_drop": zeros,
            "property_prices_high_drop": zeros,
            "price_drop_rates_pct": drop_rates_pct,
            "loan_balance": zeros,
            "loan_bal_p10": zeros,
            "loan_bal_p50": zeros,
            "loan_bal_p90": zeros,
            "re_equity_low_drop": zeros,
            "re_equity_mid_drop": zeros,
            "re_equity_high_drop": zeros,
            "re_equity_p10": zeros,
            "re_equity_p50": zeros,
            "re_equity_p90": zeros,
        }

    loan_principal = max(0.0, float(re_price))

    # キャッシュフロー用：5,000試行モンテカルロ維持
    if loan_principal > 0 and re_loan_term > 0:
        if "loan_rates" in patterns:
            trial_rates = patterns["loan_rates"].astype(np.float64)
        else:
            rng = np.random.default_rng(42)
            trial_rates = rng.uniform(0.02, 0.03, size=(n_trials,))

        compound = (1.0 + trial_rates) ** re_loan_term
        annual_repayments = loan_principal * (trial_rates * compound) / (compound - 1.0)
    else:
        annual_repayments = np.zeros((n_trials,), dtype=np.float64)

    active_years = min(num_sim_years - re_start_idx, max_years)
    elapsed = np.arange(active_years, dtype=np.float64)

    rent_after_cost = re_price * gross_yield * factors[:, :active_years].astype(np.float64)
    if is_vacancy_accident:
        rent_after_cost *= 0.5

    in_loan_term = (elapsed < re_loan_term)[None, :]
    repayments_matrix = np.where(in_loan_term, annual_repayments[:, None], 0.0)

    if is_death_50_accident and death_50_start_idx is not None:
        sim_indices = (re_start_idx + elapsed)[None, :]
        repayments_matrix = np.where(sim_indices >= death_50_start_idx, 0.0, repayments_matrix)

    nominal_cf = rent_after_cost - repayments_matrix
    deflators = (1.0 / (1.0 + inflation_rate)) ** elapsed
    cf_matrix[:, re_start_idx : re_start_idx + active_years] = nominal_cf * deflators[None, :]

    # 1. 物件価格推移（下落率 低・中・高 の3パターン）
    prop_low_arr = _calc_deterministic_property_prices_arr(
        re_price, drop_low, num_sim_years, re_start_idx, active_years, elapsed, inflation_rate
    )
    prop_mid_arr = _calc_deterministic_property_prices_arr(
        re_price, drop_mid, num_sim_years, re_start_idx, active_years, elapsed, inflation_rate
    )
    prop_high_arr = _calc_deterministic_property_prices_arr(
        re_price, drop_high, num_sim_years, re_start_idx, active_years, elapsed, inflation_rate
    )

    # 2. ローン残債推移（ローン金利 2% 固定：r = 0.02）
    fixed_loan_rate = 0.02
    loan_bal_arr = np.zeros((num_sim_years,), dtype=np.float64)
    if loan_principal > 0 and re_loan_term > 0 and active_years > 0:
        fixed_compound = (1.0 + fixed_loan_rate) ** re_loan_term
        fixed_annual_repayment = loan_principal * (fixed_loan_rate * fixed_compound) / (fixed_compound - 1.0)

        growth = (1.0 + fixed_loan_rate) ** elapsed
        bt = loan_principal * growth - fixed_annual_repayment * (growth - 1.0) / fixed_loan_rate
        bt = np.where(elapsed < re_loan_term, np.maximum(0.0, bt), 0.0)

        if is_death_50_accident and death_50_start_idx is not None:
            sim_ages_idx = re_start_idx + elapsed
            bt = np.where(sim_ages_idx >= death_50_start_idx, 0.0, bt)

        loan_bal_arr[re_start_idx : re_start_idx + active_years] = bt

    # 3. 不動産純資産額（物件価格3パターン − 固定ローン残債）
    eq_low_arr = prop_low_arr - loan_bal_arr
    eq_mid_arr = prop_mid_arr - loan_bal_arr
    eq_high_arr = prop_high_arr - loan_bal_arr

    prop_low_list = np.round(prop_low_arr, 1).tolist()
    prop_mid_list = np.round(prop_mid_arr, 1).tolist()
    prop_high_list = np.round(prop_high_arr, 1).tolist()
    loan_bal_list = np.round(loan_bal_arr, 1).tolist()
    eq_low_list = np.round(eq_low_arr, 1).tolist()
    eq_mid_list = np.round(eq_mid_arr, 1).tolist()
    eq_high_list = np.round(eq_high_arr, 1).tolist()

    return {
        "cf_matrix": cf_matrix,
        "p10": np.percentile(cf_matrix, 10, axis=0).tolist(),
        "p50": np.percentile(cf_matrix, 50, axis=0).tolist(),
        "p90": np.percentile(cf_matrix, 90, axis=0).tolist(),
        "mean": np.mean(cf_matrix, axis=0).tolist(),
        "property_prices": prop_mid_list,
        "property_prices_low_drop": prop_low_list,
        "property_prices_mid_drop": prop_mid_list,
        "property_prices_high_drop": prop_high_list,
        "price_drop_rates_pct": drop_rates_pct,
        "loan_balance": loan_bal_list,
        "loan_bal_p10": loan_bal_list,
        "loan_bal_p50": loan_bal_list,
        "loan_bal_p90": loan_bal_list,
        "re_equity_low_drop": eq_low_list,
        "re_equity_mid_drop": eq_mid_list,
        "re_equity_high_drop": eq_high_list,
        "re_equity_p10": eq_high_list,
        "re_equity_p50": eq_mid_list,
        "re_equity_p90": eq_low_list,
    }


def compute_mc_asset_percentiles(
    base_non_re_cashflows: list,
    cf_matrix: np.ndarray,
    initial_cash: float = 200.0,
) -> dict:
    """
    不動産以外の年次純CF（base_non_re_cashflows: 長さT）と
    不動産実質CF行列（cf_matrix: (5000, T)）を合算し、
    各年の金融資産残高（0円下限）の 10%, 50%, 90% パーセンタイルを返す。
    """
    n_trials, num_years = cf_matrix.shape
    base_arr = np.asarray(base_non_re_cashflows, dtype=np.float64)[None, :num_years]
    total_annual_cf = base_arr + cf_matrix

    cum_assets = np.maximum(0.0, initial_cash + np.cumsum(total_annual_cf, axis=1))

    p10 = np.round(np.percentile(cum_assets, 10, axis=0)).astype(int).tolist()
    p50 = np.round(np.percentile(cum_assets, 50, axis=0)).astype(int).tolist()
    p90 = np.round(np.percentile(cum_assets, 90, axis=0)).astype(int).tolist()

    return {
        "mc_p10": p10,
        "mc_p50": p50,
        "mc_p90": p90,
    }