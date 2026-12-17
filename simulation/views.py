import json
import math
import numpy as np
from django.shortcuts import render, redirect
from django.http import QueryDict
from .forms import Step1Form, FamilyPlanForm, Step2Form
from .models import OperationLog
from .re_monte_carlo import (
    AREA_MC_CONFIG,
    get_re_mc_simulation,
    compute_mc_asset_percentiles,
)
from .nisa_monte_carlo import run_nisa_mc_simulation

VALID_BARRIERS = {"low", "mid"}
VALID_MODES = {"full", "simple"}

RE_AREA_FEEDBACK_SPECS = {
    "A": {
        "gross_yield": "4.0%",
        "vacancy_range": "約1%〜6%（基準 3.0%）",
        "rent_drop_range": "年0.1%〜0.6%（基準 0.3%）",
        "loan_rate_range": "2.0%〜2.5%",
    },
    "B": {
        "gross_yield": "5.0%",
        "vacancy_range": "約2%〜9%（基準 5.0%）",
        "rent_drop_range": "年0.2%〜0.9%（基準 0.5%）",
        "loan_rate_range": "2.0%〜2.5%",
    },
    "C": {
        "gross_yield": "6.0%",
        "vacancy_range": "約3%〜12%（基準 7.0%）",
        "rent_drop_range": "年0.2%〜0.9%（基準 0.5%）",
        "loan_rate_range": "2.0%〜2.5%",
    },
    "D": {
        "gross_yield": "7.0%",
        "vacancy_range": "約4%〜15%（基準 9.0%）",
        "rent_drop_range": "年0.3%〜1.2%（基準 0.7%）",
        "loan_rate_range": "2.0%〜2.5%",
    },
    "E": {
        "gross_yield": "8.5%",
        "vacancy_range": "約7%〜20%（基準 13.0%）",
        "rent_drop_range": "年0.4%〜1.4%（基準 0.8%）",
        "loan_rate_range": "2.0%〜2.5%",
    },
    "F": {
        "gross_yield": "12.0%",
        "vacancy_range": "約12%〜30%（基準 20.0%）",
        "rent_drop_range": "年0.5%〜1.8%（基準 1.0%）",
        "loan_rate_range": "2.0%〜2.5%",
    },
}


def _resolve_route_name(base_name, is_low_barrier, is_simplified):
    suffix = ""
    if is_low_barrier:
        suffix += "_low"
    if is_simplified:
        suffix += "_simple"
    return f"{base_name}{suffix}"


def _resolve_barrier_and_mode_from_request(request, default_barrier=None, default_mode=None):
    """URLクエリ・default_barrier/default_mode・URLパス(/low/, /simple/)から barrier_level と budget_mode を判定する"""
    raw_barrier = request.GET.get("barrier")
    raw_mode = request.GET.get("mode") or request.GET.get("ver")
    if raw_mode == "normal":
        raw_mode = "full"

    path_parts = [p for p in request.path.strip("/").split("/") if p]
    path_has_low = "low" in path_parts
    path_has_simple = "simple" in path_parts

    barrier = raw_barrier if raw_barrier in VALID_BARRIERS else (
        default_barrier if default_barrier in VALID_BARRIERS else (
            "low" if path_has_low else None
        )
    )
    mode = raw_mode if raw_mode in VALID_MODES else (
        default_mode if default_mode in VALID_MODES else (
            "simple" if path_has_simple else None
        )
    )
    return barrier, mode


def get_experiment_config(request, default_barrier=None, default_mode=None):
    """URLやクエリ (?barrier=low|mid&mode=full|simple) を読み取りセッションに保持して返す"""
    barrier, mode = _resolve_barrier_and_mode_from_request(
        request, default_barrier=default_barrier, default_mode=default_mode
    )

    session_changed = False
    if barrier in VALID_BARRIERS:
        request.session["barrier_level"] = barrier
        session_changed = True
    elif "barrier_level" not in request.session:
        request.session["barrier_level"] = "mid"
        session_changed = True

    if mode in VALID_MODES:
        request.session["budget_mode"] = mode
        session_changed = True
    elif "budget_mode" not in request.session:
        request.session["budget_mode"] = "full"
        session_changed = True

    if session_changed:
        request.session.modified = True

    barrier_level = request.session["barrier_level"]
    budget_mode = request.session["budget_mode"]
    is_low_barrier = (barrier_level == "low")
    is_simplified = (budget_mode == "simple")

    return {
        "barrier_level": barrier_level,
        "budget_mode": budget_mode,
        "is_low_barrier": is_low_barrier,
        "is_mid_barrier": (barrier_level == "mid"),
        "is_simplified": is_simplified,
        "url_step1": _resolve_route_name("step1", is_low_barrier, is_simplified),
        "url_family_plan": _resolve_route_name("family_plan", is_low_barrier, is_simplified),
        "url_dashboard": _resolve_route_name("dashboard", is_low_barrier, is_simplified),
        "url_investment_plan": _resolve_route_name("investment_plan", is_low_barrier, is_simplified),
        "url_real_estate_plan": _resolve_route_name("real_estate_plan", is_low_barrier, is_simplified),
        "url_insurance_plan": _resolve_route_name("insurance_plan", is_low_barrier, is_simplified),
    }


def record_operation_log(request, event_name):
    """Django の session_key と現在の実験条件・URLクエリを OperationLog に記録する"""
    if not request.session.session_key:
        request.session.save()

    session_key = request.session.session_key or ""
    barrier_level = request.session.get("barrier_level", "")
    budget_mode = request.session.get("budget_mode", "")
    full_path = request.get_full_path()

    OperationLog.objects.create(
        session_key=session_key,
        barrier_level=barrier_level,
        budget_mode=budget_mode,
        event_name=event_name,
        path_and_query=full_path,
    )


def _extract_age_ranges(ages, mask):
    """mask が True となる連続年齢区間を ['25歳〜34歳', ...] の文字列リストにする"""
    ranges = []
    start = None
    for age, flag in zip(ages, mask):
        if flag and start is None:
            start = age
        elif not flag and start is not None:
            end = age - 1
            ranges.append(f"{start}歳" if start == end else f"{start}歳〜{end}歳")
            start = None
    if start is not None:
        end = ages[-1]
        ranges.append(f"{start}歳" if start == end else f"{start}歳〜{end}歳")
    return ranges


def _build_dashboard_asset_feedbacks(ages, assets, is_low_barrier, accidents, insurance_info):
    """
    技術的障壁レベル（mid / low）に応じた資産残高フィードバックを作成する。
    ※ 余裕基準: 1,000万円以上 / 危ない基準: 70歳までで10万円未満
    """
    SURPLUS_THRESHOLD = 1000
    DANGER_THRESHOLD = 10
    DANGER_MAX_AGE = 70

    surplus_mask = [a >= SURPLUS_THRESHOLD for a in assets]
    danger_mask = [(age <= DANGER_MAX_AGE and a < DANGER_THRESHOLD) for age, a in zip(ages, assets)]

    surplus_ranges = _extract_age_ranges(ages, surplus_mask)
    danger_ranges = _extract_age_ranges(ages, danger_mask)

    feedbacks = []

    if surplus_ranges:
        range_text = "、".join(surplus_ranges)
        if is_low_barrier:
            msg = f"{range_text}に資産に余裕があります。教養娯楽費に回してみてはどうでしょう？"
        else:
            msg = f"{range_text}に資産に余裕があります。"
        feedbacks.append({
            "kind": "surplus",
            "title": "資産余裕のお知らせ",
            "message": msg,
        })

    if danger_ranges:
        range_text = "、".join(danger_ranges)
        base_msg = f"{range_text}に資産が底をつく可能性があります。"
        additions = []

        has_acc1 = "ACCIDENT_DEATH_50" in accidents
        has_acc2_or_3 = ("ACCIDENT_CANCER_45" in accidents) or ("ACCIDENT_DISABILITY_40" in accidents)

        has_life = str(insurance_info.get("has_life_ins", "false")).lower() == "true"
        has_med = str(insurance_info.get("has_medical_ins", "false")).lower() == "true"
        has_dis = str(insurance_info.get("has_disability_ins", "false")).lower() == "true"

        if has_acc1:
            if is_low_barrier:
                if not has_life:
                    additions.append(
                        "死亡による本人の収入の消失が資産を圧迫しています。"
                        "生命保険に加入して、保障費を得ましょう。"
                        "また、不動産投資に資産を回しておくと、死亡後はローンが無くなり家賃収入だけを獲得できます。"
                    )
            else:
                additions.append("死亡による本人の収入の消失が資産を圧迫しています。")

        if has_acc2_or_3:
            if is_low_barrier:
                if not (has_med and has_dis):
                    additions.append(
                        "就業不能期間の収入減少が資産を圧迫しています。"
                        "医療保険や就業不能保険に加入して、保障費を得ましょう。"
                    )
            else:
                additions.append("就業不能期間の収入減少が資産を圧迫しています。")

        full_msg = " ".join([base_msg] + additions)
        feedbacks.append({
            "kind": "danger",
            "title": "資産減少・枯渇リスクの注意",
            "message": full_msg,
        })

    return feedbacks


# 画像に基づく年齢別月額保険料データテーブル（22歳〜55歳）
PREMIUM_TABLE = {
    'LIFE': {
        500: {
            'TERM': {
                'MALE': {
                    22: 1050, 23: 1075, 24: 1100, 25: 1130, 26: 1160, 27: 1190, 28: 1225, 29: 1260,
                    30: 1300, 31: 1340, 32: 1380, 33: 1425, 34: 1475, 35: 1525, 36: 1580, 37: 1635,
                    38: 1695, 39: 1755, 40: 1820, 41: 1890, 42: 1955, 43: 2030, 44: 2110, 45: 2190,
                    46: 2275, 47: 2360, 48: 2455, 49: 2550, 50: 2645, 51: 2750, 52: 2855, 53: 2965,
                    54: 3085, 55: 3210
                },
                'FEMALE': {
                    22: 720, 23: 735, 24: 755, 25: 775, 26: 795, 27: 820, 28: 840, 29: 865,
                    30: 890, 31: 915, 32: 945, 33: 970, 34: 1000, 35: 1030, 36: 1060, 37: 1090,
                    38: 1125, 39: 1160, 40: 1190, 41: 1230, 42: 1265, 43: 1305, 44: 1350, 45: 1395,
                    46: 1440, 47: 1485, 48: 1525, 49: 1570, 50: 1615, 51: 1660, 52: 1705, 53: 1755,
                    54: 1800, 55: 1850
                }
            },
            'WHOLE': {
                'MALE': {
                    22: 5130, 23: 5280, 24: 5430, 25: 5630, 26: 5830, 27: 6080, 28: 6280, 29: 6530,
                    30: 6780, 31: 7030, 32: 7330, 33: 7630, 34: 7980, 35: 8330, 36: 8680, 37: 9080,
                    38: 9530, 39: 10030, 40: 10530, 41: 11080, 42: 11680, 43: 12330, 44: 13030, 45: 13830,
                    46: 14660, 47: 15680, 48: 16730, 49: 17980, 50: 19330, 51: 20930, 52: 22730, 53: 24830,
                    54: 27330, 55: 30230
                },
                'FEMALE': {
                    22: 4680, 23: 4830, 24: 4980, 25: 5180, 26: 5330, 27: 5530, 28: 5730, 29: 5980,
                    30: 6180, 31: 6430, 32: 6730, 33: 6980, 34: 7280, 35: 7630, 36: 7980, 37: 8330,
                    38: 8730, 39: 9130, 40: 9630, 41: 10130, 42: 10680, 43: 11280, 44: 11930, 45: 12630,
                    46: 13430, 47: 14330, 48: 15330, 49: 16430, 50: 17680, 51: 19130, 52: 20780, 53: 22680,
                    54: 24980, 55: 27680
                }
            }
        },
        1500: {
            'TERM': {
                'MALE': {
                    22: 2775, 23: 2850, 24: 2925, 25: 3015, 26: 3105, 27: 3195, 28: 3300, 29: 3405,
                    30: 3525, 31: 3645, 32: 3765, 33: 3900, 34: 4050, 35: 4200, 36: 4365, 37: 4530,
                    38: 4710, 39: 4890, 40: 5085, 41: 5295, 42: 5490, 43: 5715, 44: 5955, 45: 6195,
                    46: 6450, 47: 6705, 48: 6990, 49: 7275, 50: 7560, 51: 7875, 52: 8190, 53: 8520,
                    54: 8880, 55: 9255
                },
                'FEMALE': {
                    22: 1785, 23: 1830, 24: 1890, 25: 1950, 26: 2010, 27: 2085, 28: 2145, 29: 2220,
                    30: 2295, 31: 2370, 32: 2460, 33: 2535, 34: 2625, 35: 2715, 36: 2805, 37: 2895,
                    38: 3000, 39: 3105, 40: 3195, 41: 3315, 42: 3420, 43: 3540, 44: 3675, 45: 3810,
                    46: 3945, 47: 4080, 48: 4200, 49: 4335, 50: 4470, 51: 4605, 52: 4740, 53: 4890,
                    54: 5025, 55: 5175
                }
            },
            'WHOLE': {
                'MALE': {
                    22: 15315, 23: 15765, 24: 16215, 25: 16815, 26: 17415, 27: 18165, 28: 18765, 29: 19515,
                    30: 20265, 31: 21015, 32: 21915, 33: 22815, 34: 23865, 35: 24915, 36: 25965, 37: 27165,
                    38: 28515, 39: 30015, 40: 31595, 41: 33165, 42: 34965, 43: 36915, 44: 39015, 45: 41415,
                    46: 43965, 47: 46965, 48: 50115, 49: 53865, 50: 57915, 51: 62715, 52: 68115, 53: 74415,
                    54: 81915, 55: 90615
                },
                'FEMALE': {
                    22: 13965, 23: 14415, 24: 14865, 25: 15465, 26: 15915, 27: 16515, 28: 17115, 29: 17865,
                    30: 18465, 31: 19215, 32: 20115, 33: 20865, 34: 21765, 35: 22815, 36: 23865, 37: 24915,
                    38: 26115, 39: 27315, 40: 28815, 41: 30315, 42: 31965, 43: 33765, 44: 35715, 45: 37815,
                    46: 40215, 47: 42915, 48: 45915, 49: 49215, 50: 52965, 51: 57315, 52: 62265, 53: 67965,
                    54: 74865, 55: 82965
                }
            }
        }
    },
    'MEDICAL': {
        'WHOLE': {
            'MALE': {
                22: 3269, 23: 3397, 24: 3531, 25: 3672, 26: 3821, 27: 3977, 28: 4145, 29: 4321,
                30: 4509, 31: 4708, 32: 4920, 33: 5146, 34: 5387, 35: 5643, 36: 5916, 37: 6209,
                38: 6521, 39: 6859, 40: 7223, 41: 7618, 42: 8046, 43: 8511, 44: 9017, 45: 9572,
                46: 10182, 47: 10852, 48: 11595, 49: 12423, 50: 13353, 51: 14406, 52: 15612, 53: 17007,
                54: 18644, 55: 20597
            },
            'FEMALE': {
                22: 3575, 23: 3708, 24: 3844, 25: 3985, 26: 4132, 27: 4282, 28: 4440, 29: 4604,
                30: 4776, 31: 4956, 32: 5146, 33: 5345, 34: 5557, 35: 5783, 36: 6022, 37: 6279,
                38: 6553, 39: 6848, 40: 7166, 41: 7510, 42: 7883, 43: 8288, 44: 8732, 45: 9217,
                46: 9752, 47: 10341, 48: 10999, 49: 11734, 50: 12563, 51: 13505, 52: 14588, 53: 15843,
                54: 17322, 55: 19088
            }
        }
    },
    'DISABILITY': {
        'MALE': {
            22: 2179, 23: 2243, 24: 2309, 25: 2373, 26: 2435, 27: 2498, 28: 2560, 29: 2622,
            30: 2686, 31: 2753, 32: 2821, 33: 2889, 34: 2956, 35: 3020, 36: 3081, 37: 3138,
            38: 3193, 39: 3248, 40: 3305, 41: 3362, 42: 3421, 43: 3480, 44: 3541, 45: 3602,
            46: 3662, 47: 3721, 48: 3775, 49: 3824, 50: 3865, 51: 3897, 52: 3922, 53: 3942,
            54: 3959, 55: 3975
        },
        'FEMALE': {
            22: 2008, 23: 2064, 24: 2120, 25: 2173, 26: 2219, 27: 2262, 28: 2300, 29: 2335,
            30: 2367, 31: 2398, 32: 2429, 33: 2459, 34: 2489, 35: 2519, 36: 2548, 37: 2576,
            38: 2603, 39: 2629, 40: 2653, 41: 2676, 42: 2697, 43: 2718, 44: 2740, 45: 2760,
            46: 2782, 47: 2807, 48: 2836, 49: 2869, 50: 2908, 51: 2953, 52: 3003, 53: 3055,
            54: 3112, 55: 3172
        }
    }
}


def _extract_child_birth_ages(family_info):
    """family_info から子どもの誕生時年齢（ユーザー年齢）のリストを抽出する"""
    if not isinstance(family_info, dict):
        return []
    child_count = int(family_info.get('child_count') or 0)
    birth_ages = []
    for c in range(1, child_count + 1):
        val = family_info.get(f'child_birth_age_{c}')
        if val is not None and str(val).strip() != '':
            try:
                birth_ages.append(int(val))
            except ValueError:
                pass
    return birth_ages


def _build_single_or_late_couple_phases(current_age, retire_age, retire_prev):
    """単身世帯、または二人世帯で結婚年齢が退職年齢以上の場合の3区分（〜39歳 / 40歳〜退職前年 / 退職年齢〜生涯）"""
    p1_label = (
        f"{current_age}歳〜39歳"
        if current_age <= 39
        else f"{current_age}歳（39歳以下期間なし）"
    )
    p2_start = max(current_age, 40)
    p2_label = (
        f"{p2_start}歳〜{retire_prev}歳（退職前年まで）"
        if p2_start <= retire_prev
        else f"{p2_start}歳〜（退職前期間なし）"
    )
    p3_label = f"{retire_age}歳〜生涯（退職後）"

    phases = [
        {'key': 'phase1', 'field_name': 'exp_budget_phase1', 'label': p1_label, 'default': 50},
        {'key': 'phase2', 'field_name': 'exp_budget_phase2', 'label': p2_label, 'default': 30},
        {'key': 'phase3', 'field_name': 'exp_budget_phase3', 'label': p3_label, 'default': 10},
    ]

    def get_budget_for_age(age, exp_budgets):
        if age >= retire_age:
            return exp_budgets.get('phase3', 10.0)
        if age <= 39:
            return exp_budgets.get('phase1', 50.0)
        return exp_budgets.get('phase2', 30.0)

    return phases, get_budget_for_age


def _build_exp_phase_config(base_info, family_info):
    """
    世帯構成と年齢条件に応じた教養娯楽費の年齢区分リストと
    年齢ごとの予算取得関数を返す。
    """
    current_age = int(base_info.get('current_age', 22))
    retire_age = int(base_info.get('retire_age', 65))
    retire_prev = max(current_age, retire_age - 1)

    is_married = (family_info or {}).get('marriage_status') == 'MARRIED'
    marriage_age = int((family_info or {}).get('user_marriage_age') or current_age)
    child_birth_ages = _extract_child_birth_ages(family_info)

    if len(child_birth_ages) > 0:
        first_birth = min(child_birth_ages)
        last_birth = max(child_birth_ages)
        youngest_18_year = last_birth + 18
        youngest_19_year = youngest_18_year + 1

        if youngest_18_year >= retire_age:
            p1_end = first_birth - 1
            p1_label = (
                f"{current_age}歳〜{p1_end}歳（子ども誕生前年まで）"
                if p1_end >= current_age
                else f"{current_age}歳（誕生前期間なし）"
            )
            p2_start = max(current_age, first_birth)
            p2_label = (
                f"{p2_start}歳〜{retire_prev}歳（子ども誕生年〜退職前年）"
                if p2_start <= retire_prev
                else f"{p2_start}歳〜（退職前期間なし）"
            )
            p3_label = f"{retire_age}歳〜生涯（退職後）"

            phases = [
                {'key': 'phase1', 'field_name': 'exp_budget_phase1', 'label': p1_label, 'default': 50},
                {'key': 'phase2', 'field_name': 'exp_budget_phase2', 'label': p2_label, 'default': 30},
                {'key': 'phase3', 'field_name': 'exp_budget_phase3', 'label': p3_label, 'default': 10},
            ]

            def get_budget_for_age(age, exp_budgets):
                if age >= retire_age:
                    return exp_budgets.get('phase3', 10.0)
                if age < first_birth:
                    return exp_budgets.get('phase1', 50.0)
                return exp_budgets.get('phase2', 30.0)

            return {
                'mode': 'WITH_CHILDREN_RETIRED_BY_18',
                'phases': phases,
                'get_budget_for_age': get_budget_for_age,
            }

        p1_end = first_birth - 1
        p1_label = (
            f"{current_age}歳〜{p1_end}歳（子ども誕生前年まで）"
            if p1_end >= current_age
            else f"{current_age}歳（誕生前期間なし）"
        )
        p2_start = max(current_age, first_birth)
        p2_label = f"{p2_start}歳〜{youngest_18_year}歳（子ども誕生〜末っ子18歳）"
        p3_start = max(p2_start, youngest_19_year)
        p3_label = (
            f"{p3_start}歳〜{retire_prev}歳（末っ子19歳〜退職前年）"
            if p3_start <= retire_prev
            else f"{p3_start}歳〜（退職前期間なし）"
        )
        p4_label = f"{retire_age}歳〜生涯（退職後）"

        phases = [
            {'key': 'phase1', 'field_name': 'exp_budget_phase1', 'label': p1_label, 'default': 50},
            {'key': 'phase2', 'field_name': 'exp_budget_phase2', 'label': p2_label, 'default': 30},
            {'key': 'phase3', 'field_name': 'exp_budget_phase3', 'label': p3_label, 'default': 20},
            {'key': 'phase4', 'field_name': 'exp_budget_phase4', 'label': p4_label, 'default': 10},
        ]

        def get_budget_for_age(age, exp_budgets):
            if age >= retire_age:
                return exp_budgets.get('phase4', 10.0)
            if age < first_birth:
                return exp_budgets.get('phase1', 50.0)
            if age <= youngest_18_year:
                return exp_budgets.get('phase2', 30.0)
            return exp_budgets.get('phase3', 20.0)

        return {
            'mode': 'WITH_CHILDREN',
            'phases': phases,
            'get_budget_for_age': get_budget_for_age,
        }

    if is_married:
        if marriage_age >= retire_age:
            phases, get_budget_for_age = _build_single_or_late_couple_phases(
                current_age, retire_age, retire_prev
            )
            return {
                'mode': 'COUPLE_MARRIED_AFTER_RETIRE',
                'phases': phases,
                'get_budget_for_age': get_budget_for_age,
            }

        pre_mar_end = marriage_age - 1
        p1_label = (
            f"{current_age}歳〜{pre_mar_end}歳（結婚前年まで）"
            if pre_mar_end >= current_age
            else f"{current_age}歳（独身期間なし）"
        )
        p2_start = max(current_age, marriage_age)
        p2_label = (
            f"{p2_start}歳〜{retire_prev}歳（結婚〜退職前年）"
            if p2_start <= retire_prev
            else f"{p2_start}歳〜（退職前期間なし）"
        )
        p3_label = f"{retire_age}歳〜生涯（退職後）"

        phases = [
            {'key': 'phase1', 'field_name': 'exp_budget_phase1', 'label': p1_label, 'default': 50},
            {'key': 'phase2', 'field_name': 'exp_budget_phase2', 'label': p2_label, 'default': 30},
            {'key': 'phase3', 'field_name': 'exp_budget_phase3', 'label': p3_label, 'default': 10},
        ]

        def get_budget_for_age(age, exp_budgets):
            if age >= retire_age:
                return exp_budgets.get('phase3', 10.0)
            if age < marriage_age:
                return exp_budgets.get('phase1', 50.0)
            return exp_budgets.get('phase2', 30.0)

        return {
            'mode': 'COUPLE',
            'phases': phases,
            'get_budget_for_age': get_budget_for_age,
        }

    phases, get_budget_for_age = _build_single_or_late_couple_phases(
        current_age, retire_age, retire_prev
    )
    return {
        'mode': 'SINGLE',
        'phases': phases,
        'get_budget_for_age': get_budget_for_age,
    }


def calculate_child_annual_education_cost(child_age, jhs_type='PUBLIC', hs_type='PUBLIC', univ_type='NATIONAL'):
    """子どもの年齢と中学・高校・大学の区分に応じた年間教育費（万円）を返す"""
    if 4 <= child_age <= 6:
        return 18.5
    if 7 <= child_age <= 12:
        return 33.6
    if 13 <= child_age <= 15:
        return 156.0 if jhs_type == 'PRIVATE' else 54.2
    if 16 <= child_age <= 18:
        return 103.0 if hs_type == 'PRIVATE' else 59.8
    if child_age == 19:
        return 136.5 if univ_type == 'PRIVATE' else 81.8
    if 20 <= child_age <= 22:
        return 112.4 if univ_type == 'PRIVATE' else 53.6
    return 0.0


def calculate_disposable_income(gross_income):
    """130万円以上の年収（万円）に対して、区分別の税・社保負担率を差し引いた手取り額を返す"""
    if gross_income <= 0:
        return 0.0
    if gross_income <= 300:
        tax_rate = 0.196
    elif gross_income <= 400:
        tax_rate = 0.206
    elif gross_income <= 500:
        tax_rate = 0.214
    elif gross_income <= 600:
        tax_rate = 0.223
    elif gross_income <= 700:
        tax_rate = 0.241
    elif gross_income <= 800:
        tax_rate = 0.256
    elif gross_income <= 1000:
        tax_rate = 0.273
    elif gross_income <= 1200:
        tax_rate = 0.287
    else:
        tax_rate = 0.317
    return gross_income * (1.0 - tax_rate)


def calculate_individual_tax_and_disposable(gross_income):
    """個人の年収（万円）から（税・社保[万円], 手取り[万円]）を返す。130万円未満は税・社保1.3万円（13,000円）固定"""
    if gross_income <= 0:
        return 0.0, 0.0
    if gross_income < 130:
        tax_val = 1.3
        disposable_val = max(0.0, gross_income - tax_val)
        return tax_val, disposable_val
    disposable_val = calculate_disposable_income(gross_income)
    tax_val = gross_income - disposable_val
    return tax_val, disposable_val


def get_income_and_resident_tax_rates(gross_income):
    """年収（万円）に応じた（所得税率, 住民税率）を返す"""
    if gross_income < 130:
        return 0.0, 0.0
    if gross_income <= 500:
        return 0.05, 0.10
    if gross_income <= 600:
        return 0.10, 0.10
    if gross_income <= 1000:
        return 0.20, 0.10
    if gross_income <= 1200:
        return 0.23, 0.10
    return 0.33, 0.10


def calculate_disability_pension_annual(age, children_profiles):
    """40歳以降の障害年金（基本額83.17万円＋18歳以下の子ども加算）を計算する"""
    if age < 40:
        return 0.0
    amount = 83.17
    eligible_children = 0
    for child_prof in children_profiles:
        c_age = age - child_prof['birth_age']
        if 0 <= c_age <= 18:
            eligible_children += 1
    if eligible_children >= 1:
        amount += 23.93
    if eligible_children >= 2:
        amount += 23.93
    if eligible_children >= 3:
        amount += 7.98 * (eligible_children - 2)
    return amount


def calculate_custom_income_sequence(base_info):
    current_age = base_info['current_age']
    retire_age = base_info['retire_age']
    peak_age = int(base_info['peak_age'])

    if peak_age <= current_age: peak_age = current_age + 1
    if peak_age >= retire_age: peak_age = retire_age - 1

    inc_current = float(base_info['current_income'])
    inc_peak = float(base_info['peak_income'])
    inc_retire = float(base_info['retire_income'])

    final_incomes = {}
    for age in range(current_age, 101):
        if age >= retire_age:
            final_incomes[age] = 0.0
        elif age <= peak_age:
            ratio = (age - current_age) / (peak_age - current_age)
            final_incomes[age] = inc_current + (inc_peak - inc_current) * ratio
        else:
            ratio = (age - peak_age) / (retire_age - peak_age)
            final_incomes[age] = inc_peak + (inc_retire - inc_peak) * ratio

    return final_incomes


def calculate_insurance_annual_cost(age, gender, insurance_type, plan_type, coverage_amount, start_age):
    if not (start_age <= age < 65):
        return 0.0

    lookup_age = max(22, min(55, start_age))
    monthly_base = 0.0

    if insurance_type == 'LIFE':
        cov_key = 1500 if coverage_amount == 1500 else 500
        plan_key = 'WHOLE' if plan_type == 'WHOLE' else 'TERM'
        gender_key = 'FEMALE' if gender == 'FEMALE' else 'MALE'
        try:
            monthly_base = PREMIUM_TABLE['LIFE'][cov_key][plan_key][gender_key].get(lookup_age, 0.0)
        except KeyError:
            monthly_base = 0.0
    elif insurance_type == 'MEDICAL':
        gender_key = 'FEMALE' if gender == 'FEMALE' else 'MALE'
        try:
            monthly_base = PREMIUM_TABLE['MEDICAL']['WHOLE'][gender_key].get(lookup_age, 0.0)
        except KeyError:
            monthly_base = 0.0
    elif insurance_type == 'DISABILITY':
        gender_key = 'FEMALE' if gender == 'FEMALE' else 'MALE'
        try:
            monthly_base = PREMIUM_TABLE['DISABILITY'][gender_key].get(lookup_age, 0.0)
        except KeyError:
            monthly_base = 0.0

    return monthly_base * 12


def _parse_mc_p50_param(raw_val, expected_len):
    """クエリパラメータの mc_p50 (JSON配列文字列) を検証して整数リストに変換する"""
    if not raw_val:
        return None
    try:
        parsed = json.loads(raw_val)
        if not isinstance(parsed, list) or len(parsed) != expected_len:
            return None
        return [int(round(float(x))) for x in parsed]
    except (ValueError, TypeError, json.JSONDecodeError):
        return None


def _is_same_re_params(prev_state, invest_info, re_area):
    if not isinstance(prev_state, dict):
        return False
    return (
        float(prev_state.get('re_price', -1)) == float(invest_info['re_price'])
        and prev_state.get('re_area') == re_area
        and int(prev_state.get('re_start_age', -1)) == int(invest_info['re_start_age'])
        and int(prev_state.get('re_loan_term', -1)) == int(invest_info['re_loan_term'])
    )


def _is_same_inv_params(prev_state, invest_info):
    if not isinstance(prev_state, dict):
        return False
    return (
        float(prev_state.get('monthly_investment', -1.0)) == float(invest_info['monthly_investment'])
        and int(prev_state.get('investment_start_age', -1)) == int(invest_info['investment_start_age'])
        and int(prev_state.get('investment_end_age', -1)) == int(invest_info['investment_end_age'])
        and float(prev_state.get('nisa_yield', -1.0)) == float(invest_info['nisa_yield'])
    )


def _build_re_mc_bundle(
    base_info, family_info, d, accidents, exp_budgets, invest_info, insurance_info, ages, is_dead_flags
):
    """指定された invest_info に基づき、不動産投資前の資産推移と、不動産投資合算後の5,000回MC分布を返す"""
    num_sim_years = len(ages)
    re_area = invest_info['re_area'] if invest_info['re_area'] in AREA_MC_CONFIG else 'B'
    area_label = AREA_MC_CONFIG[re_area]['label']

    no_re_invest_info = dict(invest_info)
    no_re_invest_info['re_price'] = 0.0
    no_re_invest_info['re_down_payment'] = 0.0

    (
        no_re_assets, _, _, _, _, _, _, _, _, _, _, _, _, _
    ) = run_simulation(
        base_info, family_info, d, 'NISA_ONLY', accidents, exp_budgets, no_re_invest_info, insurance_info
    )

    if invest_info['monthly_investment'] > 0:
        mc_nisa_no_re = run_nisa_mc_simulation(
            ages=ages,
            base_assets=no_re_assets,
            inv_start=invest_info['investment_start_age'],
            inv_end=invest_info['investment_end_age'],
            monthly_inv=invest_info['monthly_investment'],
            deterministic_nisa_yield_pct=invest_info['nisa_yield'],
            is_dead_flags=is_dead_flags,
            n_trials=5000,
        )
        nisa_base_assets = (
            [float(x) for x in mc_nisa_no_re['mc_p50']]
            if mc_nisa_no_re.get('mc_p50')
            else [float(x) for x in no_re_assets]
        )
    else:
        nisa_base_assets = [float(x) for x in no_re_assets]

    before_re_assets = [round(float(v)) for v in nisa_base_assets]
    before_re_label = (
        f"(積立:{invest_info['monthly_investment']}万円/月・不動産前)"
        if invest_info['monthly_investment'] > 0
        else "(不動産投資前)"
    )

    re_start_idx = max(0, min(num_sim_years, invest_info['re_start_age'] - base_info['current_age']))
    death_50_start_idx = max(0, 50 - base_info['current_age'])

    mc_re = get_re_mc_simulation(
        area_key=re_area,
        re_price=invest_info['re_price'],
        re_down_payment=0.0,
        re_loan_term=invest_info['re_loan_term'],
        num_sim_years=num_sim_years,
        re_start_idx=re_start_idx,
        re_interest_rate=0.02,
        inflation_rate=0.02,
        is_vacancy_accident=('VACANCY' in accidents),
        is_death_50_accident=('ACCIDENT_DEATH_50' in accidents),
        death_50_start_idx=death_50_start_idx,
    )

    re_cf_p10 = [round(float(v)) for v in mc_re['p10']]
    re_cf_p50 = [round(float(v)) for v in mc_re['p50']]
    re_cf_p90 = [round(float(v)) for v in mc_re['p90']]

    property_prices = [round(float(v), 1) for v in mc_re.get('property_prices', [0.0] * num_sim_years)]
    property_prices_low_drop = [
        round(float(v), 1) for v in mc_re.get('property_prices_low_drop', property_prices)
    ]
    property_prices_mid_drop = [
        round(float(v), 1) for v in mc_re.get('property_prices_mid_drop', property_prices)
    ]
    property_prices_high_drop = [
        round(float(v), 1) for v in mc_re.get('property_prices_high_drop', property_prices)
    ]
    price_drop_rates_pct = mc_re.get('price_drop_rates_pct', {'low': 0.8, 'mid': 1.5, 'high': 2.8})

    loan_balance = [round(float(v), 1) for v in mc_re.get('loan_balance', mc_re.get('loan_bal_p50', [0.0] * num_sim_years))]
    loan_bal_p10 = [round(float(v), 1) for v in mc_re.get('loan_bal_p10', loan_balance)]
    loan_bal_p50 = [round(float(v), 1) for v in mc_re.get('loan_bal_p50', loan_balance)]
    loan_bal_p90 = [round(float(v), 1) for v in mc_re.get('loan_bal_p90', loan_balance)]

    re_equity_low_drop = [round(float(v), 1) for v in mc_re.get('re_equity_low_drop', [0.0] * num_sim_years)]
    re_equity_mid_drop = [round(float(v), 1) for v in mc_re.get('re_equity_mid_drop', [0.0] * num_sim_years)]
    re_equity_high_drop = [round(float(v), 1) for v in mc_re.get('re_equity_high_drop', [0.0] * num_sim_years)]

    re_equity_p10 = [round(float(v), 1) for v in mc_re.get('re_equity_p10', re_equity_high_drop)]
    re_equity_p50 = [round(float(v), 1) for v in mc_re.get('re_equity_p50', re_equity_mid_drop)]
    re_equity_p90 = [round(float(v), 1) for v in mc_re.get('re_equity_p90', re_equity_low_drop)]

    cum_re_cf_p10, cum_re_cf_p50, cum_re_cf_p90 = [], [], []
    cf_matrix = mc_re.get('cf_matrix', None)
    if cf_matrix is not None and len(cf_matrix) > 0:
        cf_arr = np.asarray(cf_matrix, dtype=float)
        if cf_arr.ndim == 2 and cf_arr.shape[1] >= num_sim_years:
            cum_arr = np.cumsum(cf_arr[:, :num_sim_years], axis=1)
            p10_arr, p50_arr, p90_arr = np.percentile(cum_arr, [10, 50, 90], axis=0)
            cum_re_cf_p10 = [round(float(v)) for v in p10_arr]
            cum_re_cf_p50 = [round(float(v)) for v in p50_arr]
            cum_re_cf_p90 = [round(float(v)) for v in p90_arr]

    if len(cum_re_cf_p50) == num_sim_years and invest_info['re_price'] > 0:
        mc_p50_rounded = [round(max(0.0, float(nisa_base_assets[i]) + float(cum_re_cf_p50[i]))) for i in range(num_sim_years)]
        mc_p10_rounded = [round(max(0.0, float(nisa_base_assets[i]) + float(cum_re_cf_p10[i]))) for i in range(num_sim_years)]
        mc_p90_rounded = [round(max(0.0, float(nisa_base_assets[i]) + float(cum_re_cf_p90[i]))) for i in range(num_sim_years)]
    else:
        mc_p50_rounded = list(before_re_assets)
        mc_p10_rounded = list(before_re_assets)
        mc_p90_rounded = list(before_re_assets)

    total_re_cf = sum(mc_re['p50']) if invest_info['re_price'] > 0 else 0.0
    curr_label = f"(物件:{invest_info['re_price']}万/エリア{re_area}:{area_label})"

    return {
        're_area': re_area,
        'area_label': area_label,
        'curr_label': curr_label,
        'before_re_assets': before_re_assets,
        'before_re_label': before_re_label,
        'mc_p10': mc_p10_rounded,
        'mc_p50': mc_p50_rounded,
        'mc_p90': mc_p90_rounded,
        're_cf_p10': re_cf_p10,
        're_cf_p50': re_cf_p50,
        're_cf_p90': re_cf_p90,
        'cum_re_cf_p10': cum_re_cf_p10,
        'cum_re_cf_p50': cum_re_cf_p50,
        'cum_re_cf_p90': cum_re_cf_p90,
        'property_prices': property_prices,
        'property_prices_low_drop': property_prices_low_drop,
        'property_prices_mid_drop': property_prices_mid_drop,
        'property_prices_high_drop': property_prices_high_drop,
        'price_drop_rates_pct': price_drop_rates_pct,
        'loan_balance': loan_balance,
        'loan_bal_p10': loan_bal_p10,
        'loan_bal_p50': loan_bal_p50,
        'loan_bal_p90': loan_bal_p90,
        're_equity_low_drop': re_equity_low_drop,
        're_equity_mid_drop': re_equity_mid_drop,
        're_equity_high_drop': re_equity_high_drop,
        're_equity_p10': re_equity_p10,
        're_equity_p50': re_equity_p50,
        're_equity_p90': re_equity_p90,
        'total_re_cf': round(float(total_re_cf)),
    }


def run_simulation(base_info, family_info, d, strategy, accidents, exp_budgets, invest_info, insurance_info):
    assets, annual_exps, gross_incomes, total_spendings = [], [], [], []
    food_costs, utility_costs, housing_costs, transport_costs, child_costs_list, other_costs = [], [], [], [], [], []
    tax_and_insurance_costs = []
    cumulative_gross_incomes = []
    cumulative_exps = []

    cash_balance = 200.0
    nisa_balance = 0.0

    running_total_gross = 0.0
    running_total_exps = 0.0

    current_age = base_info['current_age']
    retire_age = base_info['retire_age']
    gender = base_info.get('gender', 'MALE')
    retirement_pay = 1500

    inv_start = invest_info['investment_start_age']
    inv_end = invest_info['investment_end_age']
    monthly_inv = invest_info['monthly_investment']
    nisa_yield_base = invest_info['nisa_yield'] / 100

    re_price = float(invest_info.get('re_price', 0.0))
    re_start_age = int(invest_info.get('re_start_age', 35))
    re_loan_term = int(invest_info.get('re_loan_term', 30))
    re_area = invest_info.get('re_area', 'B')
    re_interest_rate = 0.025

    area_params = {
        'A': {'yield': 0.040, 'vacancy': 0.03, 'rent_drop': 0.003},
        'B': {'yield': 0.050, 'vacancy': 0.05, 'rent_drop': 0.005},
        'C': {'yield': 0.060, 'vacancy': 0.07, 'rent_drop': 0.005},
        'D': {'yield': 0.070, 'vacancy': 0.09, 'rent_drop': 0.007},
        'E': {'yield': 0.085, 'vacancy': 0.13, 'rent_drop': 0.008},
        'F': {'yield': 0.120, 'vacancy': 0.20, 'rent_drop': 0.010},
    }
    selected_area = area_params.get(re_area, area_params['B'])
    gross_yield = selected_area['yield']
    vacancy_rate = selected_area['vacancy']
    rent_drop_rate = selected_area['rent_drop']

    loan_principal = max(0.0, re_price)
    annual_repayment = 0.0
    if loan_principal > 0 and re_loan_term > 0:
        compound_factor = (1 + re_interest_rate) ** re_loan_term
        annual_repayment = loan_principal * (re_interest_rate * compound_factor) / (compound_factor - 1)

    is_married = (family_info.get('marriage_status') == 'MARRIED')
    user_marriage_age = int(family_info.get('user_marriage_age') or 0)
    child_count = int(family_info.get('child_count') or 0)

    has_children = child_count > 0
    is_currently_married_with_children = is_married and has_children
    life_coverage_amount = 1500 if is_currently_married_with_children else 500

    has_life = insurance_info.get('has_life_ins') == 'true'
    life_plan = insurance_info.get('life_ins_plan', 'TERM')
    life_start_age = int(insurance_info.get('life_ins_start_age', current_age) or current_age)

    has_med = insurance_info.get('has_medical_ins') == 'true'
    med_plan = insurance_info.get('medical_ins_plan', 'WHOLE')
    med_start_age = int(insurance_info.get('medical_ins_start_age', current_age) or current_age)

    has_dis = insurance_info.get('has_disability_ins') == 'true'
    dis_start_age = int(insurance_info.get('disability_ins_start_age', current_age) or current_age)

    career_incomes = calculate_custom_income_sequence(base_info)
    is_employee = (family_info.get('spouse_job_type') == 'EMPLOYEE')
    spouse_income_base = float(family_info.get('spouse_income') or 0) if is_employee else 0.0

    children_profiles = []
    for c in range(1, child_count + 1):
        age_val = family_info.get(f'child_birth_age_{c}')
        if age_val is not None and str(age_val) != '':
            children_profiles.append({
                'birth_age': int(age_val),
                'jhs': family_info.get(f'child_jhs_{c}', 'PUBLIC'),
                'hs': family_info.get(f'child_hs_{c}', 'PUBLIC'),
                'univ': family_info.get(f'child_univ_{c}', 'NATIONAL'),
            })

    exp_phase_cfg = _build_exp_phase_config(base_info, family_info)
    get_budget_for_age = exp_phase_cfg['get_budget_for_age']

    X_max = 100 - current_age
    if X_max <= 0: X_max = 1

    is_dead = False
    has_disability_accident = 'ACCIDENT_DISABILITY_40' in accidents
    has_death_50_accident = 'ACCIDENT_DEATH_50' in accidents

    ages_list = list(range(current_age, 101))

    raw_food_dict = {}
    raw_utility_dict = {}

    temp_is_dead = False
    for age in ages_list:
        if has_death_50_accident and age >= 50:
            temp_is_dead = True
        is_disabled_now = has_disability_accident and (age >= 40)
        has_spouse_now = is_married and (age >= user_marriage_age)
        spouse_can_work = has_spouse_now and (age < retire_age)

        if not temp_is_dead:
            if age < retire_age:
                if is_disabled_now:
                    g_pay = 0.0
                elif 'ACCIDENT_CANCER_45' in accidents and 45 <= age <= 47:
                    g_pay = 0.0
                else:
                    g_pay = career_incomes[age]
            else:
                g_pay = 0.0
        else:
            g_pay = 0.0

        pens = 0.0
        if not temp_is_dead:
            if is_disabled_now:
                pens = calculate_disability_pension_annual(age, children_profiles)
                if age >= 65 and has_spouse_now:
                    pens += 50.0
            elif age >= 65:
                pens = 150.0
                if has_spouse_now:
                    pens += 50.0
        elif temp_is_dead and has_spouse_now and age >= 65:
            pens = 100.0

        re_cf = 0.0
        if strategy == 'REAL_ESTATE' and age >= re_start_age and re_price > 0:
            re_el = age - re_start_age
            r_inc = re_price * gross_yield * ((1.0 - rent_drop_rate) ** re_el) * (1.0 - vacancy_rate)
            if 'VACANCY' in accidents: r_inc *= 0.5
            m_tax = r_inc * 0.12
            if has_death_50_accident and age >= 50:
                rep = 0.0
            else:
                rep = annual_repayment if re_el < re_loan_term else 0.0
            nom_cf = r_inc - m_tax - rep
            re_cf = nom_cf * ((1.0 / 1.02) ** re_el)

        s_pay_for_graph = (spouse_income_base if spouse_can_work else 0.0)
        tot_spend_gross = g_pay + s_pay_for_graph + pens + max(0.0, re_cf)
        if age == retire_age and not temp_is_dead and not is_disabled_now:
            tot_spend_gross += retirement_pay

        act_child = 0
        for child_prof in children_profiles:
            c_age = age - child_prof['birth_age']
            if 0 <= c_age <= 22:
                act_child += 1

        h_size = 1 + (1 if has_spouse_now else 0) + act_child
        if temp_is_dead: h_size = max(1, h_size - 1)

        food_m = 0.62 if h_size == 1 else (1.09 if h_size == 2 else (
            1.27 if h_size == 3 else (1.43 if h_size == 4 else (1.55 if h_size == 5 else 1.70))))
        util_m = 0.66 if h_size == 1 else (1.12 if h_size == 2 else (
            1.26 if h_size == 3 else (1.36 if h_size == 4 else (1.49 if h_size == 5 else 1.66))))

        X_yen = tot_spend_gross * 10000
        raw_food_dict[age] = (((0.0057226 * X_yen + 38821) * 12) / 10000) * food_m
        raw_utility_dict[age] = (((0.0007446 * X_yen + 19904) * 12) / 10000) * util_m

    for age in ages_list:
        if has_death_50_accident and age >= 50:
            is_dead = True

        is_disabled = has_disability_accident and (age >= 40)

        exp_budget = float(get_budget_for_age(age, exp_budgets))

        life_cost = calculate_insurance_annual_cost(age, gender, 'LIFE', life_plan, life_coverage_amount,
                                                    life_start_age) if (has_life and not is_dead) else 0.0
        med_cost = calculate_insurance_annual_cost(age, gender, 'MEDICAL', med_plan, 0, med_start_age) if (
                    has_med and not is_dead) else 0.0
        dis_cost = calculate_insurance_annual_cost(age, gender, 'DISABILITY', 'TERM', 0, dis_start_age) if (
                    has_dis and not is_dead and not is_disabled) else 0.0

        insurance_cost_annual = (life_cost + med_cost + dis_cost) / 10000.0

        if inv_start <= age < inv_end and not is_dead:
            nisa_balance += (monthly_inv * 12)

        if age >= inv_start:
            inv_elapsed_years = age - inv_start
            effective_nisa_yield = nisa_yield_base * ((1.0 / 1.02) ** inv_elapsed_years)
        else:
            effective_nisa_yield = nisa_yield_base

        nisa_balance += nisa_balance * effective_nisa_yield

        net_re_cashflow = 0.0
        if strategy == 'REAL_ESTATE' and age >= re_start_age and re_price > 0:
            re_elapsed_years = age - re_start_age
            rental_income = re_price * gross_yield * ((1.0 - rent_drop_rate) ** re_elapsed_years) * (1.0 - vacancy_rate)

            if 'VACANCY' in accidents:
                rental_income *= 0.5

            maint_and_tax = rental_income * 0.12
            if has_death_50_accident and age >= 50:
                repayment = 0.0
            else:
                repayment = annual_repayment if re_elapsed_years < re_loan_term else 0.0
            nominal_re_cashflow = rental_income - maint_and_tax - repayment

            re_inflation_deflator = (1.0 / 1.02) ** re_elapsed_years
            net_re_cashflow = nominal_re_cashflow * re_inflation_deflator

        has_spouse_now = is_married and (age >= user_marriage_age)
        spouse_can_work = has_spouse_now and (age < retire_age)

        child_costs = 0.0
        active_child_count = 0
        child_ages_this_year = []
        for child_prof in children_profiles:
            child_age = age - child_prof['birth_age']
            if 0 <= child_age <= 22:
                active_child_count += 1
                child_ages_this_year.append(child_age)
                child_costs += calculate_child_annual_education_cost(
                    child_age=child_age,
                    jhs_type=child_prof['jhs'],
                    hs_type=child_prof['hs'],
                    univ_type=child_prof['univ'],
                )

        gross_pay = 0.0
        spouse_income = 0.0
        pension = 0.0
        tax_and_insurance_val = 0.0

        if not is_dead:
            if age < retire_age:
                if is_disabled:
                    gross_pay = 0.0
                elif 'ACCIDENT_CANCER_45' in accidents and 45 <= age <= 47:
                    gross_pay = 0.0
                else:
                    gross_pay = career_incomes[age]

                if spouse_can_work:
                    spouse_income = spouse_income_base

                tax_user, disposable_user = calculate_individual_tax_and_disposable(gross_pay)
                tax_spouse, disposable_spouse = calculate_individual_tax_and_disposable(spouse_income)

                primary_income = gross_pay if gross_pay >= spouse_income else spouse_income
                inc_rate, res_rate = get_income_and_resident_tax_rates(primary_income)

                dependent_tax_reduction = 0.0
                for c_age in child_ages_this_year:
                    if 16 <= c_age <= 18:
                        dependent_tax_reduction += (inc_rate * 38.0 + res_rate * 33.0)
                    elif 19 <= c_age <= 22:
                        dependent_tax_reduction += (inc_rate * 63.0 + res_rate * 45.0)

                raw_total_tax = tax_user + tax_spouse
                actual_reduction = min(raw_total_tax, dependent_tax_reduction)

                tax_and_insurance_val = raw_total_tax - actual_reduction
                disposable_total = (disposable_user + disposable_spouse) + actual_reduction
                net_income = disposable_total - insurance_cost_annual
            else:
                net_income = -insurance_cost_annual
        else:
            if spouse_can_work:
                spouse_income = spouse_income_base
                tax_spouse, disposable_spouse = calculate_individual_tax_and_disposable(spouse_income)

                inc_rate, res_rate = get_income_and_resident_tax_rates(spouse_income)
                dependent_tax_reduction = 0.0
                for c_age in child_ages_this_year:
                    if 16 <= c_age <= 18:
                        dependent_tax_reduction += (inc_rate * 38.0 + res_rate * 33.0)
                    elif 19 <= c_age <= 22:
                        dependent_tax_reduction += (inc_rate * 63.0 + res_rate * 45.0)

                actual_reduction = min(tax_spouse, dependent_tax_reduction)
                tax_and_insurance_val = tax_spouse - actual_reduction
                net_income = disposable_spouse + actual_reduction
            else:
                spouse_income = 0.0
                net_income = 0.0

        if not is_dead:
            if is_disabled:
                pension = calculate_disability_pension_annual(age, children_profiles)
                if age >= 65 and has_spouse_now:
                    pension += 50.0
            elif age >= 65:
                pension = 150.0
                if has_spouse_now:
                    pension += 50.0
        elif is_dead and has_spouse_now and age >= 65:
            pension = 100.0

        income_for_spending = net_income + pension + net_re_cashflow
        actual_income = income_for_spending

        if is_dead:
            graph_gross_pay = (spouse_income_base if spouse_can_work else 0.0)
        else:
            graph_gross_pay = gross_pay + (spouse_income_base if spouse_can_work else 0.0)
            if age == retire_age and not is_disabled:
                actual_income += retirement_pay

        graph_pension_rental = pension + max(0.0, net_re_cashflow)

        total_annual_gross_for_spending = graph_gross_pay + graph_pension_rental
        this_year_gross = total_annual_gross_for_spending + (
            retirement_pay if (age == retire_age and not is_dead and not is_disabled) else 0)
        gross_incomes.append(round(this_year_gross))

        running_total_gross += this_year_gross
        cumulative_gross_incomes.append(round(running_total_gross))

        household_size = 1 + (1 if has_spouse_now else 0) + active_child_count
        if is_dead:
            household_size = max(1, household_size - 1)

        housing_val = 85.01 if household_size == 1 else (
            118.58 if household_size == 2 else (151.22 if household_size == 3 else 190.31))

        food_m = 0.62 if household_size == 1 else (1.09 if household_size == 2 else (
            1.27 if household_size == 3 else (1.43 if household_size == 4 else (1.55 if household_size == 5 else 1.70))))
        util_m = 0.66 if household_size == 1 else (1.12 if household_size == 2 else (
            1.26 if household_size == 3 else (1.36 if household_size == 4 else (1.49 if household_size == 5 else 1.66))))
        trans_m = 0.57 if household_size == 1 else (1.02 if household_size == 2 else (
            1.28 if household_size == 3 else (1.45 if household_size == 4 else (1.58 if household_size == 5 else 1.70))))
        other_m = 0.74 if household_size == 1 else (1.01 if household_size == 2 else (
            1.19 if household_size == 3 else (1.36 if household_size == 4 else (1.50 if household_size == 5 else 1.63))))

        if age == retire_age and (retire_age + 1) in raw_food_dict:
            food_val = raw_food_dict[retire_age + 1]
            utility_val = raw_utility_dict[retire_age + 1]
        else:
            food_val = raw_food_dict[age]
            utility_val = raw_utility_dict[age]

        X_yen = total_annual_gross_for_spending * 10000
        transport_val = (((0.0045185 * X_yen + 10167) * 12) / 10000) * trans_m
        other_val = (((0.00462044 * X_yen + 20064) * 12) / 10000) * other_m

        if age < retire_age:
            other_val *= 0.85

        additional_medical_cost = 0.0
        if 'ACCIDENT_CANCER_45' in accidents:
            if age == 45:
                additional_medical_cost += 661890 / 10000.0
            elif age in [46, 47]:
                additional_medical_cost += 532800 / 10000.0

        if has_disability_accident and age == 40:
            additional_medical_cost += 8.443

        funeral_cost = 0.0
        if has_death_50_accident and age == 50:
            funeral_cost = 1185000 / 10000.0

        insurance_payout = 0.0
        if has_life and has_death_50_accident and age == 50:
            if not is_married or (is_married and not has_children):
                insurance_payout += 500.0
            elif is_married and has_children:
                insurance_payout += 1500.0

        if 'ACCIDENT_CANCER_45' in accidents and not is_dead:
            if has_med:
                if age == 45:
                    insurance_payout += 600000 / 10000.0
                elif age in [46, 47]:
                    insurance_payout += 700000 / 10000.0
            if has_dis:
                if age == 45:
                    insurance_payout += 100.0
                elif age in [46, 47]:
                    insurance_payout += 120.0

        if has_disability_accident and not is_dead:
            if has_med and age == 40:
                insurance_payout += 20.0
            if has_dis:
                if age == 40:
                    insurance_payout += 100.0
                elif 41 <= age < 65:
                    insurance_payout += 120.0

        tax_and_insurance_costs.append(round(tax_and_insurance_val))
        food_costs.append(round(food_val))
        utility_costs.append(round(utility_val))
        housing_costs.append(round(housing_val))
        transport_costs.append(round(transport_val))
        child_costs_list.append(round(child_costs))
        other_costs.append(round(other_val))

        current_total_spending = tax_and_insurance_val + food_val + utility_val + housing_val + transport_val + child_costs + other_val + exp_budget + additional_medical_cost + funeral_cost
        total_spendings.append(round(current_total_spending))

        consumption_spending = food_val + utility_val + housing_val + transport_val + child_costs + other_val + exp_budget + additional_medical_cost + funeral_cost

        cash_balance += (actual_income + insurance_payout - consumption_spending)

        if cash_balance < 0:
            nisa_balance += cash_balance
            cash_balance = 0.0
            if nisa_balance < 0:
                nisa_balance = 0.0

        temp_assets = cash_balance + nisa_balance
        if temp_assets < 0: temp_assets = 0

        years_passed = age - current_age
        weight = (X_max - years_passed) / X_max if age < 100 else 0.0
        inflation_deflator = (1.0 / 1.02) ** years_passed

        inflated_exp_point = exp_budget * inflation_deflator
        this_year_exp = inflated_exp_point * weight if (
                temp_assets > 0 or actual_income >= consumption_spending) else 0.0

        assets.append(round(temp_assets))
        annual_exps.append(round(this_year_exp, 1))

        running_total_exps += this_year_exp
        cumulative_exps.append(round(running_total_exps, 1))

    return (
        assets, annual_exps, gross_incomes, total_spendings,
        food_costs, utility_costs, housing_costs, transport_costs,
        child_costs_list, other_costs, tax_and_insurance_costs,
        cumulative_gross_incomes, cumulative_exps, nisa_balance
    )


def _extract_exp_budgets(d, exp_phase_cfg):
    """フォームデータ d と世帯区分設定から exp_budgets 辞書を生成する"""
    budgets = {
        'phase1': float(d.get('exp_budget_phase1') if d.get('exp_budget_phase1') is not None else 50),
        'phase2': float(d.get('exp_budget_phase2') if d.get('exp_budget_phase2') is not None else 30),
        'phase3': float(d.get('exp_budget_phase3') if d.get('exp_budget_phase3') is not None else 10),
    }
    if len(exp_phase_cfg['phases']) >= 4:
        budgets['phase4'] = float(d.get('exp_budget_phase4') if d.get('exp_budget_phase4') is not None else 10)
    return budgets


def step1_view(request, default_barrier=None, default_mode=None):
    exp_config = get_experiment_config(request, default_barrier=default_barrier, default_mode=default_mode)
    form = Step1Form(request.POST or None)
    if request.method == 'POST' and form.is_valid():
        request.session['base_info'] = form.cleaned_data
        record_operation_log(request, 'step1_submit')
        return redirect(exp_config['url_family_plan'])
    record_operation_log(request, 'step1_view')
    return render(request, 'simulation/step1.html', {'form': form, **exp_config})


def family_plan_view(request, default_barrier=None, default_mode=None):
    exp_config = get_experiment_config(request, default_barrier=default_barrier, default_mode=default_mode)
    if 'base_info' not in request.session:
        record_operation_log(request, 'family_plan_redirect_step1')
        return redirect(exp_config['url_step1'])
    base_info = request.session.get('base_info', {})
    form = FamilyPlanForm(request.POST or None)
    if request.method == 'POST' and form.is_valid():
        family_data = form.cleaned_data
        child_count = int(request.POST.get('child_count') or 0)
        family_data['child_count'] = child_count
        default_birth_age = family_data.get('user_marriage_age') or base_info.get('current_age', 30)
        for i in range(1, child_count + 1):
            raw_birth = request.POST.get(f'child_birth_age_{i}')
            family_data[f'child_birth_age_{i}'] = raw_birth if (raw_birth is not None and raw_birth != '') else default_birth_age
            family_data[f'child_jhs_{i}'] = request.POST.get(f'child_jhs_{i}', 'PUBLIC')
            family_data[f'child_hs_{i}'] = request.POST.get(f'child_hs_{i}', 'PUBLIC')
            family_data[f'child_univ_{i}'] = request.POST.get(f'child_univ_{i}', 'NATIONAL')
        request.session['family_info'] = family_data
        record_operation_log(request, 'family_plan_submit')
        return redirect(exp_config['url_dashboard'])
    record_operation_log(request, 'family_plan_view')
    return render(request, 'simulation/family_plan.html', {'form': form, 'base_info': base_info, **exp_config})


def investment_plan_view(request, default_barrier=None, default_mode=None):
    """金融投資を設定し、その場でシミュレーション結果（5,000回ランダム利回り試算含む）を確認できる画面のビュー"""
    exp_config = get_experiment_config(request, default_barrier=default_barrier, default_mode=default_mode)
    if 'base_info' not in request.session:
        record_operation_log(request, 'investment_plan_redirect_step1')
        return redirect(exp_config['url_step1'])
    base_info = request.session.get('base_info')
    family_info = request.session.get('family_info') or {}

    try:
        invest_info = {
            'investment_start_age': int(request.GET.get('investment_start_age', 30)),
            'investment_end_age': int(request.GET.get('investment_end_age', 60)),
            'monthly_investment': float(request.GET.get('monthly_investment', 0.0)),
            'nisa_yield': float(request.GET.get('nisa_yield', 0.0)),
            're_price': float(request.GET.get('re_price', 0.0)),
            're_start_age': int(request.GET.get('re_start_age', 35)),
            're_down_payment': 0.0,
            're_loan_term': int(request.GET.get('re_loan_term', 30)),
            're_area': request.GET.get('re_area', 'B'),
        }
    except ValueError:
        invest_info = {
            'investment_start_age': 30, 'investment_end_age': 60,
            'monthly_investment': 0.0, 'nisa_yield': 0.0,
            're_price': 0.0, 're_start_age': 35, 're_down_payment': 0.0, 're_loan_term': 30, 're_area': 'B',
        }

    current_age = base_info.get('current_age', 25)
    insurance_info = {
        'has_life_ins': request.GET.get('has_life_ins', 'false'),
        'life_ins_plan': request.GET.get('life_ins_plan', 'TERM'),
        'life_ins_start_age': int(request.GET.get('life_ins_start_age', current_age) or current_age),
        'has_medical_ins': request.GET.get('has_medical_ins', 'false'),
        'medical_ins_plan': request.GET.get('medical_ins_plan', 'WHOLE'),
        'medical_ins_start_age': int(request.GET.get('medical_ins_start_age', current_age) or current_age),
        'has_disability_ins': request.GET.get('has_disability_ins', 'false'),
        'disability_ins_start_age': int(request.GET.get('disability_ins_start_age', current_age) or current_age),
    }

    exp_phase_cfg = _build_exp_phase_config(base_info, family_info)

    form = Step2Form(request.GET or None)
    d = {}
    if form.is_valid():
        d = form.cleaned_data
    else:
        for field_name, field in form.fields.items():
            val = request.GET.get(field_name)
            if val is not None and val != '':
                try:
                    d[field_name] = float(val) if isinstance(field.initial, float) else int(val)
                except ValueError:
                    d[field_name] = field.initial
            else:
                d[field_name] = field.initial

    ages = list(range(base_info['current_age'], 101))
    accidents = request.GET.getlist('accidents') or []
    strategy = 'REAL_ESTATE' if invest_info['re_price'] > 0 else 'NISA_ONLY'

    exp_budgets = _extract_exp_budgets(d, exp_phase_cfg)

    (
        assets, exps, gross_incomes, spendings, food, util, housing, transport,
        child, other, tax, cumulative_gross, cumulative_exps, final_nisa_balance
    ) = run_simulation(base_info, family_info, d, strategy, accidents, exp_budgets, invest_info, insurance_info)

    has_death_50 = 'ACCIDENT_DEATH_50' in accidents
    is_dead_flags = [(has_death_50 and a >= 50) for a in ages]

    mc_nisa = run_nisa_mc_simulation(
        ages=ages,
        base_assets=assets,
        inv_start=invest_info['investment_start_age'],
        inv_end=invest_info['investment_end_age'],
        monthly_inv=invest_info['monthly_investment'],
        deterministic_nisa_yield_pct=invest_info['nisa_yield'],
        is_dead_flags=is_dead_flags,
        n_trials=5000,
    )

    mc_p10_rounded = [round(float(x)) for x in mc_nisa.get('mc_p10', [])] if mc_nisa.get('mc_p10') else list(assets)
    mc_p50_rounded = [round(float(x)) for x in mc_nisa.get('mc_p50', [])] if mc_nisa.get('mc_p50') else list(assets)
    mc_p90_rounded = [round(float(x)) for x in mc_nisa.get('mc_p90', [])] if mc_nisa.get('mc_p90') else list(assets)

    curr_label = f"(積立:{invest_info['monthly_investment']}万円/月)"
    has_previous = False
    prev_assets, prev_label = [], ''

    prev_inv_state = request.session.get('inv_comparison_state')
    if isinstance(prev_inv_state, dict) and len(prev_inv_state.get('assets', [])) == len(ages):
        if not _is_same_inv_params(prev_inv_state, invest_info):
            prev_assets = list(prev_inv_state['assets'])
            prev_label = prev_inv_state.get('label', '(前回)')
            has_previous = True

    if not _is_same_inv_params(prev_inv_state, invest_info):
        request.session['inv_comparison_state'] = {
            'monthly_investment': float(invest_info['monthly_investment']),
            'investment_start_age': int(invest_info['investment_start_age']),
            'investment_end_age': int(invest_info['investment_end_age']),
            'nisa_yield': float(invest_info['nisa_yield']),
            'assets': list(mc_p50_rounded),
            'label': curr_label,
        }
        request.session.modified = True

    total_invested_principal = 0.0
    inv_start = invest_info['investment_start_age']
    inv_end = invest_info['investment_end_age']
    monthly_inv = invest_info['monthly_investment']
    nisa_yield_val = invest_info['nisa_yield']

    for a in ages:
        if inv_start <= a < inv_end:
            total_invested_principal += (monthly_inv * 12)

    if monthly_inv > 0 and nisa_yield_val > 0:
        cumulative_investment_profit = max(0.0, final_nisa_balance - total_invested_principal)
    else:
        cumulative_investment_profit = 0.0

    cum_p10_raw = mc_nisa.get('cum_profit_p10') or []
    cum_p50_raw = mc_nisa.get('cum_profit_p50') or []
    cum_p90_raw = mc_nisa.get('cum_profit_p90') or []

    final_profit_p10 = round(float(cum_p10_raw[-1])) if cum_p10_raw else 0
    final_profit_p50 = round(float(cum_p50_raw[-1])) if cum_p50_raw else round(cumulative_investment_profit)
    final_profit_p90 = round(float(cum_p90_raw[-1])) if cum_p90_raw else 0

    event_name = 'investment_plan_simulate' if 'monthly_investment' in request.GET else 'investment_plan_view'
    record_operation_log(request, event_name)

    context = {
        **exp_config,
        'form': form,
        'base_info': base_info,
        'invest_info': invest_info,
        'inv_start_age': int(inv_start),
        'inv_end_age': int(inv_end),
        'post_start_age': int(inv_end) + 1,
        'exp_budgets': exp_budgets,
        'ages': json.dumps(ages),
        'assets': json.dumps(mc_p50_rounded),
        'mc_p10': json.dumps(mc_p10_rounded),
        'mc_p50': json.dumps(mc_p50_rounded),
        'mc_p90': json.dumps(mc_p90_rounded),
        'yearly_profit_p10': json.dumps(mc_nisa['yearly_profit_p10']),
        'yearly_profit_p50': json.dumps(mc_nisa['yearly_profit_p50']),
        'yearly_profit_p90': json.dumps(mc_nisa['yearly_profit_p90']),
        'cum_profit_p10': json.dumps(cum_p10_raw),
        'cum_profit_p50': json.dumps(cum_p50_raw),
        'cum_profit_p90': json.dumps(cum_p90_raw),
        'det_yearly_profit': json.dumps(mc_nisa['det_yearly_profit']),
        'det_cum_profit': json.dumps(mc_nisa['det_cum_profit']),
        'prev_assets': json.dumps(prev_assets),
        'curr_label': curr_label,
        'prev_label': prev_label,
        'has_previous': has_previous,
        'total_invested_principal': round(total_invested_principal),
        'cumulative_investment_profit': round(cumulative_investment_profit),
        'final_profit_p10': final_profit_p10,
        'final_profit_p50': final_profit_p50,
        'final_profit_p90': final_profit_p90,
    }
    return render(request, 'simulation/investment_plan.html', context)


def real_estate_plan_view(request, default_barrier=None, default_mode=None):
    """不動産投資を設定し、金融投資結果に不動産投資結果がプラスされた5,000回モンテカルロ結果を確認できる画面のビュー"""
    exp_config = get_experiment_config(request, default_barrier=default_barrier, default_mode=default_mode)
    if 'base_info' not in request.session:
        record_operation_log(request, 'real_estate_plan_redirect_step1')
        return redirect(exp_config['url_step1'])
    base_info = request.session.get('base_info')
    family_info = request.session.get('family_info') or {}

    try:
        invest_info = {
            'investment_start_age': int(request.GET.get('investment_start_age', 30)),
            'investment_end_age': int(request.GET.get('investment_end_age', 60)),
            'monthly_investment': float(request.GET.get('monthly_investment', 0.0)),
            'nisa_yield': float(request.GET.get('nisa_yield', 0.0)),
            're_price': float(request.GET.get('re_price', 0.0)),
            're_start_age': int(request.GET.get('re_start_age', 35)),
            're_down_payment': 0.0,
            're_loan_term': int(request.GET.get('re_loan_term', 30)),
            're_area': request.GET.get('re_area', 'B'),
        }
    except ValueError:
        invest_info = {
            'investment_start_age': 30, 'investment_end_age': 60,
            'monthly_investment': 0.0, 'nisa_yield': 0.0,
            're_price': 0.0, 're_start_age': 35, 're_down_payment': 0.0, 're_loan_term': 30, 're_area': 'B',
        }

    current_age = base_info.get('current_age', 25)
    insurance_info = {
        'has_life_ins': request.GET.get('has_life_ins', 'false'),
        'life_ins_plan': request.GET.get('life_ins_plan', 'TERM'),
        'life_ins_start_age': int(request.GET.get('life_ins_start_age', current_age) or current_age),
        'has_medical_ins': request.GET.get('has_medical_ins', 'false'),
        'medical_ins_plan': request.GET.get('medical_ins_plan', 'WHOLE'),
        'medical_ins_start_age': int(request.GET.get('medical_ins_start_age', current_age) or current_age),
        'has_disability_ins': request.GET.get('has_disability_ins', 'false'),
        'disability_ins_start_age': int(request.GET.get('disability_ins_start_age', current_age) or current_age),
    }

    exp_phase_cfg = _build_exp_phase_config(base_info, family_info)

    form = Step2Form(request.GET or None)
    d = {}
    if form.is_valid():
        d = form.cleaned_data
    else:
        for field_name, field in form.fields.items():
            val = request.GET.get(field_name)
            if val is not None and val != '':
                try:
                    d[field_name] = float(val) if isinstance(field.initial, float) else int(val)
                except ValueError:
                    d[field_name] = field.initial
            else:
                d[field_name] = field.initial

    ages = list(range(base_info['current_age'], 101))
    accidents = request.GET.getlist('accidents') or []

    exp_budgets = _extract_exp_budgets(d, exp_phase_cfg)

    has_death_50 = 'ACCIDENT_DEATH_50' in accidents
    is_dead_flags = [(has_death_50 and a >= 50) for a in ages]

    bundle = _build_re_mc_bundle(
        base_info, family_info, d, accidents, exp_budgets, invest_info, insurance_info, ages, is_dead_flags
    )

    prev_re_state = request.session.get('re_comparison_state')
    has_previous = False
    prev_assets, prev_label = [], ''

    if invest_info['re_price'] > 0:
        if (
                isinstance(prev_re_state, dict)
                and len(prev_re_state.get('assets', [])) == len(ages)
                and not _is_same_re_params(prev_re_state, invest_info, bundle['re_area'])
        ):
            prev_assets = list(prev_re_state['assets'])
            prev_label = prev_re_state.get('label', '(前回)')
            has_previous = True
        else:
            prev_assets = list(bundle['before_re_assets'])
            prev_label = bundle['before_re_label']
            has_previous = True

        request.session['re_comparison_state'] = {
            're_price': float(invest_info['re_price']),
            're_area': bundle['re_area'],
            're_start_age': int(invest_info['re_start_age']),
            're_loan_term': int(invest_info['re_loan_term']),
            'assets': list(bundle['mc_p50']),
            'mc_p10': list(bundle['mc_p10']),
            'mc_p50': list(bundle['mc_p50']),
            'mc_p90': list(bundle['mc_p90']),
            'label': bundle['curr_label'],
        }
        request.session.modified = True

    is_re_calculated = ('re_price' in request.GET)
    event_name = 'real_estate_plan_simulate' if is_re_calculated else 'real_estate_plan_view'
    record_operation_log(request, event_name)

    selected_area_spec = RE_AREA_FEEDBACK_SPECS.get(bundle['re_area'], RE_AREA_FEEDBACK_SPECS['B'])
    show_re_area_feedback = exp_config['is_low_barrier'] and is_re_calculated

    context = {
        **exp_config,
        'form': form,
        'base_info': base_info,
        'invest_info': invest_info,
        'exp_budgets': exp_budgets,
        'area_label': bundle['area_label'],
        'selected_area_spec': selected_area_spec,
        'show_re_area_feedback': show_re_area_feedback,
        'ages': json.dumps(ages),
        'assets': json.dumps(bundle['mc_p50']),
        'mc_p10': json.dumps(bundle['mc_p10']),
        'mc_p50': json.dumps(bundle['mc_p50']),
        'mc_p90': json.dumps(bundle['mc_p90']),
        're_cf_p10': json.dumps(bundle['re_cf_p10']),
        're_cf_p50': json.dumps(bundle['re_cf_p50']),
        're_cf_p90': json.dumps(bundle['re_cf_p90']),
        'cum_re_cf_p10': json.dumps(bundle['cum_re_cf_p10']),
        'cum_re_cf_p50': json.dumps(bundle['cum_re_cf_p50']),
        'cum_re_cf_p90': json.dumps(bundle['cum_re_cf_p90']),
        'property_prices': json.dumps(bundle['property_prices']),
        'property_prices_low_drop': json.dumps(bundle['property_prices_low_drop']),
        'property_prices_mid_drop': json.dumps(bundle['property_prices_mid_drop']),
        'property_prices_high_drop': json.dumps(bundle['property_prices_high_drop']),
        'price_drop_rates_pct': json.dumps(bundle['price_drop_rates_pct']),
        'loan_balance': json.dumps(bundle['loan_balance']),
        'loan_bal_p10': json.dumps(bundle['loan_bal_p10']),
        'loan_bal_p50': json.dumps(bundle['loan_bal_p50']),
        'loan_bal_p90': json.dumps(bundle['loan_bal_p90']),
        're_equity_low_drop': json.dumps(bundle['re_equity_low_drop']),
        're_equity_mid_drop': json.dumps(bundle['re_equity_mid_drop']),
        're_equity_high_drop': json.dumps(bundle['re_equity_high_drop']),
        're_equity_p10': json.dumps(bundle['re_equity_p10']),
        're_equity_p50': json.dumps(bundle['re_equity_p50']),
        're_equity_p90': json.dumps(bundle['re_equity_p90']),
        'prev_assets': json.dumps(prev_assets),
        'curr_label': bundle['curr_label'],
        'prev_label': prev_label,
        'has_previous': has_previous,
        'total_real_estate_net_cashflow': bundle['total_re_cf'],
    }
    return render(request, 'simulation/real_estate_plan.html', context)


def insurance_plan_view(request, default_barrier=None, default_mode=None):
    """保険条件を設定する独立画面のビュー"""
    exp_config = get_experiment_config(request, default_barrier=default_barrier, default_mode=default_mode)
    if 'base_info' not in request.session:
        record_operation_log(request, 'insurance_plan_redirect_step1')
        return redirect(exp_config['url_step1'])
    base_info = request.session.get('base_info', {})
    record_operation_log(request, 'insurance_plan_view')
    return render(request, 'simulation/insurance_plan.html', {'base_info': base_info, **exp_config})


def simulation_view(request, default_barrier=None, default_mode=None):
    exp_config = get_experiment_config(request, default_barrier=default_barrier, default_mode=default_mode)
    base_info = request.session.get('base_info')
    family_info = request.session.get('family_info')
    if not base_info or not family_info:
        record_operation_log(request, 'dashboard_redirect_step1')
        return redirect(exp_config['url_step1'])

    try:
        invest_info = {
            'investment_start_age': int(request.GET.get('investment_start_age', 30)),
            'investment_end_age': int(request.GET.get('investment_end_age', 60)),
            'monthly_investment': float(request.GET.get('monthly_investment', 0.0)),
            'nisa_yield': float(request.GET.get('nisa_yield', 0.0)),
            're_price': float(request.GET.get('re_price', 0.0)),
            're_start_age': int(request.GET.get('re_start_age', 35)),
            're_down_payment': 0.0,
            're_loan_term': int(request.GET.get('re_loan_term', 30)),
            're_area': request.GET.get('re_area', 'B'),
        }
    except ValueError:
        invest_info = {
            'investment_start_age': 30, 'investment_end_age': 60,
            'monthly_investment': 0.0, 'nisa_yield': 0.0,
            're_price': 0.0, 're_start_age': 35, 're_down_payment': 0.0, 're_loan_term': 30, 're_area': 'B',
        }

    current_age = base_info.get('current_age', 25)
    insurance_info = {
        'has_life_ins': request.GET.get('has_life_ins', 'false'),
        'life_ins_plan': request.GET.get('life_ins_plan', 'TERM'),
        'life_ins_start_age': int(request.GET.get('life_ins_start_age', current_age) or current_age),

        'has_medical_ins': request.GET.get('has_medical_ins', 'false'),
        'medical_ins_plan': 'WHOLE',
        'medical_ins_start_age': int(request.GET.get('medical_ins_start_age', current_age) or current_age),

        'has_disability_ins': request.GET.get('has_disability_ins', 'false'),
        'disability_ins_start_age': int(request.GET.get('disability_ins_start_age', current_age) or current_age),
    }

    exp_phase_cfg = _build_exp_phase_config(base_info, family_info)

    form = Step2Form(request.GET or None)
    d = {}
    if form.is_valid():
        d = form.cleaned_data
    else:
        for field_name, field in form.fields.items():
            val = request.GET.get(field_name)
            if val is not None and val != '':
                try:
                    d[field_name] = float(val) if isinstance(field.initial, float) else int(val)
                except ValueError:
                    d[field_name] = field.initial
            else:
                d[field_name] = field.initial

    ages = list(range(base_info['current_age'], 101))
    accidents = request.GET.getlist('accidents') or []

    if invest_info['re_price'] > 0:
        strategy = 'REAL_ESTATE'
    else:
        strategy = 'NISA_ONLY'

    exp_budgets = _extract_exp_budgets(d, exp_phase_cfg)

    exp_phase_items = []
    for ph in exp_phase_cfg['phases']:
        val = exp_budgets.get(ph['key'], ph['default'])
        exp_phase_items.append({
            'key': ph['key'],
            'field_name': ph['field_name'],
            'label': ph['label'],
            'value': int(val) if float(val).is_integer() else val,
        })

    child_count = int(family_info.get('child_count') or 0)
    jhs_map = {'PUBLIC': '公立', 'PRIVATE': '私立'}
    hs_map = {'PUBLIC': '公立', 'PRIVATE': '私立'}
    univ_map = {'NATIONAL': '国公立', 'PRIVATE': '私立'}
    children_summary = []
    for c in range(1, child_count + 1):
        b_age = family_info.get(f'child_birth_age_{c}')
        if b_age is not None and str(b_age).strip() != '':
            children_summary.append({
                'index': c,
                'birth_age': int(b_age),
                'jhs_label': jhs_map.get(family_info.get(f'child_jhs_{c}', 'PUBLIC'), '公立'),
                'hs_label': hs_map.get(family_info.get(f'child_hs_{c}', 'PUBLIC'), '公立'),
                'univ_label': univ_map.get(family_info.get(f'child_univ_{c}', 'NATIONAL'), '国公立'),
            })

    (
        assets, exps, gross_incomes, spendings, food, util, housing, transport,
        child, other, tax, cumulative_gross, cumulative_exps, _
    ) = run_simulation(base_info, family_info, d, strategy, accidents, exp_budgets, invest_info, insurance_info)

    has_death_50 = 'ACCIDENT_DEATH_50' in accidents
    is_dead_flags = [(has_death_50 and a >= 50) for a in ages]

    if invest_info['monthly_investment'] > 0:
        mc_nisa = run_nisa_mc_simulation(
            ages=ages,
            base_assets=assets,
            inv_start=invest_info['investment_start_age'],
            inv_end=invest_info['investment_end_age'],
            monthly_inv=invest_info['monthly_investment'],
            deterministic_nisa_yield_pct=invest_info['nisa_yield'],
            is_dead_flags=is_dead_flags,
            n_trials=5000,
        )
        if mc_nisa.get('mc_p50'):
            assets = [int(round(float(x))) for x in mc_nisa['mc_p50']]
    elif request.GET.get('mc_apply') == '1':
        parsed_mc_p50 = _parse_mc_p50_param(request.GET.get('mc_p50'), len(ages))
        if parsed_mc_p50 is not None:
            assets = parsed_mc_p50

    is_recalculating_budget = ('exp_budget_phase1' in request.GET)
    should_apply_re = (request.GET.get('re_apply') == '1') and not is_recalculating_budget

    prev_assets, prev_exps, prev_cumulative_exps, prev_label = [], [], [], ''
    has_previous = False
    mc_p10_list, mc_p50_list, mc_p90_list = [], [], []
    show_re_mc = False

    if exp_phase_cfg['mode'] == 'WITH_CHILDREN':
        curr_label = (
            f"(誕生前:{int(exp_budgets['phase1'])}万/18歳まで:{int(exp_budgets['phase2'])}万/"
            f"19歳〜:{int(exp_budgets['phase3'])}万/老:{int(exp_budgets['phase4'])}万)"
        )
    elif exp_phase_cfg['mode'] == 'WITH_CHILDREN_RETIRED_BY_18':
        curr_label = (
            f"(誕生前:{int(exp_budgets['phase1'])}万/誕生〜退職前:{int(exp_budgets['phase2'])}万/"
            f"老:{int(exp_budgets['phase3'])}万)"
        )
    elif exp_phase_cfg['mode'] == 'COUPLE':
        curr_label = (
            f"(結婚前:{int(exp_budgets['phase1'])}万/結婚〜:{int(exp_budgets['phase2'])}万/"
            f"老:{int(exp_budgets['phase3'])}万)"
        )
    else:
        curr_label = (
            f"(〜39歳:{int(exp_budgets['phase1'])}万/40歳〜:{int(exp_budgets['phase2'])}万/"
            f"老:{int(exp_budgets['phase3'])}万)"
        )

    if invest_info['re_price'] > 0 and should_apply_re:
        bundle = _build_re_mc_bundle(
            base_info, family_info, d, accidents, exp_budgets, invest_info, insurance_info, ages, is_dead_flags
        )
        mc_p10_list = bundle['mc_p10']
        mc_p50_list = bundle['mc_p50']
        mc_p90_list = bundle['mc_p90']
        assets = list(mc_p50_list)
        curr_label = bundle['curr_label']
        show_re_mc = True

        prev_re_state = request.session.get('re_comparison_state')
        if isinstance(prev_re_state, dict) and prev_re_state.get('assets'):
            if not _is_same_re_params(prev_re_state, invest_info, bundle['re_area']):
                prev_assets = prev_re_state.get('assets', [])
                prev_label = prev_re_state.get('label', '(前回)')
                has_previous = True
            else:
                prev_assets = bundle['before_re_assets']
                prev_label = bundle['before_re_label']
                has_previous = True
        else:
            prev_assets = bundle['before_re_assets']
            prev_label = bundle['before_re_label']
            has_previous = True

    current_gender = base_info.get('gender', 'MALE')
    has_children = int(family_info.get('child_count', 0)) > 0 and family_info.get('marriage_status') == 'MARRIED'
    calc_life_cov = 1500 if has_children else 500

    calc_life_monthly = calculate_insurance_annual_cost(
        insurance_info['life_ins_start_age'], current_gender, 'LIFE',
        insurance_info['life_ins_plan'], calc_life_cov, insurance_info['life_ins_start_age']
    ) / 12 if insurance_info['has_life_ins'] == 'true' else 0.0

    calc_med_monthly = calculate_insurance_annual_cost(
        insurance_info['medical_ins_start_age'], current_gender, 'MEDICAL',
        insurance_info['medical_ins_plan'], 0, insurance_info['medical_ins_start_age']
    ) / 12 if insurance_info['has_medical_ins'] == 'true' else 0.0

    calc_dis_monthly = calculate_insurance_annual_cost(
        insurance_info['disability_ins_start_age'], current_gender, 'DISABILITY',
        'TERM', 0, insurance_info['disability_ins_start_age']
    ) / 12 if insurance_info['has_disability_ins'] == 'true' else 0.0

    accident_coverage_details = []

    if 'ACCIDENT_DEATH_50' in accidents:
        cov_items = ['葬儀費用：約118.5万円（50歳時）']
        has_life_cov_now = (insurance_info['has_life_ins'] == 'true' and insurance_info['life_ins_start_age'] <= 50)
        if has_life_cov_now:
            cov_items.append(f"生命保険 死亡保険金：{calc_life_cov:,}万円")
        accident_coverage_details.append({
            'title': 'アクシデント１（50歳死亡）',
            'items': cov_items,
            'has_insurance': has_life_cov_now,
        })

    if 'ACCIDENT_CANCER_45' in accidents:
        cov_items = ['かかる医療費：45歳 約66.2万円、46〜47歳 各約53.3万円（3年間合計 約172.7万円）']
        has_any_cancer_cov = False
        if insurance_info['has_medical_ins'] == 'true' and insurance_info['medical_ins_start_age'] <= 45:
            cov_items.append('医療保険 給付金：45歳 60万円、46〜47歳 各70万円（合計 200万円）')
            has_any_cancer_cov = True
        if insurance_info['has_disability_ins'] == 'true' and insurance_info['disability_ins_start_age'] <= 45:
            cov_items.append('就業不能保険 給付金：45歳 100万円、46〜47歳 各120万円（合計 340万円）')
            has_any_cancer_cov = True
        accident_coverage_details.append({
            'title': 'アクシデント２（45歳で癌罹患・3年間就業不能）',
            'items': cov_items,
            'has_insurance': has_any_cancer_cov,
        })

    if 'ACCIDENT_DISABILITY_40' in accidents:
        cov_items = ['かかる医療費：40歳 約8.4万円']
        has_any_dis_cov = False
        if insurance_info['has_medical_ins'] == 'true' and insurance_info['medical_ins_start_age'] <= 40:
            cov_items.append('医療保険 給付金：40歳 20万円')
            has_any_dis_cov = True
        if insurance_info['has_disability_ins'] == 'true' and insurance_info['disability_ins_start_age'] <= 40:
            years_41_64 = max(0, 65 - max(41, insurance_info['disability_ins_start_age']))
            total_dis_cov = 100 + 120 * years_41_64
            cov_items.append(f'就業不能保険 給付金：40歳 100万円、41〜64歳 毎年120万円（65歳まで合計 {total_dis_cov:,}万円）')
            has_any_dis_cov = True
        accident_coverage_details.append({
            'title': 'アクシデント３（40歳で生涯就業不能）',
            'items': cov_items,
            'has_insurance': has_any_dis_cov,
        })

    if not has_previous and 'exp_budget_phase1' in request.GET:
        prev_data = request.session.get('last_simulation_result', None)
        if prev_data:
            prev_assets = prev_data.get('assets', [])
            prev_exps = prev_data.get('exps', [])
            prev_cumulative_exps = prev_data.get('cumulative_exps', [])
            prev_label = prev_data.get('label', '')
            has_previous = True

    if not has_previous and invest_info['monthly_investment'] > 0:
        prev_inv_state = request.session.get('inv_comparison_state')
        if isinstance(prev_inv_state, dict) and len(prev_inv_state.get('assets', [])) == len(ages):
            if not _is_same_inv_params(prev_inv_state, invest_info):
                prev_assets = list(prev_inv_state['assets'])
                prev_label = prev_inv_state.get('label', '(前回)')
                has_previous = True
                curr_label = f"(積立:{invest_info['monthly_investment']}万円/月)"

    if not should_apply_re:
        request.session['last_simulation_result'] = {
            'assets': assets, 'exps': exps, 'cumulative_exps': cumulative_exps, 'label': curr_label
        }
        request.session.modified = True

    exp_budget_list = [
        exp_phase_cfg['get_budget_for_age'](a, exp_budgets)
        for a in ages
    ]

    asset_feedbacks = _build_dashboard_asset_feedbacks(
        ages=ages,
        assets=assets,
        is_low_barrier=exp_config['is_low_barrier'],
        accidents=accidents,
        insurance_info=insurance_info,
    )

    if is_recalculating_budget:
        event_name = 'dashboard_budget_recalculate'
    elif should_apply_re:
        event_name = 'dashboard_re_apply'
    elif request.GET:
        event_name = 'dashboard_query_update'
    else:
        event_name = 'dashboard_view'
    record_operation_log(request, event_name)

    context = {
        **exp_config,
        'form': form, 'base_info': base_info, 'family_info': family_info,
        'children_summary': children_summary,
        'exp_phase_mode': exp_phase_cfg['mode'],
        'exp_phase_items': exp_phase_items,
        'exp_budgets': exp_budgets,
        'invest_info': invest_info, 'insurance_info': insurance_info,
        'calc_life_monthly': round(calc_life_monthly),
        'calc_med_monthly': round(calc_med_monthly),
        'calc_dis_monthly': round(calc_dis_monthly),
        'accident_coverage_details': accident_coverage_details,
        'asset_feedbacks': asset_feedbacks,
        'ages': json.dumps(ages),
        'assets': json.dumps(assets), 'prev_assets': json.dumps(prev_assets),
        'mc_p10': json.dumps(mc_p10_list),
        'mc_p50': json.dumps(mc_p50_list),
        'mc_p90': json.dumps(mc_p90_list),
        'show_re_mc': show_re_mc,
        'exps': json.dumps(exps), 'prev_exps': json.dumps(prev_exps),
        'cumulative_exps': json.dumps(cumulative_exps), 'prev_cumulative_exps': json.dumps(prev_cumulative_exps),
        'curr_label': curr_label, 'prev_label': prev_label, 'has_previous': has_previous,
        'gross_incomes': json.dumps(gross_incomes), 'spendings': json.dumps(spendings),
        'tax_and_insurance': json.dumps(tax), 'food': json.dumps(food),
        'util': json.dumps(util), 'housing': json.dumps(housing),
        'transport': json.dumps(transport), 'child': json.dumps(child),
        'other': json.dumps(other), 'exp_budget_list': json.dumps(exp_budget_list),
    }
    return render(request, 'simulation/dashboard.html', context)