"""
optimizer.py — Модуль 2: Оптимізатор закупівель електроенергії

Система Energy AI | CyberSlave1/Energy-AI-Predictor
Науковий базис: дисертація Клюзко В.О. (2026), система управління постачальником
на ринку електроенергії України та ЄС.

Алгоритм: мінімізація витрат на закупівлю (LP/MILP через PuLP + CBC solver)

Цільова функція:
    min Σ_{s∈S} Σ_{t∈T} (Price_{s,t} · x_{s,t})

Обмеження:
    1. Баланс попиту:      Σ_s x[s,t] ≥ D_t                 ∀t
    2. Ліміти продуктів:  min_s ≤ x[s,t] ≤ max_s            ∀s,t
    3. Часові маски:      x[s,t] = 0  для t ∉ A_s            ∀s,t
    4. Портфельні ліміти: g(x) ≤ L (напр. V_РДН ≤ 0.1·V_РДД)

Інтеграція:
    main.py --mode optimize
        --forecast_path      ../data/forecast.xlsx
        --market_inputs_path ../data/market_inputs.xlsx
        --procurement_output ../data/procurement_plan.xlsx
"""

import pandas as pd
import numpy as np
from pathlib import Path

from pulp import (
    LpProblem, LpVariable, LpMinimize, lpSum,
    LpStatus, value, PULP_CBC_CMD,
)

from logger import Logger


# ─── Назви колонок ────────────────────────────────────────────────────────────

COL_HOUR         = "hour"
COL_DEMAND       = "demand"
COL_SOURCE_ID    = "source_id"
COL_PRICE        = "price"
COL_MIN_VOL      = "min_vol"
COL_MAX_VOL      = "max_vol"
COL_STEP         = "step"
COL_IS_ACTIVE    = "is_active"
COL_AVAIL_HOURS  = "available_hours"
COL_TYPE         = "type"
COL_POLICY_NAME  = "policy_name"
COL_POLICY_VALUE = "value"


# ─── Завантаження даних ────────────────────────────────────────────────────────

def load_forecast(path: str) -> pd.DataFrame:
    """Зчитує прогноз попиту з forecast.xlsx.

    Очікуваний формат: аркуш 'forecast', колонки: hour (int), demand (float МВт).
    Також підтримує вихідний файл --mode predict, де колонка попиту = 'function'.
    """
    Logger().log_info(f"Завантаження прогнозу попиту: {path}")

    try:
        df = pd.read_excel(path, sheet_name="forecast")
    except Exception:
        # Якщо аркуш 'forecast' відсутній — беремо перший аркуш
        df = pd.read_excel(path)

    # Підтримка виводу --mode predict (колонка 'function' → 'demand')
    if COL_DEMAND not in df.columns and "function" in df.columns:
        df = df.rename(columns={"function": COL_DEMAND})

    # Якщо немає колонки 'hour' — генеруємо з індексу
    if COL_HOUR not in df.columns:
        df[COL_HOUR] = df.index % 24

    df = df[[COL_HOUR, COL_DEMAND]].copy()
    df[COL_HOUR]   = df[COL_HOUR].astype(int)
    df[COL_DEMAND] = df[COL_DEMAND].astype(float)

    Logger().log_info(f"Прогноз завантажено: {len(df)} рядків, "
                      f"сумарний попит = {df[COL_DEMAND].sum():,.1f} МВт·год")
    return df


def load_market_inputs(path: str) -> tuple:
    """Зчитує ринкові метадані з market_inputs.xlsx.

    Аркуш 'sources'  — параметри продуктів (РДД / РДН / ВДР).
    Аркуш 'policies' — портфельні обмеження постачальника.
    Повертає: (sources_df, policies_df)
    """
    Logger().log_info(f"Завантаження ринкових даних: {path}")

    sources_df = pd.read_excel(path, sheet_name="sources")

    try:
        policies_df = pd.read_excel(path, sheet_name="policies")
    except Exception:
        Logger().log_warning("Аркуш 'policies' не знайдено — використовуємо порожній DataFrame")
        policies_df = pd.DataFrame(columns=[COL_POLICY_NAME, COL_POLICY_VALUE])

    # Нормалізація типів
    sources_df[COL_PRICE]   = sources_df[COL_PRICE].astype(float)
    sources_df[COL_MAX_VOL] = sources_df[COL_MAX_VOL].astype(float)

    if COL_MIN_VOL not in sources_df.columns:
        sources_df[COL_MIN_VOL] = 0.0
    sources_df[COL_MIN_VOL] = sources_df[COL_MIN_VOL].fillna(0.0).astype(float)

    if COL_STEP not in sources_df.columns:
        sources_df[COL_STEP] = 0.0
    sources_df[COL_STEP] = sources_df[COL_STEP].fillna(0.0).astype(float)

    # Залишаємо тільки активні джерела
    if COL_IS_ACTIVE in sources_df.columns:
        sources_df = sources_df[sources_df[COL_IS_ACTIVE].astype(bool)].copy()

    sources_df = sources_df.reset_index(drop=True)
    Logger().log_info(f"Джерел завантажено (активних): {len(sources_df)}")
    return sources_df, policies_df


# ─── Парсинг часових масок ────────────────────────────────────────────────────

def _parse_available_hours(avail_str) -> set:
    """Перетворює рядок доступних годин у множину int.

    Підтримувані формати:
        "0-23"       — діапазон
        "9,10,11"    — список
        "0-8,17-23"  — комбінація діапазонів
        NaN / ""     — доступний цілодобово (0–23)
    """
    if pd.isna(avail_str) or str(avail_str).strip() == "":
        return set(range(24))

    hours = set()
    for part in str(avail_str).split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-", 1)
            hours.update(range(int(lo), int(hi) + 1))
        else:
            hours.add(int(part))
    return hours


# ─── Валідація вхідних даних ──────────────────────────────────────────────────

def validate_optimizer_inputs(forecast_df: pd.DataFrame, sources_df: pd.DataFrame) -> None:
    """Перевіряє коректність вхідних даних перед побудовою моделі.

    Піднімає ValueError при виявленні порушень.
    """
    Logger().log_info("Валідація вхідних даних оптимізатора...")

    # Прогноз попиту
    if COL_DEMAND not in forecast_df.columns:
        raise ValueError(f"Відсутня колонка '{COL_DEMAND}' у прогнозі попиту")
    if forecast_df[COL_DEMAND].isnull().any():
        raise ValueError("Прогноз попиту містить пропущені значення (NaN)")
    if (forecast_df[COL_DEMAND] < 0).any():
        raise ValueError("Прогноз попиту містить від'ємні значення")

    # Ринкові джерела
    required = [COL_SOURCE_ID, COL_PRICE, COL_MAX_VOL]
    missing  = [c for c in required if c not in sources_df.columns]
    if missing:
        raise ValueError(f"Відсутні обов'язкові колонки у sources: {missing}")
    if sources_df.empty:
        raise ValueError("Немає жодного активного ринкового джерела")
    if (sources_df[COL_MIN_VOL] > sources_df[COL_MAX_VOL]).any():
        bad = sources_df.loc[sources_df[COL_MIN_VOL] > sources_df[COL_MAX_VOL], COL_SOURCE_ID].tolist()
        raise ValueError(f"min_vol > max_vol для джерел: {bad}")
    if (sources_df[COL_PRICE] < 0).any():
        raise ValueError("Ціна не може бути від'ємною")

    Logger().log_info("Валідація пройдена успішно")


# ─── Побудова LP/MILP моделі ──────────────────────────────────────────────────

def build_lp_model(
    forecast_df:  pd.DataFrame,
    sources_df:   pd.DataFrame,
    policies_df:  pd.DataFrame,
) -> tuple:
    """Будує задачу лінійного/змішаного цілочисельного програмування.

    Цільова функція:  min Σ_t Σ_s (price[s] · x[s,t])

    Обмеження:
        1. Баланс попиту:   Σ_s x[s,t] ≥ D_t            ∀t
        2. Ліміти:          min_s ≤ x[s,t] ≤ max_s       ∀s,t (через LpVariable bounds)
        3. Часові маски:    x[s,t] = 0 для t ∉ A_s       (змінна не створюється)
        4. Портфельні:      V_РДН ≤ max_dam_ratio · V_РДД ∀t

    Повертає: (model, buy, sources_list, T)
    """
    Logger().log_info("Побудова LP/MILP моделі...")

    T       = list(forecast_df[COL_HOUR].astype(int))
    demand  = dict(zip(forecast_df[COL_HOUR].astype(int), forecast_df[COL_DEMAND]))
    sources = sources_df[COL_SOURCE_ID].tolist()

    price_map   = dict(zip(sources_df[COL_SOURCE_ID], sources_df[COL_PRICE]))
    min_map     = dict(zip(sources_df[COL_SOURCE_ID], sources_df[COL_MIN_VOL]))
    max_map     = dict(zip(sources_df[COL_SOURCE_ID], sources_df[COL_MAX_VOL]))

    # Часові маски доступності A_s
    avail_col = COL_AVAIL_HOURS if COL_AVAIL_HOURS in sources_df.columns else None
    availability = {}
    for _, row in sources_df.iterrows():
        sid = row[COL_SOURCE_ID]
        availability[sid] = _parse_available_hours(
            row.get(avail_col) if avail_col else None
        )

    # Ініціалізація моделі
    model = LpProblem("ProcurementOptimizer", LpMinimize)

    # Змінні рішення x[s,t]
    # Якщо t ∉ A_s — змінна не створюється (x=0 жорстко задано)
    buy = {}
    for s in sources:
        for t in T:
            if t in availability[s]:
                buy[(s, t)] = LpVariable(
                    name=f"buy_{s}_{t}",
                    lowBound=min_map[s],
                    upBound=max_map[s],
                )
            else:
                buy[(s, t)] = 0.0  # маска: обсяг = 0

    # Цільова функція
    model += lpSum(
        price_map[s] * buy[(s, t)]
        for s in sources
        for t in T
        if isinstance(buy[(s, t)], LpVariable)
    ), "Мінімізація_витрат_на_закупівлю"

    # Обмеження 1: баланс попиту ∀t
    for t in T:
        supply = lpSum(buy[(s, t)] for s in sources)
        model += (supply >= demand[t], f"Баланс_попиту_t{t}")

    # Обмеження 2: портфельна політика max_dam_sell_ratio
    policies = {}
    if not policies_df.empty and COL_POLICY_NAME in policies_df.columns:
        policies = dict(zip(policies_df[COL_POLICY_NAME], policies_df[COL_POLICY_VALUE]))

    dam_ratio = policies.get("max_dam_sell_ratio")
    if dam_ratio is not None:
        dam_src   = [s for s in sources if "DAM" in str(s).upper() or "РДН" in str(s)]
        other_src = [s for s in sources if s not in dam_src]
        if dam_src and other_src:
            Logger().log_info(f"Застосовується ліміт РДН: max_dam_sell_ratio = {dam_ratio}")
            for t in T:
                dam_vol   = lpSum(
                    buy[(s, t)] for s in dam_src
                    if isinstance(buy[(s, t)], LpVariable)
                )
                other_vol = lpSum(
                    buy[(s, t)] for s in other_src
                    if isinstance(buy[(s, t)], LpVariable)
                )
                model += (dam_vol <= dam_ratio * other_vol, f"Ліміт_РДН_t{t}")

    Logger().log_info(
        f"Модель побудована: {len(sources)} джерел, {len(T)} годин, "
        f"{len(model.constraints)} обмежень"
    )
    return model, buy, sources, T


# ─── Розв'язання задачі ───────────────────────────────────────────────────────

def solve_model(model: LpProblem, buy: dict, sources: list, T: list) -> dict:
    """Запускає CBC-солвер і витягує оптимальні обсяги закупівлі x[s,t].

    Повертає: dict {(source_id, hour): volume_mw}
    Піднімає RuntimeError якщо статус != Optimal.
    """
    Logger().log_info("Запуск оптимізатора (CBC solver)...")

    solver = PULP_CBC_CMD(msg=0)
    model.solve(solver)

    status = LpStatus[model.status]
    Logger().log_info(f"Статус розв'язання: {status}")

    if status != "Optimal":
        raise RuntimeError(
            f"Оптимізатор не знайшов оптимального розв'язку. "
            f"Статус: {status}. Перевірте коректність даних."
        )

    solution = {}
    for s in sources:
        for t in T:
            var = buy[(s, t)]
            if isinstance(var, LpVariable):
                solution[(s, t)] = max(0.0, value(var) or 0.0)
            else:
                solution[(s, t)] = 0.0

    total_cost = value(model.objective)
    Logger().log_info(f"Оптимальні сумарні витрати: {total_cost:,.2f} грн")
    return solution


# ─── Дискретне округлення (qty_step_mw) ──────────────────────────────────────

def apply_discrete_rounding(
    solution:    dict,
    sources_df:  pd.DataFrame,
    forecast_df: pd.DataFrame,
) -> dict:
    """Коригує неперервний розв'язок LP відповідно до кроку дискретності step.

    Логіка:
        1. Для кожного джерела з step > 0: x[s,t] = floor(x[s,t] / step) * step
        2. Якщо після округлення виник дефіцит — докупити у найдешевшого
           доступного джерела з запасом потужності (ceil до step).
    """
    step_map  = dict(zip(sources_df[COL_SOURCE_ID], sources_df[COL_STEP]))
    price_map = dict(zip(sources_df[COL_SOURCE_ID], sources_df[COL_PRICE]))
    max_map   = dict(zip(sources_df[COL_SOURCE_ID], sources_df[COL_MAX_VOL]))
    demand_map = dict(zip(forecast_df[COL_HOUR].astype(int), forecast_df[COL_DEMAND]))

    sources = sources_df[COL_SOURCE_ID].tolist()
    T       = list(forecast_df[COL_HOUR].astype(int))

    rounded = dict(solution)

    # Крок 1: округлення вниз
    for s in sources:
        step = step_map.get(s, 0.0)
        if step and step > 0:
            for t in T:
                val = rounded.get((s, t), 0.0)
                if val > 0:
                    rounded[(s, t)] = float(np.floor(val / step) * step)

    # Крок 2: відновлення балансу після округлення
    for t in T:
        total   = sum(rounded.get((s, t), 0.0) for s in sources)
        deficit = demand_map.get(t, 0.0) - total

        if deficit > 1e-6:
            # Кандидати — джерела з запасом потужності
            candidates = [
                s for s in sources
                if rounded.get((s, t), 0.0) < max_map.get(s, 0.0)
            ]
            if candidates:
                cheapest = min(candidates, key=lambda s: price_map.get(s, float("inf")))
                step     = step_map.get(cheapest, 0.1)
                step     = step if step > 0 else 0.1
                add_vol  = float(np.ceil(deficit / step) * step)
                new_val  = rounded.get((cheapest, t), 0.0) + add_vol
                rounded[(cheapest, t)] = min(new_val, max_map.get(cheapest, float("inf")))
            else:
                Logger().log_warning(
                    f"Година {t}: неможливо покрити дефіцит {deficit:.3f} МВт — "
                    f"всі джерела досягли max_vol"
                )

    Logger().log_info("Округлення до кроку дискретності виконано")
    return rounded


# ─── Формування результуючих DataFrame-ів ────────────────────────────────────

def build_plan_dataframe(solution: dict, sources_df: pd.DataFrame, T: list) -> pd.DataFrame:
    """Формує детальний погодинний план закупівлі (аркуш 'plan').

    Колонки: source_id | type | price | h00 | h01 | ... | h23 | total_mwh | total_cost
    """
    sources   = sources_df[COL_SOURCE_ID].tolist()
    price_map = dict(zip(sources_df[COL_SOURCE_ID], sources_df[COL_PRICE]))
    type_map  = {}
    if COL_TYPE in sources_df.columns:
        type_map = dict(zip(sources_df[COL_SOURCE_ID], sources_df[COL_TYPE]))

    rows = []
    for s in sources:
        row = {COL_SOURCE_ID: s}
        if type_map:
            row[COL_TYPE] = type_map.get(s, "")
        row[COL_PRICE] = price_map.get(s, 0.0)

        total_vol  = 0.0
        total_cost = 0.0
        for t in T:
            vol = round(solution.get((s, t), 0.0), 3)
            row[f"h{t:02d}"] = vol
            total_vol  += vol
            total_cost += vol * price_map.get(s, 0.0)

        row["total_mwh"]  = round(total_vol, 3)
        row["total_cost"] = round(total_cost, 2)
        rows.append(row)

    return pd.DataFrame(rows)


def build_summary_dataframe(
    plan_df:     pd.DataFrame,
    forecast_df: pd.DataFrame,
    sources_df:  pd.DataFrame,
) -> pd.DataFrame:
    """Агрегує зведені метрики плану закупівлі (аркуш 'summary').

    Містить:
        - загальний попит та закупівля (МВт·год)
        - покриття попиту (%)
        - сумарні витрати та середньозважена ціна
        - частки кожного джерела
        - погодинний баланс (purchased − demand)
    """
    T = list(forecast_df[COL_HOUR].astype(int))

    total_purchased = plan_df["total_mwh"].sum()
    total_cost      = plan_df["total_cost"].sum()
    total_demand    = forecast_df[COL_DEMAND].sum()

    weighted_avg_price = (total_cost / total_purchased) if total_purchased > 1e-9 else 0.0
    coverage_pct       = (total_purchased / total_demand * 100) if total_demand > 1e-9 else 0.0

    summary_rows = [
        {"metric": "Горизонт планування (годин)",            "value": len(T)},
        {"metric": "Загальний попит (МВт·год)",              "value": round(total_demand, 3)},
        {"metric": "Загальний обсяг закупівлі (МВт·год)",   "value": round(total_purchased, 3)},
        {"metric": "Покриття попиту (%)",                    "value": round(coverage_pct, 2)},
        {"metric": "Сумарні витрати на закупівлю (грн)",    "value": round(total_cost, 2)},
        {"metric": "Середньозважена ціна (грн/МВт·год)",    "value": round(weighted_avg_price, 2)},
    ]

    # Частки джерел у портфелі
    for _, row in plan_df.iterrows():
        share = (row["total_mwh"] / total_purchased * 100) if total_purchased > 0 else 0.0
        summary_rows.append({
            "metric": f"Частка {row[COL_SOURCE_ID]} у портфелі (%)",
            "value":  round(share, 2),
        })

    # Погодинний баланс
    balance_rows = []
    for t in T:
        col        = f"h{t:02d}"
        purchased  = plan_df[col].sum() if col in plan_df.columns else 0.0
        demand_val = forecast_df.loc[forecast_df[COL_HOUR] == t, COL_DEMAND].values
        demand_t   = demand_val[0] if len(demand_val) > 0 else 0.0
        balance_rows.append({
            "metric": f"Баланс година {t:02d}: закупівля − попит (МВт)",
            "value":  round(purchased - demand_t, 3),
        })
    summary_rows.extend(balance_rows)

    return pd.DataFrame(summary_rows)


# ─── Збереження результатів ───────────────────────────────────────────────────

def save_procurement_plan(
    plan_df:     pd.DataFrame,
    summary_df:  pd.DataFrame,
    output_path: str,
) -> None:
    """Зберігає procurement_plan.xlsx з аркушами 'plan' та 'summary'."""
    Logger().log_info(f"Збереження плану закупівлі: {output_path}")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        plan_df.to_excel(writer, sheet_name="plan", index=False)
        summary_df.to_excel(writer, sheet_name="summary", index=False)

    Logger().log_info(f"Файл збережено: {output_path}")


# ─── Головний оркестратор ─────────────────────────────────────────────────────

def run_optimization(
    forecast_path:       str,
    market_inputs_path:  str,
    output_path:         str,
) -> None:
    """Повний цикл оптимізації закупівель.

    Алгоритм (дані → звіт):
        1. load_forecast()              → forecast_df  [24 рядки: hour, demand]
        2. load_market_inputs()         → sources_df, policies_df
        3. validate_optimizer_inputs()  → ValueError якщо некоректні дані
        4. build_lp_model()             → LpProblem + змінні buy[s,t]
        5. solve_model()                → оптимальні обсяги {(s,t): x_mw}
        6. apply_discrete_rounding()    → коригування по qty_step_mw
        7. build_plan_dataframe()       → DataFrame аркуша 'plan'
        8. build_summary_dataframe()    → DataFrame аркуша 'summary'
        9. save_procurement_plan()      → procurement_plan.xlsx

    Сумісність:
        - forecast.xlsx може бути прямим виводом --mode predict (колонка 'function')
        - Всі лог-повідомлення — Ukrainian, через Logger() Singleton
    """
    Logger().log_info("=" * 45)
    Logger().log_info("[ МОДУЛЬ 2: ОПТИМІЗАТОР ЗАКУПІВЕЛЬ — СТАРТ ]")
    Logger().log_info("=" * 45)

    # 1–2: Завантаження даних
    forecast_df             = load_forecast(forecast_path)
    sources_df, policies_df = load_market_inputs(market_inputs_path)

    # 3: Валідація
    validate_optimizer_inputs(forecast_df, sources_df)

    # 4: Побудова моделі
    model, buy, sources, T = build_lp_model(forecast_df, sources_df, policies_df)

    # 5: Розв'язання
    solution = solve_model(model, buy, sources, T)

    # 6: Дискретне округлення
    solution = apply_discrete_rounding(solution, sources_df, forecast_df)

    # 7–8: Результуючі DataFrame-и
    plan_df    = build_plan_dataframe(solution, sources_df, T)
    summary_df = build_summary_dataframe(plan_df, forecast_df, sources_df)

    # 9: Збереження
    save_procurement_plan(plan_df, summary_df, output_path)

    # Підсумок
    total_cost      = plan_df["total_cost"].sum()
    total_purchased = plan_df["total_mwh"].sum()
    total_demand    = forecast_df[COL_DEMAND].sum()
    coverage        = total_purchased / total_demand * 100 if total_demand > 0 else 0

    Logger().log_info(f"Оптимізацію завершено.")
    Logger().log_info(f"  Сумарні витрати:      {total_cost:,.2f} грн")
    Logger().log_info(f"  Закуплено:            {total_purchased:,.1f} МВт·год")
    Logger().log_info(f"  Покриття попиту:      {coverage:.1f}%")
    Logger().log_info(f"  Результат збережено:  {output_path}")
    Logger().log_info("=" * 45)
