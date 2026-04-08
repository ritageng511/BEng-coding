import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import cvxpy as cp


# =========================
# 1. Parameters
# =========================
DT_HOURS = 0.5  # 30 min

BATTERY_CAPACITY_KWH = 5.0
BATTERY_P_CHARGE_MAX_KW = 2.5
BATTERY_P_DISCHARGE_MAX_KW = 2.5
ETA_CH = 0.95
ETA_DIS = 0.95
SOC_INIT_KWH = 2.5
TERMINAL_SOC_MIN_KWH = 2.5

EPS_BATTERY_THROUGHPUT = 1e-5  # tiny penalty for optimisation


# =========================
# 2. Load and preprocess
# =========================
def load_data(home_csv, ev_csv):
    home = pd.read_csv(home_csv)
    ev = pd.read_csv(ev_csv)

    home["timestamp"] = pd.to_datetime(home["timestamp"])
    ev["arrival_time"] = pd.to_datetime(ev["arrival_time"])
    ev["departure_time"] = pd.to_datetime(ev["departure_time"])

    home = home.sort_values("timestamp").reset_index(drop=True)
    ev = ev.sort_values("arrival_time").reset_index(drop=True)

    return home, ev


def preprocess_home(home):
    df = home.copy()
    df["pv_kwh"] = df["pv_kw"] * DT_HOURS
    df["load_kwh"] = df["base_load_kw"] * DT_HOURS
    return df


def discretise_ev_events(ev, timestamps):
    """
    Conservative rule:
    arrival -> round UP to next 30 min slot
    departure -> round DOWN to previous 30 min slot
    """
    ev2 = ev.copy()
    ev2["arrival_slot"] = ev2["arrival_time"].dt.ceil("30min")
    ev2["departure_slot"] = ev2["departure_time"].dt.floor("30min")

    ev2 = ev2[
        (ev2["departure_slot"] >= timestamps.min()) &
        (ev2["arrival_slot"] <= timestamps.max())
    ].copy()

    ev2["arrival_slot"] = ev2["arrival_slot"].clip(lower=timestamps.min(), upper=timestamps.max())
    ev2["departure_slot"] = ev2["departure_slot"].clip(lower=timestamps.min(), upper=timestamps.max())

    ev2 = ev2[ev2["departure_slot"] > ev2["arrival_slot"]].reset_index(drop=True)
    return ev2


# =========================
# 3. Helper functions
# =========================
def init_results(df):
    out = df.copy()

    cols = [
        "pv_to_load",
        "pv_to_battery",
        "pv_to_ev",
        "pv_to_grid",
        "battery_to_load",
        "grid_to_load",
        "grid_to_battery",
        "grid_to_ev",
        "ev_charge_kwh",
        "battery_charge_total",
        "battery_discharge_total",
        "soc_kwh",
        "grid_import_kwh",
        "grid_export_kwh",
        "import_cost_gbp",
        "export_revenue_gbp",
        "net_cost_gbp",
    ]
    for c in cols:
        out[c] = 0.0

    return out


def get_active_ev_event(ts, ev_df):
    mask = (ev_df["arrival_slot"] <= ts) & (ts < ev_df["departure_slot"])
    idx = ev_df.index[mask].tolist()
    return idx[0] if idx else None


def get_ev_remaining_energy(ts, event_idx, ev_df, results):
    row = ev_df.loc[event_idx]
    arr = row["arrival_slot"]
    req = row["required_energy_kwh"]

    charged_so_far = results.loc[
        (results["timestamp"] >= arr) & (results["timestamp"] < ts),
        "ev_charge_kwh"
    ].sum()

    remain = max(req - charged_so_far, 0.0)
    return remain


def build_ev_inputs(ev_df, timestamps):
    T = len(timestamps)
    ev_step_max_kwh = np.zeros(T)
    ts_series = pd.Series(timestamps)

    event_windows = []
    event_requirements = []

    for _, row in ev_df.iterrows():
        arr = row["arrival_slot"]
        dep = row["departure_slot"]
        req = row["required_energy_kwh"]
        step_max = row["max_charge_power_kw"] * DT_HOURS

        mask = ((ts_series >= arr) & (ts_series < dep)).to_numpy(dtype=float)
        if mask.sum() == 0:
            continue

        ev_step_max_kwh = np.maximum(ev_step_max_kwh, mask * step_max)
        event_windows.append(mask)
        event_requirements.append(req)

    return ev_step_max_kwh, event_windows, event_requirements


# =========================
# 4. Strategy 1: Self-consumption baseline
# =========================
def simulate_self_consumption(df, ev_df):
    out = init_results(df)

    soc = SOC_INIT_KWH
    charge_max_kwh = BATTERY_P_CHARGE_MAX_KW * DT_HOURS
    discharge_max_kwh = BATTERY_P_DISCHARGE_MAX_KW * DT_HOURS

    for i, row in out.iterrows():
        ts = row["timestamp"]
        pv = row["pv_kwh"]
        load = row["load_kwh"]
        import_tariff = row["import_tariff_gbp_per_kwh"]
        export_price = row["export_price_gbp_per_kwh"]

        # 1) PV -> load
        pv_to_load = min(pv, load)
        pv_left = pv - pv_to_load
        load_left = load - pv_to_load

        # 2) Battery -> load
        max_battery_delivery = min(discharge_max_kwh, soc * ETA_DIS)
        battery_to_load = min(load_left, max_battery_delivery)
        soc -= battery_to_load / ETA_DIS
        load_left -= battery_to_load

        # 3) Grid -> remaining load
        grid_to_load = load_left

        # 4) Excess PV -> battery
        battery_room = max(BATTERY_CAPACITY_KWH - soc, 0.0)
        max_charge_input = min(charge_max_kwh, battery_room / ETA_CH if ETA_CH > 0 else 0.0)
        pv_to_battery = min(pv_left, max_charge_input)
        soc += ETA_CH * pv_to_battery
        pv_left -= pv_to_battery

        # 5) Excess PV -> EV, then grid -> EV if needed
        pv_to_ev = 0.0
        grid_to_ev = 0.0

        active_ev = get_active_ev_event(ts, ev_df)
        if active_ev is not None:
            ev_row = ev_df.loc[active_ev]
            ev_step_max = ev_row["max_charge_power_kw"] * DT_HOURS
            ev_remain = get_ev_remaining_energy(ts, active_ev, ev_df, out)

            pv_to_ev = min(pv_left, ev_step_max, ev_remain)
            pv_left -= pv_to_ev
            ev_remain -= pv_to_ev

            grid_to_ev = min(ev_step_max - pv_to_ev, ev_remain)

        # 6) Remaining PV -> export
        pv_to_grid = pv_left

        grid_import_kwh = grid_to_load + grid_to_ev
        grid_export_kwh = pv_to_grid

        import_cost = grid_import_kwh * import_tariff
        export_revenue = grid_export_kwh * export_price
        net_cost = import_cost - export_revenue

        out.at[i, "pv_to_load"] = pv_to_load
        out.at[i, "pv_to_battery"] = pv_to_battery
        out.at[i, "pv_to_ev"] = pv_to_ev
        out.at[i, "pv_to_grid"] = pv_to_grid
        out.at[i, "battery_to_load"] = battery_to_load
        out.at[i, "grid_to_load"] = grid_to_load
        out.at[i, "grid_to_battery"] = 0.0
        out.at[i, "grid_to_ev"] = grid_to_ev
        out.at[i, "ev_charge_kwh"] = pv_to_ev + grid_to_ev
        out.at[i, "battery_charge_total"] = pv_to_battery
        out.at[i, "battery_discharge_total"] = battery_to_load
        out.at[i, "soc_kwh"] = soc
        out.at[i, "grid_import_kwh"] = grid_import_kwh
        out.at[i, "grid_export_kwh"] = grid_export_kwh
        out.at[i, "import_cost_gbp"] = import_cost
        out.at[i, "export_revenue_gbp"] = export_revenue
        out.at[i, "net_cost_gbp"] = net_cost

    # Optional terminal SOC correction
    if out["soc_kwh"].iloc[-1] < TERMINAL_SOC_MIN_KWH:
        deficit = TERMINAL_SOC_MIN_KWH - out["soc_kwh"].iloc[-1]
        extra_grid_to_battery = deficit / ETA_CH
        last_idx = out.index[-1]
        last_tariff = out.at[last_idx, "import_tariff_gbp_per_kwh"]

        out.at[last_idx, "soc_kwh"] += deficit
        out.at[last_idx, "grid_to_battery"] += extra_grid_to_battery
        out.at[last_idx, "battery_charge_total"] += extra_grid_to_battery
        out.at[last_idx, "grid_import_kwh"] += extra_grid_to_battery
        out.at[last_idx, "import_cost_gbp"] += extra_grid_to_battery * last_tariff
        out.at[last_idx, "net_cost_gbp"] += extra_grid_to_battery * last_tariff

    return out


# =========================
# 5. Strategy 2: Full cost optimisation + smart EV
# =========================
def optimise_full_cost_with_smart_ev(df, ev_df):
    T = len(df)

    pv = df["pv_kwh"].to_numpy()
    load = df["load_kwh"].to_numpy()
    import_tariff = df["import_tariff_gbp_per_kwh"].to_numpy()
    export_price = df["export_price_gbp_per_kwh"].to_numpy()

    charge_max_kwh = BATTERY_P_CHARGE_MAX_KW * DT_HOURS
    discharge_max_kwh = BATTERY_P_DISCHARGE_MAX_KW * DT_HOURS

    ev_step_max_kwh, event_windows, event_requirements = build_ev_inputs(ev_df, df["timestamp"])

    pv_to_load = cp.Variable(T, nonneg=True)
    pv_to_battery = cp.Variable(T, nonneg=True)
    pv_to_ev = cp.Variable(T, nonneg=True)
    pv_to_grid = cp.Variable(T, nonneg=True)

    battery_to_load = cp.Variable(T, nonneg=True)
    grid_to_load = cp.Variable(T, nonneg=True)
    grid_to_battery = cp.Variable(T, nonneg=True)
    grid_to_ev = cp.Variable(T, nonneg=True)

    soc = cp.Variable(T + 1)

    constraints = [soc[0] == SOC_INIT_KWH]

    for t in range(T):
        constraints += [
            pv_to_load[t] + battery_to_load[t] + grid_to_load[t] == load[t]
        ]
        constraints += [
            pv_to_load[t] + pv_to_battery[t] + pv_to_ev[t] + pv_to_grid[t] == pv[t]
        ]
        constraints += [
            soc[t + 1] == soc[t]
            + ETA_CH * (pv_to_battery[t] + grid_to_battery[t])
            - battery_to_load[t] / ETA_DIS
        ]
        constraints += [
            soc[t] >= 0,
            soc[t] <= BATTERY_CAPACITY_KWH
        ]
        constraints += [
            pv_to_battery[t] + grid_to_battery[t] <= charge_max_kwh,
            battery_to_load[t] <= discharge_max_kwh
        ]
        constraints += [
            pv_to_ev[t] + grid_to_ev[t] <= ev_step_max_kwh[t]
        ]

    constraints += [
        soc[T] >= TERMINAL_SOC_MIN_KWH,
        soc[T] <= BATTERY_CAPACITY_KWH
    ]

    ev_total_charge = pv_to_ev + grid_to_ev
    for mask, req in zip(event_windows, event_requirements):
        constraints += [
            cp.sum(cp.multiply(mask, ev_total_charge)) >= req
        ]

    grid_import = grid_to_load + grid_to_battery + grid_to_ev
    grid_export = pv_to_grid

    total_cost = cp.sum(
        cp.multiply(import_tariff, grid_import)
        - cp.multiply(export_price, grid_export)
    )

    throughput_penalty = EPS_BATTERY_THROUGHPUT * cp.sum(
        pv_to_battery + grid_to_battery + battery_to_load
    )

    problem = cp.Problem(cp.Minimize(total_cost + throughput_penalty), constraints)

    tried = []
    for solver in [cp.ECOS, cp.OSQP, cp.SCS]:
        try:
            problem.solve(solver=solver, verbose=False)
            tried.append(str(solver))
            if problem.status in ["optimal", "optimal_inaccurate"]:
                break
        except Exception:
            tried.append(f"{solver}_failed")

    if problem.status not in ["optimal", "optimal_inaccurate"]:
        raise RuntimeError(f"Optimisation failed. status={problem.status}, tried={tried}")

    out = init_results(df)

    out["pv_to_load"] = np.maximum(pv_to_load.value, 0)
    out["pv_to_battery"] = np.maximum(pv_to_battery.value, 0)
    out["pv_to_ev"] = np.maximum(pv_to_ev.value, 0)
    out["pv_to_grid"] = np.maximum(pv_to_grid.value, 0)
    out["battery_to_load"] = np.maximum(battery_to_load.value, 0)
    out["grid_to_load"] = np.maximum(grid_to_load.value, 0)
    out["grid_to_battery"] = np.maximum(grid_to_battery.value, 0)
    out["grid_to_ev"] = np.maximum(grid_to_ev.value, 0)
    out["ev_charge_kwh"] = out["pv_to_ev"] + out["grid_to_ev"]
    out["battery_charge_total"] = out["pv_to_battery"] + out["grid_to_battery"]
    out["battery_discharge_total"] = out["battery_to_load"]
    out["soc_kwh"] = soc.value[1:]

    out["grid_import_kwh"] = out["grid_to_load"] + out["grid_to_battery"] + out["grid_to_ev"]
    out["grid_export_kwh"] = out["pv_to_grid"]

    out["import_cost_gbp"] = out["grid_import_kwh"] * out["import_tariff_gbp_per_kwh"]
    out["export_revenue_gbp"] = out["grid_export_kwh"] * out["export_price_gbp_per_kwh"]
    out["net_cost_gbp"] = out["import_cost_gbp"] - out["export_revenue_gbp"]

    return out, problem.status


# =========================
# 6. Verification
# =========================
def verify_results(results, ev_df, label="strategy", solver_status="N/A"):
    household_residual = (
        results["pv_to_load"] +
        results["battery_to_load"] +
        results["grid_to_load"] -
        results["load_kwh"]
    )

    pv_residual = (
        results["pv_to_load"] +
        results["pv_to_battery"] +
        results["pv_to_ev"] +
        results["pv_to_grid"] -
        results["pv_kwh"]
    )

    charge_max_kwh = BATTERY_P_CHARGE_MAX_KW * DT_HOURS
    discharge_max_kwh = BATTERY_P_DISCHARGE_MAX_KW * DT_HOURS

    ev_records = []
    for j, ev_row in ev_df.iterrows():
        arr = ev_row["arrival_slot"]
        dep = ev_row["departure_slot"]
        req = ev_row["required_energy_kwh"]

        delivered = results.loc[
            (results["timestamp"] >= arr) & (results["timestamp"] < dep),
            "ev_charge_kwh"
        ].sum()

        ev_records.append({
            "event_id": j,
            "required_energy_kwh": req,
            "delivered_energy_kwh": delivered,
            "met_by_departure": delivered + 1e-8 >= req,
            "shortfall_kwh": max(req - delivered, 0.0)
        })

    ev_check = pd.DataFrame(ev_records)

    checks = {
        "strategy": label,
        "solver_status": solver_status,
        "max_abs_household_balance_error": float(np.abs(household_residual).max()),
        "max_abs_pv_balance_error": float(np.abs(pv_residual).max()),
        "soc_min_kwh": float(results["soc_kwh"].min()),
        "soc_max_kwh": float(results["soc_kwh"].max()),
        "final_soc_kwh": float(results["soc_kwh"].iloc[-1]),
        "battery_charge_max_observed_kwh": float(results["battery_charge_total"].max()),
        "battery_discharge_max_observed_kwh": float(results["battery_discharge_total"].max()),
        "soc_bounds_ok": bool(results["soc_kwh"].between(-1e-8, BATTERY_CAPACITY_KWH + 1e-8).all()),
        "battery_charge_limit_ok": bool((results["battery_charge_total"] <= charge_max_kwh + 1e-8).all()),
        "battery_discharge_limit_ok": bool((results["battery_discharge_total"] <= discharge_max_kwh + 1e-8).all()),
        "terminal_soc_ok": bool(results["soc_kwh"].iloc[-1] >= TERMINAL_SOC_MIN_KWH - 1e-8),
        "ev_events_total": int(len(ev_check)),
        "ev_events_met": int(ev_check["met_by_departure"].sum()) if len(ev_check) else 0,
        "ev_success_rate": float(ev_check["met_by_departure"].mean()) if len(ev_check) else np.nan,
        "max_ev_shortfall_kwh": float(ev_check["shortfall_kwh"].max()) if len(ev_check) else 0.0,
    }

    return checks, ev_check


# =========================
# 7. Summary with requested outputs
# =========================
def summarise_results(results, checks, label):
    summary = pd.Series({
        "strategy": label,

        # 你要求的总量
        "pv_total_output_kwh": results["pv_kwh"].sum(),
        "base_total_usage_kwh": results["load_kwh"].sum(),
        "ev_total_usage_kwh": results["ev_charge_kwh"].sum(),
        "grid_total_import_kwh": results["grid_import_kwh"].sum(),
        "grid_total_export_kwh": results["grid_export_kwh"].sum(),
        "grid_total_import_cost_gbp": results["import_cost_gbp"].sum(),
        "grid_total_export_revenue_gbp": results["export_revenue_gbp"].sum(),

        # 其他有用指标
        "pv_to_load_kwh": results["pv_to_load"].sum(),
        "pv_to_battery_kwh": results["pv_to_battery"].sum(),
        "pv_to_ev_kwh": results["pv_to_ev"].sum(),
        "battery_to_load_kwh": results["battery_to_load"].sum(),
        "grid_to_load_kwh": results["grid_to_load"].sum(),
        "grid_to_battery_kwh": results["grid_to_battery"].sum(),
        "grid_to_ev_kwh": results["grid_to_ev"].sum(),
        "net_cost_gbp": results["net_cost_gbp"].sum(),
        "final_soc_kwh": results["soc_kwh"].iloc[-1],
        "ev_success_rate": checks["ev_success_rate"],
        "max_ev_shortfall_kwh": checks["max_ev_shortfall_kwh"],
        "solver_status": checks["solver_status"],
    })
    return summary


# =========================
# 8. Plot comparison
# =========================
def plot_comparison(results_sc, results_opt):
    plt.figure(figsize=(12, 4))
    plt.plot(results_sc["timestamp"], results_sc["soc_kwh"], label="Self-consumption")
    plt.plot(results_opt["timestamp"], results_opt["soc_kwh"], label="Full optimisation + smart EV")
    plt.title("Battery SOC comparison")
    plt.ylabel("SOC (kWh)")
    plt.legend()
    plt.tight_layout()
    plt.show()

    sc_daily = results_sc.groupby(results_sc["timestamp"].dt.date)["net_cost_gbp"].sum()
    opt_daily = results_opt.groupby(results_opt["timestamp"].dt.date)["net_cost_gbp"].sum()

    plt.figure(figsize=(12, 4))
    plt.plot(sc_daily.index, sc_daily.values, label="Self-consumption")
    plt.plot(opt_daily.index, opt_daily.values, label="Full optimisation + smart EV")
    plt.title("Daily net cost comparison")
    plt.ylabel("£ / day")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(12, 4))
    plt.plot(results_sc["timestamp"], results_sc["ev_charge_kwh"], label="Self-consumption")
    plt.plot(results_opt["timestamp"], results_opt["ev_charge_kwh"], label="Full optimisation + smart EV")
    plt.title("EV charging comparison")
    plt.ylabel("EV charge per step (kWh)")
    plt.legend()
    plt.tight_layout()
    plt.show()


# =========================
# 9. Main
# =========================
def main():
    home_csv = "caseA_smart_home_30min_summer.csv"
    ev_csv = "caseA_ev_events.csv"

    home_raw, ev_raw = load_data(home_csv, ev_csv)
    home = preprocess_home(home_raw)
    ev = discretise_ev_events(ev_raw, home["timestamp"])

    # Strategy 1
    results_sc = simulate_self_consumption(home, ev)
    checks_sc, ev_check_sc = verify_results(
        results_sc, ev, label="self_consumption", solver_status="N/A"
    )
    summary_sc = summarise_results(results_sc, checks_sc, "self_consumption")

    # Strategy 2
    results_opt, solver_status = optimise_full_cost_with_smart_ev(home, ev)
    checks_opt, ev_check_opt = verify_results(
        results_opt, ev, label="full_optimisation_smart_ev", solver_status=solver_status
    )
    summary_opt = summarise_results(results_opt, checks_opt, "full_optimisation_smart_ev")

    comparison = pd.concat([summary_sc, summary_opt], axis=1).T

    print("\n=== Comparison summary ===")
    print(comparison)

    print("\n=== Verification: self_consumption ===")
    for k, v in checks_sc.items():
        print(f"{k}: {v}")

    print("\n=== Verification: full_optimisation_smart_ev ===")
    for k, v in checks_opt.items():
        print(f"{k}: {v}")

    # Save outputs
    results_sc.to_csv("results_self_consumption.csv", index=False)
    results_opt.to_csv("results_full_optimisation_smart_ev.csv", index=False)

    ev_check_sc.to_csv("ev_check_self_consumption.csv", index=False)
    ev_check_opt.to_csv("ev_check_full_optimisation_smart_ev.csv", index=False)

    comparison.to_csv("comparison_summary.csv", index=False)

    plot_comparison(results_sc, results_opt)


if __name__ == "__main__":
    main()