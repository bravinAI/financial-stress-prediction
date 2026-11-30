"""Deterministic, row-local feature engineering for the liquidity stress task.

All derived fields use only the six historical months and profile/activity fields
available in a row. This module does not inspect labels, fit population statistics,
read Test.csv, or write files. Apply it separately to each row frame; fit imputers,
encoders, and scalers later inside the validation fold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

INFLOW_FAMILIES = ("transfer_from_bank", "received", "deposit")
OUTFLOW_FAMILIES = ("paybill", "merchantpay", "mm_send", "withdraw")
MONTHS = tuple(range(1, 7))  # M1 is most recent; M6 is oldest per the dictionary.


def _sum_columns(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    if not columns:
        return pd.Series(0.0, index=frame.index)
    return frame.loc[:, columns].sum(axis=1)


def log1p_numeric_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Replace skewed nonnegative money/count columns with log1p versions.

    This is a deterministic per-value transform (no global fit). It leaves age,
    the activity proportion, and categorical fields unchanged.
    """
    if "ID" in frame.columns or "liquidity_stress_next_30d" in frame.columns:
        raise ValueError("Pass predictors only; remove ID and target first")
    result = frame.copy()
    columns = [c for c in result.select_dtypes(include=["number"]).columns
               if c == "arpu" or c.startswith("m")]
    for column in columns:
        values = result[column]
        if (values.dropna() < 0).any():
            raise ValueError(f"log1p requires nonnegative values; found negative {column}")
        result[column] = np.log1p(values)
    return result


def engineer_financial_features(frame: pd.DataFrame, *, add_log1p: bool = True) -> pd.DataFrame:
    """Add six-month cash-flow proxies, stability ratios, and time contrasts.

    Inflow proxy = bank transfers from bank + received transfers + deposits.
    Outflow proxy = bill payments + merchant payments + peer-to-peer sends +
    cash withdrawals. These groupings are explicit hypotheses based on the data
    dictionary, not verified accounting totals. Ratios use +1 denominators to
    remain finite for zero-flow rows. All fields are computable at prediction time.
    """
    if "ID" in frame.columns or "liquidity_stress_next_30d" in frame.columns:
        raise ValueError("Pass predictors only; remove ID and target first")
    result = frame.copy()
    monthly_inflow = {}
    monthly_outflow = {}
    monthly_inflow_volume = {}
    monthly_outflow_volume = {}

    for month in MONTHS:
        incoming_value = [f"m{month}_{family}_total_value" for family in INFLOW_FAMILIES]
        outgoing_value = [f"m{month}_{family}_total_value" for family in OUTFLOW_FAMILIES]
        incoming_volume = [f"m{month}_{family}_volume" for family in INFLOW_FAMILIES]
        outgoing_volume = [f"m{month}_{family}_volume" for family in OUTFLOW_FAMILIES]
        required = incoming_value + outgoing_value + incoming_volume + outgoing_volume + [f"m{month}_daily_avg_bal"]
        missing = [name for name in required if name not in result.columns]
        if missing:
            raise KeyError(f"Missing dictionary-defined inputs: {missing}")
        inflow = _sum_columns(result, incoming_value)
        outflow = _sum_columns(result, outgoing_value)
        in_volume = _sum_columns(result, incoming_volume)
        out_volume = _sum_columns(result, outgoing_volume)
        monthly_inflow[month] = inflow
        monthly_outflow[month] = outflow
        monthly_inflow_volume[month] = in_volume
        monthly_outflow_volume[month] = out_volume
        net = inflow - outflow
        total = inflow + outflow
        result[f"derived_m{month}_inflow_value"] = inflow
        result[f"derived_m{month}_outflow_value"] = outflow
        result[f"derived_m{month}_net_flow"] = net
        result[f"derived_m{month}_inflow_volume"] = in_volume
        result[f"derived_m{month}_outflow_volume"] = out_volume
        result[f"derived_m{month}_outflow_share"] = outflow / (total + 1.0)
        result[f"derived_m{month}_net_flow_margin"] = net / (total + 1.0)
        result[f"derived_m{month}_log_inflow_outflow_gap"] = np.log1p(inflow) - np.log1p(outflow)
        balance = result[f"m{month}_daily_avg_bal"]
        result[f"derived_m{month}_balance_to_outflow"] = balance / (outflow + 1.0)
        result[f"derived_m{month}_no_inflow"] = (inflow == 0).astype("int8")
        result[f"derived_m{month}_no_outflow"] = (outflow == 0).astype("int8")

    in_total = sum(monthly_inflow.values())
    out_total = sum(monthly_outflow.values())
    in_volume_total = sum(monthly_inflow_volume.values())
    out_volume_total = sum(monthly_outflow_volume.values())
    combined = in_total + out_total
    net_total = in_total - out_total
    result["derived_inflow_value_6m"] = in_total
    result["derived_outflow_value_6m"] = out_total
    result["derived_net_flow_6m"] = net_total
    result["derived_inflow_volume_6m"] = in_volume_total
    result["derived_outflow_volume_6m"] = out_volume_total
    result["derived_total_flow_value_6m"] = combined
    result["derived_outflow_share_6m"] = out_total / (combined + 1.0)
    result["derived_net_flow_margin_6m"] = net_total / (combined + 1.0)
    result["derived_log_outflow_inflow_gap_6m"] = np.log1p(out_total) - np.log1p(in_total)
    result["derived_zero_inflow_months"] = sum((monthly_inflow[m] == 0).astype("int8") for m in MONTHS)
    result["derived_zero_outflow_months"] = sum((monthly_outflow[m] == 0).astype("int8") for m in MONTHS)
    result["derived_active_families_6m"] = sum(
        (_sum_columns(result, [f"m{m}_{family}_volume" for m in MONTHS]) > 0).astype("int8")
        for family in INFLOW_FAMILIES + OUTFLOW_FAMILIES
    )

    recent = (1, 2, 3)
    older = (4, 5, 6)
    for label, months in (("recent3", recent), ("older3", older)):
        period_in = sum(monthly_inflow[m] for m in months)
        period_out = sum(monthly_outflow[m] for m in months)
        result[f"derived_{label}_inflow_value"] = period_in
        result[f"derived_{label}_outflow_value"] = period_out
        result[f"derived_{label}_net_flow"] = period_in - period_out
    result["derived_inflow_log_change_recent_vs_older"] = (
        np.log1p(result["derived_recent3_inflow_value"]) - np.log1p(result["derived_older3_inflow_value"]))
    result["derived_outflow_log_change_recent_vs_older"] = (
        np.log1p(result["derived_recent3_outflow_value"]) - np.log1p(result["derived_older3_outflow_value"]))
    result["derived_net_flow_change_recent_vs_older"] = (
        result["derived_recent3_net_flow"] - result["derived_older3_net_flow"])

    balance_cols = [f"m{m}_daily_avg_bal" for m in MONTHS]
    balances = result[balance_cols]
    balance_mean = balances.mean(axis=1)
    monthly_outflow_mean = out_total / len(MONTHS)
    result["derived_balance_mean_6m"] = balance_mean
    result["derived_balance_min_6m"] = balances.min(axis=1)
    result["derived_balance_std_6m"] = balances.std(axis=1, ddof=0)
    result["derived_balance_change_m1_m6"] = result["m1_daily_avg_bal"] - result["m6_daily_avg_bal"]
    result["derived_balance_log_change_m1_m6"] = (
        np.log1p(result["m1_daily_avg_bal"]) - np.log1p(result["m6_daily_avg_bal"]))
    result["derived_balance_to_monthly_outflow_6m"] = balance_mean / (monthly_outflow_mean + 1.0)
    result["derived_log_balance_monthly_outflow_gap_6m"] = (
        np.log1p(balance_mean) - np.log1p(monthly_outflow_mean))

    if add_log1p:
        log_columns = [c for c in result.select_dtypes(include=["number"]).columns
                       if c == "arpu" or c.startswith("m")]
        # Include logs of the original heavy-tailed raw variables only, not a second
        # log of newly engineered columns; calculations above use raw inputs.
        log_features = {}
        for column in log_columns:
            if column in frame.columns:
                values = frame[column]
                if (values.dropna() < 0).any():
                    raise ValueError(f"log1p requires nonnegative values; found negative {column}")
                log_features[f"derived_log1p_{column}"] = np.log1p(values)
        if log_features:
            result = pd.concat([result, pd.DataFrame(log_features, index=frame.index)], axis=1)
    return result
