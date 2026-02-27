"""
optimize.py — Phase 4
Greedy budget-constrained allocation of government schemes to MSMEs.
"""

import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def optimize_allocation(
    budget: float,
    revenue_weight: float = 0.6,
    employment_weight: float = 0.4,
) -> dict:
    """
    Greedy knapsack-style optimizer that allocates schemes to MSMEs
    to maximise a weighted impact score within a fixed budget.

    Parameters
    ----------
    budget : float
        Total subsidy budget available (₹).
    revenue_weight : float
        Weight for revenue gain in the scoring function.
    employment_weight : float
        Weight for employment gain in the scoring function.

    Returns
    -------
    dict with keys:
        selected, rejected, total_budget, total_allocated,
        total_revenue_gain, total_jobs_added
    """
    # ── 1. Load eligible pairs only ─────────────────────────────────────────
    sim_path = os.path.join(BASE_DIR, "data", "simulation_results.csv")
    sim_df = pd.read_csv(sim_path)
    eligible_df = sim_df[sim_df["Is_Eligible"] == True].copy()

    # ── 2. Weighted score ───────────────────────────────────────────────────
    eligible_df["Weighted_Score"] = (
        revenue_weight * eligible_df["Revenue_Gain"]
        + employment_weight * eligible_df["Jobs_Added"] * 100_000
    )

    # ── 3. Sort by score descending ─────────────────────────────────────────
    eligible_df = eligible_df.sort_values("Weighted_Score", ascending=False).reset_index(drop=True)

    # ── 4. Greedy selection ─────────────────────────────────────────────────
    remaining_budget = budget
    selected_msmes = set()
    selected_rows = []
    rejected_rows = []

    for _, row in eligible_df.iterrows():
        msme_id = row["MSME_ID"]

        if msme_id in selected_msmes:
            rejected_rows.append({**row.to_dict(), "Rejection_Reason": "Already selected for another scheme"})
            continue

        if row["Subsidy_Cost"] > remaining_budget:
            rejected_rows.append({**row.to_dict(), "Rejection_Reason": "Budget exceeded"})
            continue

        # Select this pair
        selected_rows.append(row.to_dict())
        selected_msmes.add(msme_id)
        remaining_budget -= row["Subsidy_Cost"]

    # ── 5. Find MSMEs with no eligible scheme at all ────────────────────────
    msme_all_path = os.path.join(BASE_DIR, "data", "msme_data.csv")
    msme_df = pd.read_csv(msme_all_path)
    all_msme_ids = set(msme_df["MSME_ID"])
    eligible_msme_ids = set(eligible_df["MSME_ID"])

    for msme_id in all_msme_ids - eligible_msme_ids:
        rejected_rows.append({
            "MSME_ID": msme_id,
            "Scheme_ID": None,
            "Scheme_Name": None,
            "Is_Eligible": False,
            "Revenue_Before": 0,
            "Revenue_After": 0,
            "Revenue_Gain": 0,
            "Jobs_Before": 0,
            "Jobs_After": 0,
            "Jobs_Added": 0,
            "Subsidy_Cost": 0,
            "Weighted_Score": 0,
            "Rejection_Reason": "No eligible scheme",
        })

    selected_df = pd.DataFrame(selected_rows)
    rejected_df = pd.DataFrame(rejected_rows)

    return {
        "selected": selected_df,
        "rejected": rejected_df,
        "total_budget": budget,
        "total_allocated": selected_df["Subsidy_Cost"].sum() if len(selected_df) else 0,
        "total_revenue_gain": selected_df["Revenue_Gain"].sum() if len(selected_df) else 0,
        "total_jobs_added": selected_df["Jobs_Added"].sum() if len(selected_df) else 0,
    }


# ── Main — test run ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    result = optimize_allocation(budget=5_000_000, revenue_weight=0.6, employment_weight=0.4)

    sel = result["selected"]
    rej = result["rejected"]

    print("=" * 60)
    print("  MSME SCHEME ALLOCATION — OPTIMIZATION SUMMARY")
    print("=" * 60)
    print(f"  Total Budget         : ₹{result['total_budget']:>14,.0f}")
    print(f"  Total Allocated      : ₹{result['total_allocated']:>14,.0f}")
    print(f"  Budget Utilisation   :  {result['total_allocated'] / result['total_budget'] * 100:.1f}%")
    print(f"  MSMEs Selected       :  {len(sel)}")
    print(f"  Total Revenue Gain   : ₹{result['total_revenue_gain']:>14,.0f}")
    print(f"  Total Jobs Added     :  {result['total_jobs_added']:.0f}")
    print("=" * 60)

    if len(sel):
        print("\nTop 10 Selected MSME-Scheme Pairs:")
        print("-" * 60)
        top = sel.head(10)[["MSME_ID", "Scheme_Name", "Revenue_Gain", "Jobs_Added", "Subsidy_Cost"]]
        print(top.to_string(index=False))

    print(f"\nRejected pairs: {len(rej)}")
    if len(rej):
        reason_counts = rej["Rejection_Reason"].value_counts()
        for reason, count in reason_counts.items():
            print(f"  • {reason}: {count}")
