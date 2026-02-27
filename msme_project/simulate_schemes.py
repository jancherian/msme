"""
simulate_schemes.py — Phase 3
Simulates the impact of government schemes on eligible MSMEs.
"""

import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ── 1. Load data ────────────────────────────────────────────────────────────
def load_data():
    """Load MSME and scheme CSVs, return as two DataFrames."""
    msme_df = pd.read_csv(os.path.join(BASE_DIR, "data", "msme_data.csv"))
    scheme_df = pd.read_csv(os.path.join(BASE_DIR, "data", "scheme_data.csv"))
    return msme_df, scheme_df


# ── 2. Eligibility check ───────────────────────────────────────────────────
def check_eligibility(msme_row, scheme_row) -> bool:
    """
    Returns True if the MSME qualifies for the scheme based on
    sector, category, and location criteria.
    """
    # Sector check
    eligible_sectors = str(scheme_row["Eligible_Sectors"])
    if eligible_sectors != "All":
        if msme_row["Sector"] not in [s.strip() for s in eligible_sectors.split(",")]:
            return False

    # Category check
    target_cat = str(scheme_row["Target_Category"])
    if target_cat != "All":
        if msme_row["Category"] != target_cat:
            return False

    # Location check
    location_criteria = str(scheme_row["Location_Criteria"])
    if location_criteria != "Any":
        if msme_row["Location_Type"] != location_criteria:
            return False

    return True


# ── 3. Impact simulation ───────────────────────────────────────────────────
def simulate_impact(msme_row, scheme_row) -> dict:
    """
    Compute revenue and employment impact of a scheme on an MSME.
    """
    rev_before = msme_row["Annual_Revenue"]
    rev_after = rev_before * (1 + scheme_row["Impact_Factor_Revenue"] / 100)
    jobs_before = msme_row["Number_of_Employees"]
    jobs_added = scheme_row["Impact_Factor_Employment"]

    return {
        "revenue_before": rev_before,
        "revenue_after": round(rev_after, 2),
        "revenue_gain": round(rev_after - rev_before, 2),
        "jobs_before": jobs_before,
        "jobs_after": jobs_before + jobs_added,
        "jobs_added": jobs_added,
        "subsidy_cost": scheme_row["Max_Subsidy_Amount"],
    }


# ── 4. Eligible schemes for a single MSME ──────────────────────────────────
def get_eligible_schemes_for_msme(msme_row, schemes_df) -> list[dict]:
    """
    Return a list of dicts — one per eligible scheme — containing
    scheme info merged with impact simulation results.
    """
    results = []
    for _, scheme_row in schemes_df.iterrows():
        if check_eligibility(msme_row, scheme_row):
            impact = simulate_impact(msme_row, scheme_row)
            results.append(
                {
                    "Scheme_ID": scheme_row["Scheme_ID"],
                    "Scheme_Name": scheme_row["Scheme_Name"],
                    **impact,
                }
            )
    return results


# ── 5. Full simulation table ───────────────────────────────────────────────
def build_full_simulation_table(msme_df, scheme_df) -> pd.DataFrame:
    """
    Cross-join every MSME × every scheme, flag eligibility,
    and compute impact for eligible pairs.
    """
    rows = []
    for _, msme in msme_df.iterrows():
        for _, scheme in scheme_df.iterrows():
            eligible = check_eligibility(msme, scheme)
            if eligible:
                impact = simulate_impact(msme, scheme)
            else:
                impact = {
                    "revenue_before": msme["Annual_Revenue"],
                    "revenue_after": msme["Annual_Revenue"],
                    "revenue_gain": 0,
                    "jobs_before": msme["Number_of_Employees"],
                    "jobs_after": msme["Number_of_Employees"],
                    "jobs_added": 0,
                    "subsidy_cost": 0,
                }

            rows.append(
                {
                    "MSME_ID": msme["MSME_ID"],
                    "Scheme_ID": scheme["Scheme_ID"],
                    "Scheme_Name": scheme["Scheme_Name"],
                    "Is_Eligible": eligible,
                    "Revenue_Before": impact["revenue_before"],
                    "Revenue_After": impact["revenue_after"],
                    "Revenue_Gain": impact["revenue_gain"],
                    "Jobs_Before": impact["jobs_before"],
                    "Jobs_After": impact["jobs_after"],
                    "Jobs_Added": impact["jobs_added"],
                    "Subsidy_Cost": impact["subsidy_cost"],
                }
            )

    return pd.DataFrame(rows)


# ── Main execution ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    msme_df, scheme_df = load_data()
    print(f"Loaded {len(msme_df)} MSMEs and {len(scheme_df)} schemes.\n")

    sim_df = build_full_simulation_table(msme_df, scheme_df)

    # Save results
    out_path = os.path.join(BASE_DIR, "data", "simulation_results.csv")
    sim_df.to_csv(out_path, index=False)

    eligible_count = sim_df["Is_Eligible"].sum()
    print(f"Simulation complete! {eligible_count} eligible MSME-scheme pairs found.")
    print(f"Results saved → {out_path}  ({len(sim_df)} total rows)")
