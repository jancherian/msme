"""
generate_data.py — Phase 1
Generates synthetic but realistic MSME data and government scheme data.
"""

import numpy as np
import pandas as pd
import os

# ── Reproducibility ──────────────────────────────────────────────────────────
np.random.seed(42)

N = 300  # number of MSME records

# ── Helper arrays ────────────────────────────────────────────────────────────
sectors = ["Manufacturing", "Retail", "Textile", "Food Processing", "IT Services"]
ownership_types = ["Proprietorship", "Partnership", "Pvt Ltd"]
categories = ["Micro", "Small", "Medium"]
location_types = ["Urban", "Semi-Urban", "Rural"]

# ── 1.  Base columns ────────────────────────────────────────────────────────
msme_ids = [f"M{str(i).zfill(3)}" for i in range(1, N + 1)]

sector = np.random.choice(sectors, N)
years_of_operation = np.random.randint(1, 26, N)
ownership_type = np.random.choice(ownership_types, N, p=[0.45, 0.30, 0.25])

# Category distribution weighted towards Micro (realistic for India)
category = np.random.choice(categories, N, p=[0.50, 0.35, 0.15])

location_type = np.random.choice(location_types, N, p=[0.40, 0.35, 0.25])

# ── 2.  Revenue — correlated with category & years ──────────────────────────
base_revenue = np.where(
    np.array(category) == "Micro",
    np.random.uniform(100_000, 5_000_000, N),
    np.where(
        np.array(category) == "Small",
        np.random.uniform(3_000_000, 20_000_000, N),
        np.random.uniform(10_000_000, 50_000_000, N),
    ),
)
# Older businesses tend to earn more
experience_factor = 1 + (years_of_operation / 25) * 0.3
annual_revenue = np.round(base_revenue * experience_factor, -3)
annual_revenue = np.clip(annual_revenue, 100_000, 50_000_000)

# ── 3.  Revenue-driven score helper (higher revenue → better scores) ───────
# Normalised revenue percentile (0-1) used to bias scores upward
rev_percentile = (annual_revenue - annual_revenue.min()) / (
    annual_revenue.max() - annual_revenue.min()
)


def correlated_score(low, high, bias_strength=0.5):
    """Generate scores correlated with revenue percentile."""
    base = np.random.uniform(low, high, N)
    biased = base + (high - low) * rev_percentile * bias_strength
    return np.clip(np.round(biased, 2), low, high)


# ── 4.  Financials ──────────────────────────────────────────────────────────
revenue_growth_rate = np.round(
    np.clip(
        np.random.normal(12, 10, N) + rev_percentile * 8,
        -5,
        40,
    ),
    2,
)

profit_margin = np.round(
    np.clip(
        np.random.normal(18, 10, N) + rev_percentile * 10,
        0,
        50,
    ),
    2,
)

debt_outstanding = np.round(
    np.clip(
        annual_revenue * np.random.uniform(0.0, 0.15, N),
        0,
        5_000_000,
    ),
    -2,
)

loan_to_revenue_ratio = np.round(
    np.clip(debt_outstanding / annual_revenue, 0, 2), 2
)

# ── 5.  Operations ─────────────────────────────────────────────────────────
number_of_employees = np.where(
    np.array(category) == "Micro",
    np.random.randint(2, 20, N),
    np.where(
        np.array(category) == "Small",
        np.random.randint(15, 80, N),
        np.random.randint(50, 201, N),
    ),
)

capacity_utilization = np.round(correlated_score(20, 100, bias_strength=0.35), 2)
export_percentage = np.round(
    np.clip(np.random.exponential(10, N) + rev_percentile * 15, 0, 60), 2
)
technology_level = np.clip(
    np.round(1 + rev_percentile * 3 + np.random.uniform(0, 1, N)).astype(int),
    1,
    5,
)

# ── 6.  Compliance & readiness scores (correlated with revenue) ─────────────
gst_compliance_score = correlated_score(0, 100, bias_strength=0.45).astype(int)
inspection_score = correlated_score(0, 100, bias_strength=0.40).astype(int)
documentation_readiness_score = correlated_score(0, 100, bias_strength=0.42).astype(int)

# ── 7.  Growth category label ──────────────────────────────────────────────
growth_category = np.where(
    (revenue_growth_rate > 15) & (profit_margin > 20),
    "High",
    np.where(revenue_growth_rate < 5, "Low", "Moderate"),
)

# ── 8.  Assemble DataFrame ─────────────────────────────────────────────────
msme_df = pd.DataFrame(
    {
        "MSME_ID": msme_ids,
        "Sector": sector,
        "Years_of_Operation": years_of_operation,
        "Ownership_Type": ownership_type,
        "Category": category,
        "Location_Type": location_type,
        "Annual_Revenue": annual_revenue.astype(int),
        "Revenue_Growth_Rate": revenue_growth_rate,
        "Profit_Margin": profit_margin,
        "Debt_Outstanding": debt_outstanding.astype(int),
        "Loan_to_Revenue_Ratio": loan_to_revenue_ratio,
        "Number_of_Employees": number_of_employees,
        "Capacity_Utilization": capacity_utilization,
        "Export_Percentage": export_percentage,
        "Technology_Level": technology_level,
        "GST_Compliance_Score": gst_compliance_score,
        "Inspection_Score": inspection_score,
        "Documentation_Readiness_Score": documentation_readiness_score,
        "Growth_Category": growth_category,
    }
)

# ══════════════════════════════════════════════════════════════════════════════
# FILE 2: Scheme data  (5 rows — realistic Indian MSME schemes)
# ══════════════════════════════════════════════════════════════════════════════
scheme_df = pd.DataFrame(
    {
        "Scheme_ID": ["S001", "S002", "S003", "S004", "S005"],
        "Scheme_Name": [
            "PM Vishwakarma Yojana",
            "Credit Guarantee Fund Trust (CGTMSE)",
            "MSME Champions Scheme",
            "Technology Upgradation Fund Scheme (TUFS)",
            "Udyam Abhilasha",
        ],
        "Eligible_Sectors": [
            "Manufacturing,Textile,Food Processing",
            "All",
            "All",
            "Manufacturing,Textile,IT Services",
            "Retail,Food Processing,Textile",
        ],
        "Max_Subsidy_Amount": [
            75_000,
            200_000,
            150_000,
            500_000,
            50_000,
        ],
        "Target_Category": ["Micro", "Small", "All", "Medium", "Micro"],
        "Location_Criteria": ["Rural", "Any", "Any", "Urban", "Rural"],
        "Impact_Factor_Revenue": [8.5, 15.0, 12.5, 22.0, 6.0],
        "Impact_Factor_Employment": [3, 6, 5, 10, 2],
    }
)

# ── Save to CSV ─────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA_DIR, exist_ok=True)

msme_path = os.path.join(DATA_DIR, "msme_data.csv")
scheme_path = os.path.join(DATA_DIR, "scheme_data.csv")

msme_df.to_csv(msme_path, index=False)
scheme_df.to_csv(scheme_path, index=False)

print(f"✅ msme_data.csv   saved → {msme_path}  ({len(msme_df)} rows, {len(msme_df.columns)} columns)")
print(f"✅ scheme_data.csv saved → {scheme_path}  ({len(scheme_df)} rows, {len(scheme_df.columns)} columns)")
