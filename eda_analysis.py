"""
Task 04 — Business Insights Report (EDA)
Marketing Campaign Dataset — Exploratory Data Analysis
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from matplotlib.patches import FancyArrowPatch
from datetime import date

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 0. SETUP
# ─────────────────────────────────────────────
np.random.seed(42)
os.makedirs("charts", exist_ok=True)

PALETTE = {
    "Email":        "#4F46E5",
    "Social_Media": "#10B981",
    "Search":       "#F59E0B",
    "Influencer":   "#EF4444",
    "Display":      "#8B5CF6",
}
CHANNELS = list(PALETTE.keys())
SEGMENTS = ["Premium", "Regular", "Budget"]
AGE_GROUPS = ["18-24", "25-34", "35-44", "45-54", "55+"]
LOCATIONS = ["North", "South", "East", "West"]

STYLE = {
    "bg": "#0F172A",
    "card": "#1E293B",
    "text": "#F8FAFC",
    "sub": "#94A3B8",
    "accent": "#6366F1",
}

plt.rcParams.update({
    "figure.facecolor": STYLE["bg"],
    "axes.facecolor":   STYLE["card"],
    "axes.edgecolor":   STYLE["sub"],
    "axes.labelcolor":  STYLE["text"],
    "xtick.color":      STYLE["sub"],
    "ytick.color":      STYLE["sub"],
    "text.color":       STYLE["text"],
    "grid.color":       "#334155",
    "grid.linestyle":   "--",
    "grid.alpha":       0.5,
    "font.family":      "DejaVu Sans",
    "font.size":        11,
})

# ─────────────────────────────────────────────
# 1. GENERATE SYNTHETIC DATASET  (1 200 rows)
# ─────────────────────────────────────────────
print("=" * 60)
print("  MARKETING CAMPAIGN EDA — Task 04")
print("=" * 60)
print("\n[1] Generating synthetic dataset …")

N = 1200
dates = pd.date_range("2024-01-01", "2024-12-31", periods=N)
channels = np.random.choice(CHANNELS, N,
    p=[0.25, 0.30, 0.20, 0.15, 0.10])  # realistic distribution

# Base impressions by channel (higher for Social & Display)
imp_base = {"Email": 5000, "Social_Media": 30000,
            "Search": 12000, "Influencer": 20000, "Display": 50000}

impressions = np.array([int(imp_base[c] * np.random.uniform(0.5, 2.0))
                        for c in channels])

# Click-through-rate range by channel
ctr_params = {"Email": (0.04, 0.12), "Social_Media": (0.02, 0.08),
              "Search": (0.06, 0.18), "Influencer": (0.03, 0.10),
              "Display": (0.01, 0.04)}
clicks = np.array([
    int(impressions[i] * np.random.uniform(*ctr_params[channels[i]]))
    for i in range(N)])

# Conversion-rate range by channel
cvr_params = {"Email": (0.05, 0.15), "Social_Media": (0.02, 0.08),
              "Search": (0.08, 0.20), "Influencer": (0.03, 0.10),
              "Display": (0.01, 0.05)}
conversions = np.array([
    int(max(1, clicks[i] * np.random.uniform(*cvr_params[channels[i]])))
    for i in range(N)])

# Spend & Revenue
spend_per_imp = {"Email": 0.003, "Social_Media": 0.005,
                 "Search": 0.015, "Influencer": 0.010, "Display": 0.002}
spend = np.array([
    round(impressions[i] * spend_per_imp[channels[i]] * np.random.uniform(0.8, 1.2), 2)
    for i in range(N)])

revenue_mult = {"Email": 4.5, "Social_Media": 3.2, "Search": 6.0,
                "Influencer": 3.8, "Display": 2.0}
revenue = np.array([
    round(spend[i] * revenue_mult[channels[i]] * np.random.uniform(0.6, 1.8), 2)
    for i in range(N)])

# Inject ~5 % missing values into Income proxy (Revenue)
missing_idx = np.random.choice(N, int(N * 0.05), replace=False)
revenue_with_nulls = revenue.astype(float).copy()
revenue_with_nulls[missing_idx] = np.nan

# Inject ~3 duplicates
dup_idx = np.random.choice(N, 3, replace=False)

df_raw = pd.DataFrame({
    "Campaign_ID":       [f"CMP-{i:04d}" for i in range(N)],
    "Channel":           channels,
    "Date":              dates,
    "Customer_Segment":  np.random.choice(SEGMENTS, N, p=[0.20, 0.55, 0.25]),
    "Age_Group":         np.random.choice(AGE_GROUPS, N, p=[0.18, 0.30, 0.25, 0.18, 0.09]),
    "Location":          np.random.choice(LOCATIONS, N),
    "Impressions":       impressions,
    "Clicks":            clicks,
    "Conversions":       conversions,
    "Spend_USD":         spend,
    "Revenue_USD":       revenue_with_nulls,
})

# Add duplicates
df_raw = pd.concat([df_raw, df_raw.iloc[dup_idx]], ignore_index=True)

# Save raw CSV
df_raw.to_csv("marketing_campaign.csv", index=False)
print(f"   Raw dataset saved → marketing_campaign.csv  ({len(df_raw)} rows)")

# ─────────────────────────────────────────────
# 2. DATA CLEANING
# ─────────────────────────────────────────────
print("\n[2] Cleaning data …")

df = df_raw.copy()

# 2a. Date parsing
df["Date"] = pd.to_datetime(df["Date"])

# 2b. Duplicates
before = len(df)
df.drop_duplicates(subset=["Campaign_ID"], inplace=True)
print(f"   Duplicates removed: {before - len(df)}")

# 2c. Missing values
nulls_before = df["Revenue_USD"].isna().sum()
# Fill with channel median
df["Revenue_USD"] = df.groupby("Channel")["Revenue_USD"].transform(
    lambda x: x.fillna(x.median()))
print(f"   Revenue_USD nulls imputed: {nulls_before}")

# 2d. Negative / zero spend guard
df = df[df["Spend_USD"] > 0].copy()

# 2e. Outlier capping (IQR method on Revenue_USD)
q1, q3 = df["Revenue_USD"].quantile([0.01, 0.99])
iqr_before = len(df)
df["Revenue_USD"] = df["Revenue_USD"].clip(q1, q3)
print(f"   Revenue_USD capped at [{q1:.0f}, {q3:.0f}]")

# 2f. Type cast
for col in ["Impressions", "Clicks", "Conversions"]:
    df[col] = df[col].astype(int)
df["Channel"] = df["Channel"].astype("category")
df["Customer_Segment"] = df["Customer_Segment"].astype("category")

print(f"   Clean dataset shape: {df.shape}")

# ─────────────────────────────────────────────
# 3. KPI ENGINEERING
# ─────────────────────────────────────────────
print("\n[3] Engineering KPIs …")

df["CTR"]  = (df["Clicks"] / df["Impressions"]).round(4)
df["CVR"]  = (df["Conversions"] / df["Clicks"]).round(4)
df["CPA"]  = (df["Spend_USD"] / df["Conversions"]).round(2)
df["ROI"]  = ((df["Revenue_USD"] - df["Spend_USD"]) / df["Spend_USD"] * 100).round(2)
df["Month"] = df["Date"].dt.to_period("M").astype(str)

print("   KPIs: CTR, CVR, CPA, ROI computed ✓")

# ─────────────────────────────────────────────
# 4. DESCRIPTIVE STATISTICS
# ─────────────────────────────────────────────
print("\n[4] Descriptive Statistics")
print(df[["Impressions", "Clicks", "Conversions",
          "Spend_USD", "Revenue_USD", "CTR", "CVR", "CPA", "ROI"]].describe().round(2).to_string())

# ─────────────────────────────────────────────
# 5. CHART 1 — MARKETING FUNNEL
# ─────────────────────────────────────────────
print("\n[5] Generating charts …")

funnel_vals = [
    df["Impressions"].sum(),
    df["Clicks"].sum(),
    df["Conversions"].sum(),
]
funnel_labels = ["Impressions", "Clicks", "Conversions"]
funnel_colors = ["#6366F1", "#10B981", "#F59E0B"]

fig, ax = plt.subplots(figsize=(9, 5))
fig.patch.set_facecolor(STYLE["bg"])
ax.set_facecolor(STYLE["bg"])

max_v = funnel_vals[0]
bar_heights = [v / max_v for v in funnel_vals]
widths  = [0.85 * h for h in bar_heights]
lefts   = [(1 - w) / 2 for w in widths]

for i, (label, val, w, l, c) in enumerate(
        zip(funnel_labels, funnel_vals, widths, lefts, funnel_colors)):
    ax.barh(i, w, left=l, height=0.55, color=c, alpha=0.90,
            linewidth=0, zorder=3)
    ax.text(0.5, i, f"{label}\n{val:,.0f}",
            ha="center", va="center", fontsize=13, fontweight="bold",
            color=STYLE["text"], zorder=4)

pct1 = funnel_vals[1] / funnel_vals[0] * 100
pct2 = funnel_vals[2] / funnel_vals[1] * 100
ax.text(0.5, 0.5, f"CTR: {pct1:.1f}%", ha="center", fontsize=10,
        color=STYLE["sub"], transform=ax.transAxes)
ax.annotate(f"CTR: {pct1:.1f}%", xy=(0.5, 1.5), xytext=(0.88, 1.5),
            fontsize=10, color=STYLE["sub"], ha="right", va="center")
ax.annotate(f"CVR: {pct2:.1f}%", xy=(0.5, 0.5), xytext=(0.88, 0.5),
            fontsize=10, color=STYLE["sub"], ha="right", va="center")

ax.set_xlim(0, 1); ax.set_ylim(-0.5, 2.5)
ax.axis("off")
ax.set_title("Marketing Funnel — Impressions → Clicks → Conversions",
             fontsize=15, fontweight="bold", color=STYLE["text"], pad=18)
plt.tight_layout()
plt.savefig("charts/funnel.png", dpi=150, bbox_inches="tight",
            facecolor=STYLE["bg"])
plt.close()
print("   charts/funnel.png ✓")

# ─────────────────────────────────────────────
# 6. CHART 2 — ROI BY CHANNEL (bar + line)
# ─────────────────────────────────────────────
ch_kpi = df.groupby("Channel", observed=True).agg(
    Total_Spend=("Spend_USD", "sum"),
    Total_Revenue=("Revenue_USD", "sum"),
    Avg_ROI=("ROI", "mean"),
    Conversions=("Conversions", "sum"),
).reset_index().sort_values("Avg_ROI", ascending=False)

fig, ax1 = plt.subplots(figsize=(10, 5))
fig.patch.set_facecolor(STYLE["bg"])
ax1.set_facecolor(STYLE["card"])

colors = [PALETTE[ch] for ch in ch_kpi["Channel"]]
bars = ax1.bar(ch_kpi["Channel"], ch_kpi["Avg_ROI"],
               color=colors, alpha=0.85, width=0.55, zorder=3)
ax1.set_ylabel("Average ROI (%)", color=STYLE["text"], fontsize=12)
ax1.set_xlabel("Channel", color=STYLE["text"], fontsize=12)
ax1.set_title("ROI by Marketing Channel", fontsize=15,
              fontweight="bold", color=STYLE["text"], pad=14)
ax1.yaxis.grid(True, linestyle="--", alpha=0.4, color="#334155")

for bar, val in zip(bars, ch_kpi["Avg_ROI"]):
    ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 8,
             f"{val:.0f}%", ha="center", va="bottom",
             fontsize=11, fontweight="bold", color=STYLE["text"])

ax2 = ax1.twinx()
ax2.plot(ch_kpi["Channel"], ch_kpi["Total_Revenue"] / 1e6,
         color="#F59E0B", marker="o", linewidth=2.5,
         markersize=8, label="Total Revenue (M$)", zorder=5)
ax2.set_ylabel("Total Revenue (M USD)", color="#F59E0B", fontsize=12)
ax2.tick_params(axis="y", colors="#F59E0B")
ax2.set_facecolor(STYLE["card"])
ax2.spines["right"].set_color("#F59E0B")

fig.legend(loc="upper right", bbox_to_anchor=(0.92, 0.88),
           facecolor=STYLE["card"], edgecolor="#334155", labelcolor=STYLE["text"])
plt.tight_layout()
plt.savefig("charts/roi_by_channel.png", dpi=150, bbox_inches="tight",
            facecolor=STYLE["bg"])
plt.close()
print("   charts/roi_by_channel.png ✓")

# ─────────────────────────────────────────────
# 7. CHART 3 — CTR vs CVR SCATTER
# ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 6))
fig.patch.set_facecolor(STYLE["bg"])
ax.set_facecolor(STYLE["card"])

for ch, grp in df.groupby("Channel", observed=True):
    ax.scatter(grp["CTR"] * 100, grp["CVR"] * 100,
               color=PALETTE[ch], alpha=0.45, s=30,
               label=ch, zorder=3)

ax.set_xlabel("Click-Through Rate — CTR (%)", fontsize=12)
ax.set_ylabel("Conversion Rate — CVR (%)", fontsize=12)
ax.set_title("CTR vs CVR by Channel", fontsize=15,
             fontweight="bold", color=STYLE["text"], pad=14)
ax.legend(facecolor=STYLE["card"], edgecolor="#334155",
          labelcolor=STYLE["text"], markerscale=1.5)
ax.grid(True); ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig("charts/ctr_cvr_scatter.png", dpi=150, bbox_inches="tight",
            facecolor=STYLE["bg"])
plt.close()
print("   charts/ctr_cvr_scatter.png ✓")

# ─────────────────────────────────────────────
# 8. CHART 4 — ROI HEATMAP (Channel × Segment)
# ─────────────────────────────────────────────
pivot = df.pivot_table(values="ROI", index="Channel",
                       columns="Customer_Segment",
                       aggfunc="mean", observed=True)

fig, ax = plt.subplots(figsize=(8, 5))
fig.patch.set_facecolor(STYLE["bg"])
ax.set_facecolor(STYLE["card"])

sns.heatmap(pivot, annot=True, fmt=".0f",
            cmap="RdYlGn", linewidths=0.5, linecolor="#0F172A",
            annot_kws={"size": 12, "weight": "bold"},
            ax=ax, cbar_kws={"shrink": 0.8})
ax.set_title("Avg ROI (%) — Channel × Customer Segment",
             fontsize=15, fontweight="bold", color=STYLE["text"], pad=14)
ax.set_xlabel("Customer Segment", fontsize=12)
ax.set_ylabel("Channel", fontsize=12)
ax.tick_params(colors=STYLE["text"])
cbar = ax.collections[0].colorbar
cbar.ax.tick_params(colors=STYLE["text"])
cbar.set_label("ROI (%)", color=STYLE["text"])
plt.tight_layout()
plt.savefig("charts/heatmap.png", dpi=150, bbox_inches="tight",
            facecolor=STYLE["bg"])
plt.close()
print("   charts/heatmap.png ✓")

# ─────────────────────────────────────────────
# 9. CHART 5 — MONTHLY ROI TREND
# ─────────────────────────────────────────────
monthly = df.groupby(["Month", "Channel"], observed=True)["ROI"].mean().reset_index()
months_sorted = sorted(monthly["Month"].unique())

fig, ax = plt.subplots(figsize=(13, 5))
fig.patch.set_facecolor(STYLE["bg"])
ax.set_facecolor(STYLE["card"])

for ch in CHANNELS:
    grp = monthly[monthly["Channel"] == ch].set_index("Month").reindex(months_sorted)
    ax.plot(months_sorted, grp["ROI"], color=PALETTE[ch],
            marker="o", linewidth=2.2, markersize=5, label=ch)

ax.set_xlabel("Month", fontsize=12)
ax.set_ylabel("Average ROI (%)", fontsize=12)
ax.set_title("Monthly ROI Trend by Channel (2024)", fontsize=15,
             fontweight="bold", color=STYLE["text"], pad=14)
ax.legend(facecolor=STYLE["card"], edgecolor="#334155",
          labelcolor=STYLE["text"])
ax.grid(True); ax.set_axisbelow(True)
step = max(1, len(months_sorted) // 12)
ax.set_xticks(months_sorted[::step])
ax.set_xticklabels(months_sorted[::step], rotation=45, ha="right", fontsize=9)
plt.tight_layout()
plt.savefig("charts/time_series.png", dpi=150, bbox_inches="tight",
            facecolor=STYLE["bg"])
plt.close()
print("   charts/time_series.png ✓")

# ─────────────────────────────────────────────
# 10. CHART 6 — SPEND vs REVENUE BY CHANNEL
# ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
fig.patch.set_facecolor(STYLE["bg"])
ax.set_facecolor(STYLE["card"])

x = np.arange(len(ch_kpi))
w = 0.38
bars1 = ax.bar(x - w/2, ch_kpi["Total_Spend"] / 1e3, w,
               color=[PALETTE[c] for c in ch_kpi["Channel"]],
               alpha=0.75, label="Spend (K$)")
bars2 = ax.bar(x + w/2, ch_kpi["Total_Revenue"] / 1e3, w,
               color=[PALETTE[c] for c in ch_kpi["Channel"]],
               alpha=1.0, label="Revenue (K$)", hatch="//")

ax.set_xticks(x)
ax.set_xticklabels(ch_kpi["Channel"])
ax.set_ylabel("Amount (K USD)", fontsize=12)
ax.set_title("Total Spend vs Revenue by Channel", fontsize=15,
             fontweight="bold", color=STYLE["text"], pad=14)
ax.legend(facecolor=STYLE["card"], edgecolor="#334155",
          labelcolor=STYLE["text"])
ax.yaxis.grid(True, linestyle="--", alpha=0.4, color="#334155")
plt.tight_layout()
plt.savefig("charts/spend_vs_revenue.png", dpi=150, bbox_inches="tight",
            facecolor=STYLE["bg"])
plt.close()
print("   charts/spend_vs_revenue.png ✓")

# ─────────────────────────────────────────────
# 11. BUDGET RECOMMENDATION TABLE
# ─────────────────────────────────────────────
print("\n[6] Budget Recommendation")

ch_kpi["ROI_Rank"]  = ch_kpi["Avg_ROI"].rank(ascending=False).astype(int)
ch_kpi["Rec_Budget_Pct"] = [35, 25, 20, 12, 8]  # Sorted by ROI desc

total_spend = ch_kpi["Total_Spend"].sum()
ch_kpi["Current_Budget_Pct"] = (ch_kpi["Total_Spend"] / total_spend * 100).round(1)

print("\n   Channel Budget Recommendation:")
print(ch_kpi[["Channel", "Avg_ROI", "Current_Budget_Pct", "Rec_Budget_Pct"]].to_string(index=False))

# Save summary stats for HTML report
stats = {
    "total_campaigns":  int(len(df)),
    "total_spend":      f"${df['Spend_USD'].sum():,.0f}",
    "total_revenue":    f"${df['Revenue_USD'].sum():,.0f}",
    "avg_roi":          f"{df['ROI'].mean():.1f}%",
    "avg_ctr":          f"{df['CTR'].mean()*100:.2f}%",
    "avg_cvr":          f"{df['CVR'].mean()*100:.2f}%",
    "best_channel":     str(ch_kpi.iloc[0]["Channel"]),
    "best_roi":         f"{ch_kpi.iloc[0]['Avg_ROI']:.0f}%",
}

print(f"\n   Best Channel: {stats['best_channel']} with Avg ROI {stats['best_roi']}")
print("\n[✓] All charts generated successfully!\n")

# Save cleaned dataset
df.to_csv("marketing_campaign_clean.csv", index=False)
print("   marketing_campaign_clean.csv saved ✓")

# Export summary to text
with open("eda_summary.txt", "w") as f:
    f.write("MARKETING CAMPAIGN EDA — KEY FINDINGS\n")
    f.write("=" * 50 + "\n\n")
    f.write(f"Total Campaigns Analyzed : {stats['total_campaigns']}\n")
    f.write(f"Total Marketing Spend    : {stats['total_spend']}\n")
    f.write(f"Total Revenue Generated  : {stats['total_revenue']}\n")
    f.write(f"Average ROI              : {stats['avg_roi']}\n")
    f.write(f"Average CTR              : {stats['avg_ctr']}\n")
    f.write(f"Average CVR              : {stats['avg_cvr']}\n")
    f.write(f"Best Performing Channel  : {stats['best_channel']} ({stats['best_roi']} ROI)\n\n")
    f.write("BUDGET RECOMMENDATION\n")
    f.write("-" * 50 + "\n")
    for _, row in ch_kpi.iterrows():
        f.write(
            f"  {row['Channel']:<15s} Avg ROI: {row['Avg_ROI']:>6.0f}%  "
            f"Current: {row['Current_Budget_Pct']:>5.1f}%  "
            f"Recommended: {row['Rec_Budget_Pct']:>3d}%\n"
        )
print("   eda_summary.txt saved ✓")
print("\n[✓] EDA complete! Now open report.html for the full dashboard.\n")
