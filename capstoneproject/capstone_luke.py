"""
ISM2411 Capstone — Arena Ticket Sales Analysis
Author: Luke Aguilar
Date: 12/6/26

Initial Data Quality Observations (M13):
  - Column names contain spaces and capital letters
  - Missing values in purchase_date (36), sales_channel (103), days_before_event (110)
  - purchase_date stored as text with mixed/invalid formats
  - ticket_price stored as text with "$" and "," plus negative values (refunds)
  - event_type has inconsistent casing, extra whitespace, double spaces, and typo "Concrt"
  - 40 exact duplicate rows
  - tickets contains impossible values (0 and 9999)

Business Questions:
    1)Which events bring in the most revenue, and in which months?
    2)Do last-minute buyers pay more, and how do they buy?
    3)What happened in August?

AI Disclosure: [What, if anything, you used AI for]
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_ticket_sales.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Document every decision with a comment explaining WHY.

# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Remove duplicates first so repeated orders aren't double-counted
df = df.drop_duplicates()

# Drop rows missing essential identifiers
# Reason: cannot analyze monthly/seasonal trends without a purchase date
df = df.dropna(subset=["purchase_date"])

# Parse purchase_date — coerce bad dates to NaT and drop unparseable rows
df["purchase_date"] = pd.to_datetime(df["purchase_date"], format="mixed", errors="coerce")
df = df.dropna(subset=["purchase_date"])

# Fix ticket_price: strip "$" and ",", convert to float
df["ticket_price"] = df["ticket_price"].str.replace("$", "", regex=False)
df["ticket_price"] = df["ticket_price"].str.replace(",", "", regex=False).astype(float)

# Exclude refunds (negative ticket_price)
# Reason: analysis focuses on forward ticket sales; refunds excluded from revenue
df = df[df["ticket_price"] >= 0]

# Remove impossible values that describe() reveals
# Reason: 0 tickets and placeholder 9999 are invalid orders, not real sales
df = df[(df["tickets"] > 0) & (df["tickets"] != 9999)]

# Fill missing values in sales_channel and days_before_event
# Reason: keep valid order revenue while preserving missingness as "Unknown" / median lead time
df["sales_channel"] = df["sales_channel"].fillna("Unknown")
df["days_before_event"] = df["days_before_event"].fillna(df["days_before_event"].median())

# Fix category typos: case and spaces first, then the misspellings
# that value_counts() shows
df["event_type"] = df["event_type"].str.strip().str.replace(r"\s+", " ", regex=True).str.title()
df["event_type"] = df["event_type"].replace({"Concrt": "Concert"})

print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["revenue"] = df["ticket_price"] * df["tickets"]
df["month"] = df["purchase_date"].dt.month
df["quarter"] = df["purchase_date"].dt.quarter

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nRevenue by event type:")
print(df.groupby("event_type")["revenue"].sum().sort_values(ascending=False))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Question 1: Which events bring in the most revenue, and in which months?

q1_table = df.pivot_table(
    index="event_type",
    columns="month",
    values="revenue",
    aggfunc="sum",
    fill_value=0
)
q1_table["Total"] = q1_table.sum(axis=1)
q1_table = q1_table.sort_values("Total", ascending=False)
print("\n--- Q1: Monthly Revenue by Event Type ($) ---")
print(q1_table.round(2))

# Plot heatmap (scaled to $K for clean cell labels)
plt.figure(figsize=(12, 5))
sns.heatmap(
    q1_table.drop(columns="Total") / 1000,
    annot=True,
    fmt=".1f",
    cmap="Blues",
    cbar_kws={"label": "Revenue ($ Thousands)"}
)
plt.title("Arena Ticket Revenue ($K) by Event Type and Month")
plt.xlabel("Purchase Month (1 = Jan, 12 = Dec)")
plt.ylabel("Event Type")
plt.tight_layout()
plt.savefig("charts/q1_revenue_by_event_month.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: Concerts generated the most total revenue at $1,260,746.34, peaking in June ($220.2K) and July ($192.2K), while Hockey and Basketball dropped to $0.0K from May through August.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Question 2: Do last-minute buyers pay more, and how do they buy?

# Group orders into purchase timing windows based on days_before_event
df["buyer_timing"] = pd.cut(
    df["days_before_event"],
    bins=[-1, 3, 13, 200],
    labels=["Last-Minute (0-3d)", "Short-Notice (4-13d)", "Early (14+d)"]
)

# Compare average ticket price, median price, and order size across timing groups
q2_price = df.groupby("buyer_timing", observed=False).agg(
    orders=("order_id", "count"),
    avg_ticket_price=("ticket_price", "mean"),
    median_ticket_price=("ticket_price", "median"),
    avg_tickets=("tickets", "mean")
)
print("\n--- Q2: Ticket Price & Order Size by Buyer Timing ---")
print(q2_price.round(2))

# Compare sales channel share (%) within each timing group
q2_channel = pd.crosstab(
    df["buyer_timing"],
    df["sales_channel"],
    normalize="index"
) * 100
print("\n--- Q2: Sales Channel Share (%) by Buyer Timing ---")
print(q2_channel.round(1))

# Side-by-side chart: Left = Avg Ticket Price, Right = Sales Channel Mix (%)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

bars = axes[0].bar(
    q2_price.index.astype(str),
    q2_price["avg_ticket_price"],
    color=["#d95f02", "#7570b3", "#1b9e77"]
)
axes[0].set_title("Average Ticket Price by Purchase Timing")
axes[0].set_xlabel("Purchase Timing Window")
axes[0].set_ylabel("Average Ticket Price ($)")
axes[0].set_ylim(0, q2_price["avg_ticket_price"].max() * 1.18)
for bar in bars:
    h = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"${h:.2f}", ha="center", fontweight="bold")

q2_channel.plot(kind="bar", stacked=True, ax=axes[1], colormap="Set2")
axes[1].set_title("Sales Channel Mix (%) by Purchase Timing")
axes[1].set_xlabel("Purchase Timing Window")
axes[1].set_ylabel("Share of Orders (%)")
axes[1].tick_params(axis="x", rotation=0)
axes[1].legend(title="Sales Channel", bbox_to_anchor=(1.02, 1), loc="upper left")

plt.tight_layout()
plt.savefig("charts/q2_last_minute_buyers.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: Last-minute buyers (0-3 days before the event) paid an average of $108.36 per ticket—about 21% higher than early buyers ($89.35)—and made over 55% of their purchases through the Mobile App.
# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Question 3: What happened in August since it was abnormally high/low?

# Compare August (Month 8) against all other months across key metrics
q3_monthly = df.groupby("month").agg(
    orders=("order_id", "count"),
    total_tickets=("tickets", "sum"),
    avg_ticket_price=("ticket_price", "mean"),
    avg_order_revenue=("revenue", "mean"),
    total_revenue=("revenue", "sum")
)
print("\n--- Q3: Monthly Performance Summary (Check Month 8 = August) ---")
print(q3_monthly.round(2))

# Inspect August breakdown by event_type vs. the rest of the year
august_df = df[df["month"] == 8]
print("\n--- Q3: August Breakdown by Event Type ---")
print(august_df.groupby("event_type").agg(
    orders=("order_id", "count"),
    avg_price=("ticket_price", "mean"),
    avg_tickets=("tickets", "mean"),
    total_revenue=("revenue", "sum")
).round(2))

# Chart: Monthly Total Revenue ($K) with August highlighted against the monthly average
colors = ["#d95f02" if m == 8 else "#4c78a8" for m in q3_monthly.index]
plt.figure(figsize=(11, 5))
bars = plt.bar(q3_monthly.index, q3_monthly["total_revenue"] / 1000, color=colors)
plt.axhline(
    (q3_monthly["total_revenue"] / 1000).mean(),
    color="black",
    linestyle="--",
    linewidth=1.2,
    label=f"Monthly Avg (${(q3_monthly['total_revenue']/1000).mean():.1f}K)"
)
for bar in bars:
    h = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, h + 3, f"${h:.1f}K", ha="center", fontsize=9)

plt.title("Monthly Arena Ticket Revenue ($K) — August Highlighted")
plt.xlabel("Purchase Month (1 = Jan, 12 = Dec)")
plt.ylabel("Total Revenue ($ Thousands)")
plt.xticks(range(1, 13))
plt.ylim(0, (q3_monthly["total_revenue"] / 1000).max() * 1.15)
plt.legend()
plt.tight_layout()
plt.savefig("charts/q3_august_analysis.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: In August, total revenue fell to $194.8K ($22.1K below the $216.9K monthly average) because Hockey and Basketball remained in their off-season ($0) while Concert revenue dipped from $192.2K in July to $139.1K.
# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")