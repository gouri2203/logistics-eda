"""Week 2: EDA of the USAID SCMS delivery history (10,324 order lines).

Usage:  python logistics_eda.py SCMS_Delivery_History_Dataset.csv
Output: eight figures in figs/ and summary tables on screen.
"""
# === load
import sys, os
import numpy as np                      # numeric operations
import pandas as pd                     # tables, grouping, dates
import matplotlib
matplotlib.use("Agg")                   # draw to files, no window needed
import matplotlib.pyplot as plt
import seaborn as sns                   # statistical plots

PATH = sys.argv[1] if len(sys.argv) > 1 else "SCMS_Delivery_History_Dataset.csv"

# The file starts with a byte-order mark (an invisible encoding marker).
# "utf-8-sig" removes it, so the first column is read as "ID" and
# accented names such as "Côte d'Ivoire" display correctly.
raw = pd.read_csv(PATH, encoding="utf-8-sig")

os.makedirs("figs", exist_ok=True)      # folder for the charts
sns.set_theme(style="whitegrid", context="notebook")

def save(name):
    """Tidy the layout, write the current chart to figs/, free its memory."""
    plt.tight_layout()
    plt.savefig(f"figs/{name}.png", dpi=160)
    plt.close()

# === audit
# Count problems BEFORE changing anything, so each fix can be justified.
def as_number(column):
    """Convert to numbers; any text entry becomes NaN (missing)."""
    return pd.to_numeric(column, errors="coerce")

audit = {
    "Fully duplicated rows": raw.duplicated().sum(),
    "Repeated ID values": raw["ID"].duplicated().sum(),
    "Blank Shipment Mode": raw["Shipment Mode"].isna().sum(),
    "Non-numeric weight": as_number(raw["Weight (Kilograms)"]).isna().sum(),
    "Non-numeric freight cost": as_number(raw["Freight Cost (USD)"]).isna().sum(),
}

# === dates
df = raw.copy()                         # never edit the raw table

# Dates arrive as text such as "2-Jun-06". Text cannot be subtracted, so parse
# them. An explicit format makes pandas fail loudly on any unexpected value.
for col in ["Scheduled Delivery Date", "Delivered to Client Date"]:
    df[col] = pd.to_datetime(df[col], format="%d-%b-%y")

# Positive = late, zero = on the scheduled date, negative = early.
df["delay_days"] = (df["Delivered to Client Date"]
                    - df["Scheduled Delivery Date"]).dt.days
df["late"] = df["delay_days"] > 0
df["year"] = df["Scheduled Delivery Date"].dt.year   # used for trends

# === numbers
# Weight and freight columns mix numbers with notes, for example
# "See ASN-93 (ID#:1281)" or "Freight Included in Commodity Cost".
def classify(column):
    """Return (numeric values, reason label) for a mixed text column."""
    num = as_number(column)
    conditions = [
        num.notna(),                            # a usable number
        column.str.startswith("See"),           # held on another line
        column.str.contains("Included"),        # inside the product price
        column.str.contains("Separately"),      # recorded or billed elsewhere
    ]
    labels = ["Numeric",
              "Recorded on another line",
              "Included in commodity cost",
              "Captured or invoiced separately"]
    reason = np.select(conditions, labels, default="Other text")
    return num, pd.Series(reason, index=column.index)

# Keep the reason as its own column: turning text straight into NaN would
# destroy the information about WHY a value is absent.
df["freight"], df["freight_status"] = classify(df["Freight Cost (USD)"])
df["weight"], df["weight_status"] = classify(df["Weight (Kilograms)"])

# A blank mode is labelled, not guessed: filling it with "Air" (the most common
# value) would distort every comparison between modes.
df["Shipment Mode"] = df["Shipment Mode"].fillna("Not recorded")

# === references
# Check that "See ... (ID#:n)" notes really point inside the same shipment.
# If they did not, adding up shipment totals would lose or double-count cost.
refs = df[df["Freight Cost (USD)"].str.startswith("See")]
target_id = refs["Freight Cost (USD)"].str.extract(r"ID#:(\d+)")[0].astype(int)
targets = df.set_index("ID").reindex(target_id)     # the referenced lines
ref_total = len(refs)
ref_same_shipment = int((targets["ASN/DN #"].values
                         == refs["ASN/DN #"].values).sum())
ref_numeric = int(targets["freight"].notna().sum())

# === grain
# One row is an order LINE; several lines travel together in one shipment.
# Without this step a 20-line consignment would count 20 times in a late rate.
ship = (df.groupby(["Country", "ASN/DN #"], as_index=False)
          .agg(mode=("Shipment Mode", "first"),     # same for the shipment
               via=("Fulfill Via", "first"),        # warehouse or direct
               year=("year", "max"),
               delay_days=("delay_days", "max"),    # worst line decides
               lines=("ID", "size"),                # lines per shipment
               value=("Line Item Value", "sum"),
               # min_count=1 keeps a shipment with NO number as missing;
               # a plain sum would wrongly report it as zero.
               weight=("weight", lambda s: s.sum(min_count=1)),
               freight=("freight", lambda s: s.sum(min_count=1))))
ship["late"] = ship["delay_days"] > 0

# === validate
# Stop the script if cleaning broke something.
assert len(df) == len(raw), "cleaning must not drop order lines"
assert ship["lines"].sum() == len(df), "every line belongs to one shipment"
assert np.isclose(ship["freight"].sum(), df["freight"].sum()), "cost preserved"
assert np.isclose(ship["weight"].sum(), df["weight"].sum()), "weight preserved"

# === describe
columns = ["Line Item Quantity", "Line Item Value",
           "weight", "freight", "delay_days"]
summary = df[columns].describe().round(1)       # count, mean, spread, quartiles
missing = df["freight_status"].value_counts()   # why freight is or is not there

# === fig1
missing.sort_values().plot.barh(figsize=(8, 3.4), color="#4c72b0")
plt.xlabel("Order lines")
plt.ylabel("")
plt.title("Figure 1. Is freight cost actually recorded?")
save("f1_missing")

# === fig2
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))        # two panels
for ax, col, label in zip(axes, ["weight", "freight"],
                          ["Weight (kg)", "Freight (USD)"]):
    positive = ship.loc[ship[col] > 0, col]     # a log axis cannot show zero
    sns.histplot(positive, log_scale=True, bins=40, ax=ax)
    ax.set_title(f"{label}, log scale")
    ax.set_xlabel(label)
fig.suptitle("Figure 2. Shipment size and freight are heavily skewed")
save("f2_dist")

# === fig3
# Keep shipments with both values and a known mode. Copy before adding columns.
k = ship[(ship.weight > 0) & (ship.freight > 0)
         & (ship["mode"] != "Not recorded")].copy()
k["usd_per_kg"] = k.freight / k.weight          # unit cost

plt.figure(figsize=(8, 4.6))
sns.scatterplot(data=k, x="weight", y="freight", hue="mode",
                s=12, alpha=.45)                # small, see-through points
plt.xscale("log")
plt.yscale("log")
plt.title("Figure 3. Freight cost against weight")
plt.xlabel("Weight (kg)")
plt.ylabel("Freight (USD)")
save("f3_scatter")

# === fig4
# Compare modes only WITHIN a weight band, so shipment size is held similar.
k["band"] = pd.cut(k.weight, [0, 100, 1000, 5000, np.inf],
                   labels=["<=100 kg", "100-1,000", "1,000-5,000", ">5,000"])
# Drop band/mode cells with under 20 shipments: too few for a stable median.
plot = (k.groupby(["band", "mode"], observed=True)
         .filter(lambda g: len(g) >= 20))

plt.figure(figsize=(9, 4.4))
sns.boxplot(data=plot, x="band", y="usd_per_kg", hue="mode",
            showfliers=False)                   # hide extreme points
plt.yscale("log")
plt.ylabel("USD per kg")
plt.xlabel("Shipment weight band")
plt.title("Figure 4. Cost per kg by mode, like for like (cells with n >= 20)")
save("f4_box")

# Median table (includes the small cells, so read those with care).
per_kg = (k.groupby(["band", "mode"], observed=True)
           .usd_per_kg.median().unstack().round(2))

# === fig5
window = ship[ship.delay_days.between(-60, 60)]     # chart only, not tables
plt.figure(figsize=(8, 3.8))
sns.histplot(data=window, x="delay_days", hue="via", multiple="dodge",
             binwidth=5, binrange=(-62.5, 62.5))   # one bin centred on zero
plt.title("Figure 5. Delivery date minus scheduled date (+/-60 days)")
plt.xlabel("Days (positive = late)")
save("f5_delay")

# Share late, exactly on the date, and early, for each fulfilment route.
via = ship.groupby("via").delay_days.agg(
    shipments="size",
    late=lambda x: (x > 0).mean(),
    exactly_on_date=lambda x: (x == 0).mean(),
    early=lambda x: (x < 0).mean())

# Late rate by mode: all shipments, then warehouse only (route-mix check).
mode_late = ship.groupby("mode").late.agg(["size", "mean"])
rdc_mode_late = (ship[ship.via == "From RDC"]
                 .groupby("mode").late.agg(["size", "mean"]))

# === fig6
# Percentage of shipments that were late, per year and route.
yr = ship.groupby(["year", "via"]).late.mean().mul(100).reset_index()
plt.figure(figsize=(8, 3.8))
sns.lineplot(data=yr, x="year", y="late", hue="via", marker="o")
plt.ylabel("Late shipments (%)")
plt.title("Figure 6. Late rate by year and fulfilment route")
save("f6_year")

# === fig7
def wilson(p, n, z=1.96):
    """95% interval for a proportion; stays sensible for small samples."""
    d = 1 + z*z/n
    mid = (p + z*z/(2*n)) / d
    half = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return mid - half, mid + half

# One route only, so countries are compared on the same date convention.
cty = (ship[ship.via == "From RDC"]
       .groupby("Country").late.agg(n="size", p="mean"))
cty = cty[cty.n >= 100].sort_values("p")     # enough shipments to judge
lo, hi = wilson(cty.p, cty.n)

plt.figure(figsize=(8, 4.8))
plt.errorbar(cty.p*100, range(len(cty)),     # dot = observed late rate
             xerr=[(cty.p-lo)*100, (hi-cty.p)*100],     # bars = uncertainty
             fmt="o", capsize=3)
plt.yticks(range(len(cty)), [f"{c} (n={n})" for c, n in zip(cty.index, cty.n)])
plt.xlabel("Late shipments (%), 95% interval")
plt.title("Figure 7. From-warehouse late rate by country")
save("f7_country")

# === fig8
# Spearman compares ranks, so a few huge shipments cannot dominate the result.
corr = k[["weight", "freight", "value", "lines",
          "usd_per_kg", "delay_days"]].corr(method="spearman")
plt.figure(figsize=(6.8, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1)
plt.title("Figure 8. Spearman rank correlations")
save("f8_corr")

# === model
# log(freight) = a + b*log(weight) + mode effect.
# b below 1 means freight grows more slowly than weight.
X = pd.get_dummies(k["mode"], dtype=float)   # one 0/1 column per mode
X = X.drop(columns="Air")                    # Air is the reference mode
X.insert(0, "log_weight", np.log(k.weight))
X.insert(0, "const", 1.0)                    # intercept
y = np.log(k.freight)

beta = np.linalg.lstsq(X.values, y.values, rcond=None)[0]   # least squares
residual = y - X.values @ beta
r2 = 1 - (residual**2).sum() / ((y - y.mean())**2).sum()    # variance explained
coef = pd.Series(beta, index=X.columns).round(3)

# === end
if __name__ == "__main__":
    pd.set_option("display.width", 200)
    for item in [audit, summary, missing, len(ship), per_kg, via,
                 mode_late, rdc_mode_late, cty, corr.round(2), coef, r2]:
        print(item, end="\n\n")
