"""
Integrated Dual-Profile Architecture Diagram
=============================================
Generates a visual diagram showing User Profile, Product Profile,
and the Matching / Interaction Layer that connects them.

Run: python diagram_integrated.py
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

# ── Palette ───────────────────────────────────────────────────────────────────
C = {
    "bg":       "#F8F9FA",
    "user":     "#1565C0",   # blue  — user side
    "user_lt":  "#42A5F5",
    "prod":     "#2E7D32",   # green — product side
    "prod_lt":  "#66BB6A",
    "match":    "#6A1B9A",   # purple — matching / interaction layer
    "match_lt": "#AB47BC",
    "usecase":  "#E65100",   # orange — use cases
    "serving":  "#37474F",   # dark slate
    "lake":     "#BF360C",   # bronze
    "silver":   "#546E7A",
    "gold":     "#F57F17",
    "infra":    "#4E342E",
    "arrow":    "#455A64",
    "white":    "#FFFFFF",
    "dark":     "#212121",
}

ALPHA = 0.90


def box(ax, x, y, w, h, color, label, fs=7.5, fc="#FFFFFF", alpha=ALPHA, lw=1.2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012",
        linewidth=lw, edgecolor="#ECEFF1",
        facecolor=color, alpha=alpha, zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2, y + h / 2, label,
        ha="center", va="center", fontsize=fs,
        color=fc, fontweight="bold", zorder=4, multialignment="center",
    )


def band(ax, y, h, color, label, alpha=0.10):
    ax.axhspan(y, y + h, facecolor=color, alpha=alpha, zorder=1)
    ax.text(0.005, y + h / 2, label, ha="left", va="center",
            fontsize=7, color=color, fontweight="bold", alpha=0.7, zorder=2)


def arr(ax, x1, y1, x2, y2, color=None, lw=1.6):
    color = color or C["arrow"]
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                        connectionstyle="arc3,rad=0.0"),
        zorder=5,
    )


def darr(ax, x1, y1, x2, y2, color=None, lw=1.4):
    """Double-headed arrow (user ↔ product interaction)."""
    color = color or C["match"]
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="<->", color=color, lw=lw),
        zorder=5,
    )


# ── Canvas ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(22, 26))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")
fig.patch.set_facecolor(C["bg"])
ax.set_facecolor(C["bg"])
ax.set_title(
    "Integrated Retail Architecture — Dual User & Product Profile",
    fontsize=17, fontweight="bold", color=C["match"], pad=14,
)

# ─────────────────────────────────────────────────────────────────────────────
# Layer geometry (bottom → top)
# ─────────────────────────────────────────────────────────────────────────────
L = dict(
    sources   = dict(y=0.875, h=0.110),
    ingestion = dict(y=0.835, h=0.035),
    lake      = dict(y=0.770, h=0.060),
    dwh       = dict(y=0.730, h=0.035),
    feature   = dict(y=0.595, h=0.128),
    profile   = dict(y=0.490, h=0.100),
    match     = dict(y=0.355, h=0.128),
    usecases  = dict(y=0.225, h=0.123),
    serving   = dict(y=0.135, h=0.083),
    cross     = dict(y=0.020, h=0.108),
)

# ── Background bands ──────────────────────────────────────────────────────────
band(ax, **L["sources"],   color=C["user"],    label="① Data Sources")
band(ax, **L["ingestion"], color=C["infra"],   label="② Ingestion")
band(ax, **L["lake"],      color=C["lake"],    label="③ Data Lake (Medallion)")
band(ax, **L["dwh"],       color=C["silver"],  label="④ Data Warehouse")
band(ax, **L["feature"],   color=C["match"],   label="⑤ Dual Feature Store")
band(ax, **L["profile"],   color=C["infra"],   label="⑥ Profile Builders")
band(ax, **L["match"],     color=C["match"],   label="⑦ Matching / Interaction Layer")
band(ax, **L["usecases"],  color=C["usecase"], label="⑧ Use Cases")
band(ax, **L["serving"],   color=C["serving"], label="⑨ Serving & Integration")
band(ax, **L["cross"],     color=C["infra"],   label="⑩ Cross-Cutting")


# ═════════════════════════════════════════════════════════════════════════════
# ① SOURCES — left = customer, right = product
# ═════════════════════════════════════════════════════════════════════════════
sy, sh = L["sources"]["y"], L["sources"]["h"]

# Left — customer side
for i, lbl in enumerate(["Customer\nMaster", "Address\nMaster",
                           "App Events\n/ Clickstream", "POS / Store\nData"]):
    box(ax, 0.04 + i * 0.118, sy + 0.015, 0.105, sh * 0.40,
        C["user"], lbl, fc=C["white"], fs=7)

# Right — product side
for i, lbl in enumerate(["Product\nMaster", "Inventory\nFeed",
                           "Pricing &\nCompetitor", "Supplier\nFeed"]):
    box(ax, 0.524 + i * 0.118, sy + 0.015, 0.105, sh * 0.40,
        C["prod"], lbl, fc=C["white"], fs=7)

# Transactions — centred (the join table)
box(ax, 0.35, sy + 0.015, 0.16, sh * 0.40, C["match"],
    "TRANSACTIONS / ORDERS\n(Customer ↔ Product ↔ Site)", fc=C["white"], fs=7.5)

# Row 2
for i, (lbl, col) in enumerate([
    ("Reviews /\nRatings",     C["prod_lt"]),
    ("Returns\nData",          C["prod_lt"]),
    ("External\n(Weather...)", "#5C6BC0"),
    ("Site /\nWarehouse",      C["prod_lt"]),
]):
    box(ax, 0.04 + i * 0.234, sy + sh * 0.48, 0.21, sh * 0.40, col, lbl,
        fc=C["white"], fs=7)


# ═════════════════════════════════════════════════════════════════════════════
# ② INGESTION
# ═════════════════════════════════════════════════════════════════════════════
iy, ih = L["ingestion"]["y"], L["ingestion"]["h"]
for i, lbl in enumerate(["Batch (Airflow/Spark + CDC)",
                           "Streaming (Kafka/Kinesis)", "Schema Registry"]):
    box(ax, 0.05 + i * 0.31, iy + 0.004, 0.29, ih - 0.008,
        C["infra"], lbl, fc=C["white"], fs=7.5)


# ═════════════════════════════════════════════════════════════════════════════
# ③ LAKE — Bronze / Silver / Gold
# ═════════════════════════════════════════════════════════════════════════════
lky, lkh = L["lake"]["y"], L["lake"]["h"]
for i, (lbl, col, fc) in enumerate([
    ("BRONZE\nRaw · Append-only", C["lake"],   C["white"]),
    ("SILVER\nCleansed · Joined masters", C["silver"], C["white"]),
    ("GOLD\nConformed dims · Facts\n(orders, inventory, events)", C["gold"], C["dark"]),
]):
    box(ax, 0.05 + i * 0.31, lky + 0.008, 0.29, lkh - 0.014, col, lbl,
        fc=fc, fs=7)


# ═════════════════════════════════════════════════════════════════════════════
# ④ DATA WAREHOUSE
# ═════════════════════════════════════════════════════════════════════════════
dy, dh = L["dwh"]["y"], L["dwh"]["h"]
box(ax, 0.05, dy + 0.004, 0.90, dh - 0.008, C["silver"],
    "Data Warehouse (Snowflake / BigQuery / Databricks SQL)  ·  dbt transforms · Data Marts",
    fc=C["white"], fs=8)


# ═════════════════════════════════════════════════════════════════════════════
# ⑤ DUAL FEATURE STORE
# ═════════════════════════════════════════════════════════════════════════════
fy, fh = L["feature"]["y"], L["feature"]["h"]
MID = 0.500

# — User Feature Store (left half) —
box(ax, 0.040, fy + 0.075, 0.43, 0.044, C["user"],
    "User Feature Computation  (Spark / Flink / dbt)", fc=C["white"], fs=7.5)
box(ax, 0.040, fy + 0.010, 0.20, 0.058, C["user_lt"],
    "OFFLINE\nRFM · Affinities\nCycles · CLV · Tags", fc=C["white"], fs=7)
box(ax, 0.254, fy + 0.010, 0.20, 0.058, C["user"],
    "ONLINE\nSession signals\nCart · Clicks\n<10ms", fc=C["white"], fs=7)

# — Product Feature Store (right half) —
box(ax, 0.530, fy + 0.075, 0.43, 0.044, C["prod"],
    "Product Feature Computation  (Spark / Flink / dbt)", fc=C["white"], fs=7.5)
box(ax, 0.530, fy + 0.010, 0.20, 0.058, C["prod_lt"],
    "OFFLINE\nVelocity · Elasticity\nLifecycle · Seasonal\nAffinity graph", fc=C["white"], fs=7)
box(ax, 0.744, fy + 0.010, 0.20, 0.058, C["prod"],
    "ONLINE\nLive stock · Price\nTrending score\n<10ms", fc=C["white"], fs=7)

# Registry label centred
ax.text(0.500, fy + 0.003, "▲  Feature Registry (Feast / Hopsworks) — Versioning · Lineage · Discovery  ▲",
        ha="center", va="bottom", fontsize=6.5, color=C["match"], style="italic")

# Divider
ax.plot([0.500, 0.500], [fy + 0.005, fy + fh - 0.005],
        color=C["match"], lw=1.0, ls="--", alpha=0.4, zorder=3)
ax.text(0.500, fy + fh - 0.006, "USER ◀────────────────────────────────────── PRODUCT",
        ha="center", va="top", fontsize=6.5, color=C["match"], alpha=0.6)


# ═════════════════════════════════════════════════════════════════════════════
# ⑥ PROFILE BUILDERS
# ═════════════════════════════════════════════════════════════════════════════
pby, pbh = L["profile"]["y"], L["profile"]["h"]

box(ax, 0.040, pby + 0.012, 0.43, pbh - 0.022, C["user"],
    "USER PROFILE BUILDER\n"
    "• RFM · lifecycle · churn prob\n"
    "• Category affinities · purchase cycles\n"
    "• Lifestyle tags · explicit prefs\n"
    "Nightly batch + streaming delta",
    fc=C["white"], fs=7)

box(ax, 0.530, pby + 0.012, 0.43, pbh - 0.022, C["prod"],
    "PRODUCT PROFILE BUILDER\n"
    "• Velocity & trend · lifecycle stage\n"
    "• Price elasticity · seasonal index\n"
    "• Inventory / DoC · return rate\n"
    "• Co-purchase & affinity graph",
    fc=C["white"], fs=7)


# ═════════════════════════════════════════════════════════════════════════════
# ⑦ MATCHING / INTERACTION LAYER
# ═════════════════════════════════════════════════════════════════════════════
my, mh = L["match"]["y"], L["match"]["h"]

# User tower
box(ax, 0.040, my + 0.055, 0.19, 0.064, C["user"],
    "USER TOWER\nRFM + Affinity\n+ Behavioural\n→ user_vec[128]",
    fc=C["white"], fs=7)
# Product tower
box(ax, 0.770, my + 0.055, 0.19, 0.064, C["prod"],
    "ITEM TOWER\nVelocity + Lifecycle\n+ Quality\n→ item_vec[128]",
    fc=C["white"], fs=7)
# Two-tower
box(ax, 0.270, my + 0.055, 0.46, 0.064, C["match"],
    "TWO-TOWER NEURAL RETRIEVAL\n"
    "dot_product(user_vec, item_vec)  ·  ANN Search (FAISS / Pinecone)\n"
    "Top-K candidate products",
    fc=C["white"], fs=7.5)

# Arrows into two-tower
arr(ax, 0.230, my + 0.087, 0.270, my + 0.087, C["user"])
arr(ax, 0.770, my + 0.087, 0.730, my + 0.087, C["prod"])

# Ranker
box(ax, 0.270, my + 0.008, 0.46, 0.040, C["match_lt"],
    "RANKER (LightGBM)  ·  Cross-features: price_sensitivity × price_tier  ·  "
    "lifecycle × affinity  ·  stock · context\n"
    "→  Final ranked list  +  Business rule guardrails (margin, suppression)",
    fc=C["white"], fs=7)
arr(ax, 0.500, my + 0.055, 0.500, my + 0.048, C["match"])


# ═════════════════════════════════════════════════════════════════════════════
# ⑧ USE CASES — annotated with which profile they use
# ═════════════════════════════════════════════════════════════════════════════
ucy, uch = L["usecases"]["y"], L["usecases"]["h"]

UC = [
    ("Demand\nForecasting", "PRODUCT\nonly",      C["prod"]),
    ("Personalised\nReco",  "USER +\nPRODUCT",    C["match"]),
    ("Replenishment\nNudge","USER +\nPRODUCT",    C["match"]),
    ("Customer\nChurn",     "USER\nonly",          C["user"]),
    ("Pricing\nOptim.",     "PRODUCT +\nUSER seg", C["match"]),
    ("Inventory\nOptim.",   "PRODUCT\nonly",       C["prod"]),
    ("Assortment\nPlanning","USER seg +\nPRODUCT", C["match"]),
    ("Fraud\nDetection",    "USER +\nPRODUCT",     C["match"]),
]
n_uc = len(UC)
uc_w = (0.90 - 0.007 * (n_uc - 1)) / n_uc
for i, (name, profile_label, col) in enumerate(UC):
    x = 0.050 + i * (uc_w + 0.007)
    box(ax, x, ucy + 0.038, uc_w, uch - 0.048, col, name, fc=C["white"], fs=7)
    box(ax, x, ucy + 0.005, uc_w, 0.028, col, profile_label,
        fc=C["white"], fs=6, alpha=0.7)


# ═════════════════════════════════════════════════════════════════════════════
# ⑨ SERVING
# ═════════════════════════════════════════════════════════════════════════════
svy, svh = L["serving"]["y"], L["serving"]["h"]
SV = [
    ("API Gateway\n(REST/gRPC)",  C["serving"]),
    ("Event Bus\n(Kafka)",        C["serving"]),
    ("BI / Dashboards\n(Looker)", C["silver"]),
    ("CDP / CRM\n(Salesforce)",   "#455A64"),
    ("Push/Email\n/In-App",       "#607D8B"),
]
sv_w = (0.90 - 0.008 * (len(SV) - 1)) / len(SV)
for i, (lbl, col) in enumerate(SV):
    x = 0.050 + i * (sv_w + 0.008)
    box(ax, x, svy + 0.010, sv_w, svh - 0.018, col, lbl, fc=C["white"], fs=7.5)


# ═════════════════════════════════════════════════════════════════════════════
# ⑩ CROSS-CUTTING
# ═════════════════════════════════════════════════════════════════════════════
ccy, cch = L["cross"]["y"], L["cross"]["h"]
CC = [
    ("Data Catalog\n(DataHub)\nLineage · Glossary",     C["infra"]),
    ("Data Quality\n(Great Expectations)\nSLAs · Alerts", "#5D4037"),
    ("Observability\nModel Drift\nGrafana / Datadog",   "#6D4C41"),
    ("Security / IAM\nPII masking · RBAC\nAudit logs",  "#795548"),
    ("Orchestration\nAirflow / Dagster\nCI/CD Pipelines","#8D6E63"),
]
cc_w = (0.90 - 0.008 * (len(CC) - 1)) / len(CC)
for i, (lbl, col) in enumerate(CC):
    x = 0.050 + i * (cc_w + 0.008)
    box(ax, x, ccy + 0.010, cc_w, cch - 0.016, col, lbl, fc=C["white"], fs=7)


# ═════════════════════════════════════════════════════════════════════════════
# Vertical flow arrows
# ═════════════════════════════════════════════════════════════════════════════
transitions = [
    (L["sources"]["y"],   L["ingestion"]["y"] + L["ingestion"]["h"]),
    (L["ingestion"]["y"], L["lake"]["y"]       + L["lake"]["h"]),
    (L["lake"]["y"],      L["dwh"]["y"]        + L["dwh"]["h"]),
    (L["dwh"]["y"],       L["feature"]["y"]    + L["feature"]["h"]),
    (L["feature"]["y"],   L["profile"]["y"]    + L["profile"]["h"]),
    (L["profile"]["y"],   L["match"]["y"]      + L["match"]["h"]),
    (L["match"]["y"],     L["usecases"]["y"]   + L["usecases"]["h"]),
    (L["usecases"]["y"],  L["serving"]["y"]    + L["serving"]["h"]),
]
for y_from, y_to in transitions:
    arr(ax, 0.500, y_from, 0.500, y_to)


# ── Legend ────────────────────────────────────────────────────────────────────
legend = [
    mpatches.Patch(color=C["user"],    label="User / Customer Domain"),
    mpatches.Patch(color=C["prod"],    label="Product / SKU Domain"),
    mpatches.Patch(color=C["match"],   label="Matching / Interaction Layer"),
    mpatches.Patch(color=C["usecase"], label="Use Cases"),
    mpatches.Patch(color=C["serving"], label="Serving"),
    mpatches.Patch(color=C["infra"],   label="Infrastructure / Cross-Cutting"),
]
ax.legend(handles=legend, loc="lower right", bbox_to_anchor=(1.0, 0.0),
          fontsize=7.5, framealpha=0.9, title="Domains", title_fontsize=8)

plt.tight_layout()
out = "retail_architecture_integrated.png"
plt.savefig(out, dpi=160, bbox_inches="tight", facecolor=C["bg"])
print(f"Saved → {out}")
plt.show()
