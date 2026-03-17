"""
Retail Data & ML Architecture — Visual Diagram Generator
Produces a layered architecture diagram using matplotlib.
Run: pip install matplotlib && python diagram.py
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ── Colour palette ────────────────────────────────────────────────────────────
COLOURS = {
    "sources":    "#1A237E",   # deep navy
    "ingestion":  "#283593",
    "bronze":     "#BF360C",   # bronze-red
    "silver":     "#546E7A",   # steel-blue-grey
    "gold":       "#F57F17",   # amber-gold
    "dwh":        "#1565C0",   # blue
    "feature":    "#2E7D32",   # green
    "ml":         "#6A1B9A",   # purple
    "usecases":   "#00695C",   # teal
    "serving":    "#37474F",   # dark slate
    "cross":      "#4E342E",   # brown
    "arrow":      "#455A64",
    "bg":         "#FAFAFA",
    "label_light":"#FFFFFF",
    "label_dark": "#212121",
}

LAYER_ALPHA = 0.88


def rect(ax, x, y, w, h, color, label, fontsize=8, label_color="#FFFFFF",
         radius=0.015, alpha=LAYER_ALPHA, style="round,pad=0.01"):
    """Draw a rounded rectangle with centred label."""
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=style,
        linewidth=1.2,
        edgecolor="#ECEFF1",
        facecolor=color,
        alpha=alpha,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, label,
        ha="center", va="center",
        fontsize=fontsize, color=label_color,
        fontweight="bold", wrap=True, zorder=4,
        multialignment="center",
    )


def band(ax, y, h, color, title, alpha=0.12):
    """Full-width background band for a layer."""
    ax.axhspan(y, y + h, facecolor=color, alpha=alpha, zorder=1)
    ax.text(
        0.01, y + h / 2, title,
        ha="left", va="center",
        fontsize=7.5, color=color,
        fontweight="bold", alpha=0.75, zorder=2,
        rotation=0,
    )


def arrow(ax, x1, y1, x2, y2):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>",
            color=COLOURS["arrow"],
            lw=1.6,
            connectionstyle="arc3,rad=0.0",
        ),
        zorder=5,
    )


# ── Canvas ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(20, 24))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")
fig.patch.set_facecolor(COLOURS["bg"])
ax.set_facecolor(COLOURS["bg"])

ax.set_title(
    "Retail Data & ML Architecture",
    fontsize=18, fontweight="bold", color="#1A237E", pad=16,
)

# ─────────────────────────────────────────────────────────────────────────────
# Layer geometry  (y=bottom of band, h=height of band)
# Laid out top-to-bottom:
#   sources   → ingestion → lake (bronze/silver/gold) → dwh → feature store
#   → ml platform → use cases → serving → cross-cutting
# ─────────────────────────────────────────────────────────────────────────────
L = {
    "cross":     dict(y=0.01, h=0.065),
    "serving":   dict(y=0.085, h=0.065),
    "usecases":  dict(y=0.158, h=0.13),
    "ml":        dict(y=0.296, h=0.115),
    "feature":   dict(y=0.419, h=0.115),
    "dwh":       dict(y=0.542, h=0.060),
    "lake":      dict(y=0.610, h=0.115),
    "ingestion": dict(y=0.733, h=0.060),
    "sources":   dict(y=0.801, h=0.185),
}

# ── Background bands ──────────────────────────────────────────────────────────
band(ax, **L["sources"],   color=COLOURS["sources"],   title="① DATA SOURCES")
band(ax, **L["ingestion"], color=COLOURS["ingestion"], title="② INGESTION")
band(ax, **L["lake"],      color=COLOURS["bronze"],    title="③ DATA LAKE (Medallion)")
band(ax, **L["dwh"],       color=COLOURS["dwh"],       title="④ DATA WAREHOUSE")
band(ax, **L["feature"],   color=COLOURS["feature"],   title="⑤ FEATURE ENGINEERING & FEATURE STORE")
band(ax, **L["ml"],        color=COLOURS["ml"],        title="⑥ ML PLATFORM")
band(ax, **L["usecases"],  color=COLOURS["usecases"],  title="⑦ USE CASE APPLICATIONS")
band(ax, **L["serving"],   color=COLOURS["serving"],   title="⑧ SERVING & INTEGRATION")
band(ax, **L["cross"],     color=COLOURS["cross"],     title="⑨ CROSS-CUTTING")

# ═════════════════════════════════════════════════════════════════════════════
# ① SOURCES
# ═════════════════════════════════════════════════════════════════════════════
sy   = L["sources"]["y"]
sh   = L["sources"]["h"]
inner_y   = sy + 0.015
inner_h   = 0.074

src_items = [
    ("Product\nMaster",    COLOURS["sources"]),
    ("Site\nMaster",       COLOURS["sources"]),
    ("Customer\nMaster",   COLOURS["sources"]),
    ("Address\nMaster",    COLOURS["sources"]),
    ("Transactions\n/ Orders", COLOURS["sources"]),
    ("App Clickstream\n& Events", COLOURS["ingestion"]),
]
src_items2 = [
    ("Store POS\nData",         COLOURS["ingestion"]),
    ("Inventory\nSnapshots",    COLOURS["sources"]),
    ("External\n(Weather/Trends)", "#4527A0"),
    ("Supplier /\nVendor Feeds",  COLOURS["sources"]),
]

n1 = len(src_items)
pad = 0.08
w_each = (1.0 - pad - 0.02) / n1

for i, (label, col) in enumerate(src_items):
    x = pad / 2 + 0.01 + i * (w_each + 0.008)
    rect(ax, x, inner_y + 0.005, w_each - 0.004, inner_h - 0.01,
         col, label, fontsize=7)

n2 = len(src_items2)
w_each2 = (1.0 - pad - 0.02) / n2
for i, (label, col) in enumerate(src_items2):
    x = pad / 2 + 0.01 + i * (w_each2 + 0.008)
    rect(ax, x, inner_y + inner_h + 0.005, w_each2 - 0.004, inner_h - 0.01,
         col, label, fontsize=7)

# ═════════════════════════════════════════════════════════════════════════════
# ② INGESTION
# ═════════════════════════════════════════════════════════════════════════════
iy = L["ingestion"]["y"]
ih = L["ingestion"]["h"]
rect(ax, 0.09, iy + 0.01, 0.24, ih - 0.015, COLOURS["ingestion"],
     "Batch (Airflow / Spark)\n+ CDC (Debezium)", fontsize=7.5)
rect(ax, 0.38, iy + 0.01, 0.24, ih - 0.015, COLOURS["ingestion"],
     "Streaming (Kafka / Kinesis)\n+ Schema Registry", fontsize=7.5)
rect(ax, 0.67, iy + 0.01, 0.24, ih - 0.015, "#37474F",
     "Data Contracts\n(Schema + SLA)", fontsize=7.5)

# ═════════════════════════════════════════════════════════════════════════════
# ③ DATA LAKE — Medallion
# ═════════════════════════════════════════════════════════════════════════════
lky = L["lake"]["y"]
lkh = L["lake"]["h"]
rect(ax, 0.055, lky + 0.015, 0.255, lkh - 0.025, COLOURS["bronze"],
     "BRONZE  (Raw)\nAppend-only · Partitioned\nby date+source", fontsize=7.5)
rect(ax, 0.375, lky + 0.015, 0.255, lkh - 0.025, COLOURS["silver"],
     "SILVER  (Curated)\nCleansed · Deduplicated\nSchema-enforced · Joined masters",
     fontsize=7.5)
rect(ax, 0.695, lky + 0.015, 0.255, lkh - 0.025, COLOURS["gold"],
     "GOLD  (Serving-Ready)\nBusiness aggregates\nConformed dims · KPI-ready",
     fontsize=7.5, label_color="#212121")

# Delta Lake / Iceberg note
ax.text(0.5, lky + 0.006, "Delta Lake / Apache Iceberg — ACID · Schema Evolution · Time Travel",
        ha="center", va="bottom", fontsize=6.5, color="#BF360C", style="italic")

# ═════════════════════════════════════════════════════════════════════════════
# ④ DATA WAREHOUSE
# ═════════════════════════════════════════════════════════════════════════════
dy = L["dwh"]["y"]
dh = L["dwh"]["h"]
rect(ax, 0.09, dy + 0.008, 0.82, dh - 0.016, COLOURS["dwh"],
     "Data Warehouse  (Snowflake / BigQuery / Redshift / Databricks SQL)\n"
     "ODS · Fact & Dimension Tables · Data Marts per domain · dbt for transformations",
     fontsize=7.5)

# ═════════════════════════════════════════════════════════════════════════════
# ⑤ FEATURE STORE
# ═════════════════════════════════════════════════════════════════════════════
fy = L["feature"]["y"]
fh = L["feature"]["h"]
# Feature computation pipeline
rect(ax, 0.055, fy + 0.065, 0.9, 0.038, "#1B5E20",
     "Feature Computation  (Spark / Flink / dbt)  ·  Batch + Streaming features",
     fontsize=7.5)
# Offline store
rect(ax, 0.055, fy + 0.012, 0.27, 0.046, "#2E7D32",
     "Offline Store\n(S3 + Parquet)\nTraining datasets", fontsize=7)
# Online store
rect(ax, 0.365, fy + 0.012, 0.27, 0.046, "#388E3C",
     "Online Store\n(Redis / DynamoDB)\n<10ms serving", fontsize=7)
# Feature registry
rect(ax, 0.675, fy + 0.012, 0.27, 0.046, "#43A047",
     "Feature Registry\n(Feast / Hopsworks)\nVersioning · Lineage · Discovery",
     fontsize=7)

# ═════════════════════════════════════════════════════════════════════════════
# ⑥ ML PLATFORM
# ═════════════════════════════════════════════════════════════════════════════
my = L["ml"]["y"]
mh = L["ml"]["h"]
items_ml = [
    ("Experiment\nTracking\n(MLflow / W&B)",           "#6A1B9A"),
    ("Distributed\nTraining\n(SageMaker / Vertex)",     "#7B1FA2"),
    ("Model\nRegistry\n(MLflow)",                       "#8E24AA"),
    ("Batch\nInference\n(Spark / Ray)",                 "#9C27B0"),
    ("Real-time\nServing\n(SageMaker / Seldon)",        "#AB47BC"),
]
n_ml = len(items_ml)
ml_w = (0.9 - 0.01 * (n_ml - 1)) / n_ml
for i, (label, col) in enumerate(items_ml):
    x = 0.055 + i * (ml_w + 0.01)
    rect(ax, x, my + 0.015, ml_w, mh - 0.025, col, label, fontsize=7.5)

# ═════════════════════════════════════════════════════════════════════════════
# ⑦ USE CASES
# ═════════════════════════════════════════════════════════════════════════════
ucy = L["usecases"]["y"]
uch = L["usecases"]["h"]
uc_items = [
    ("Demand\nForecasting\n(SKU×Site×Day)\nLightGBM/DeepAR",          COLOURS["usecases"]),
    ("Personalized\nNudge & Reco\nTwo-tower +\nRanking",               "#00796B"),
    ("Customer\nChurn\nXGBoost +\nCalibrated Prob",                    "#00695C"),
    ("Pricing\nOptimization\nElasticity +\nConstrained Opt",           "#004D40"),
    ("Inventory\nOptimization\nReorder · Safety\nStock · Stockout",    "#00695C"),
    ("Customer\nSegmentation\nRFM · Behavioral\nClusters",             "#00796B"),
    ("Assortment\nPlanning\nStore-local\nAssortments",                 COLOURS["usecases"]),
    ("Fraud /\nAnomaly\nDetection",                                     "#004D40"),
]
n_uc = len(uc_items)
uc_w = (0.9 - 0.008 * (n_uc - 1)) / n_uc
for i, (label, col) in enumerate(uc_items):
    x = 0.055 + i * (uc_w + 0.008)
    rect(ax, x, ucy + 0.015, uc_w, uch - 0.025, col, label, fontsize=6.5)

# ═════════════════════════════════════════════════════════════════════════════
# ⑧ SERVING
# ═════════════════════════════════════════════════════════════════════════════
svy = L["serving"]["y"]
svh = L["serving"]["h"]
sv_items = [
    ("API Gateway\n(REST / gRPC)",   COLOURS["serving"]),
    ("Event Bus\n(Kafka / EventBridge)", "#455A64"),
    ("BI / Dashboards\n(Tableau / Looker / PBI)", "#546E7A"),
    ("CDP / CRM\n(Salesforce / Segment)", "#607D8B"),
]
n_sv = len(sv_items)
sv_w = (0.9 - 0.01 * (n_sv - 1)) / n_sv
for i, (label, col) in enumerate(sv_items):
    x = 0.055 + i * (sv_w + 0.01)
    rect(ax, x, svy + 0.010, sv_w, svh - 0.018, col, label, fontsize=7.5)

# ═════════════════════════════════════════════════════════════════════════════
# ⑨ CROSS-CUTTING
# ═════════════════════════════════════════════════════════════════════════════
ccy = L["cross"]["y"]
cch = L["cross"]["h"]
cc_items = [
    ("Data Catalog\n(DataHub · Lineage)",    "#4E342E"),
    ("Data Quality\n(Great Expectations)",   "#5D4037"),
    ("Observability\n(Grafana · Drift)",     "#6D4C41"),
    ("Security & IAM\n(PII masking · RBAC)", "#795548"),
    ("Orchestration\n(Airflow / Dagster)",   "#8D6E63"),
]
n_cc = len(cc_items)
cc_w = (0.9 - 0.01 * (n_cc - 1)) / n_cc
for i, (label, col) in enumerate(cc_items):
    x = 0.055 + i * (cc_w + 0.01)
    rect(ax, x, ccy + 0.008, cc_w, cch - 0.014, col, label, fontsize=7)

# ═════════════════════════════════════════════════════════════════════════════
# Vertical flow arrows between layers (centre-to-centre)
# ═════════════════════════════════════════════════════════════════════════════
def mid_arrow(ax, y_from_top, y_to_top):
    arrow(ax, 0.5, y_from_top, 0.5, y_to_top)

transitions = [
    (L["sources"]["y"],            L["ingestion"]["y"] + L["ingestion"]["h"]),
    (L["ingestion"]["y"],          L["lake"]["y"]      + L["lake"]["h"]),
    (L["lake"]["y"],               L["dwh"]["y"]       + L["dwh"]["h"]),
    (L["dwh"]["y"],                L["feature"]["y"]   + L["feature"]["h"]),
    (L["feature"]["y"],            L["ml"]["y"]        + L["ml"]["h"]),
    (L["ml"]["y"],                 L["usecases"]["y"]  + L["usecases"]["h"]),
    (L["usecases"]["y"],           L["serving"]["y"]   + L["serving"]["h"]),
]
for y_from, y_to in transitions:
    mid_arrow(ax, y_from, y_to)

# ── Legend ────────────────────────────────────────────────────────────────────
legend_handles = [
    mpatches.Patch(color=COLOURS["sources"],   label="Sources / Ingestion"),
    mpatches.Patch(color=COLOURS["bronze"],    label="Bronze (Raw)"),
    mpatches.Patch(color=COLOURS["silver"],    label="Silver (Curated)"),
    mpatches.Patch(color=COLOURS["gold"],      label="Gold (Serving-Ready)"),
    mpatches.Patch(color=COLOURS["feature"],   label="Feature Store"),
    mpatches.Patch(color=COLOURS["ml"],        label="ML Platform"),
    mpatches.Patch(color=COLOURS["usecases"],  label="Use Cases"),
    mpatches.Patch(color=COLOURS["serving"],   label="Serving Layer"),
    mpatches.Patch(color=COLOURS["cross"],     label="Cross-Cutting"),
]
ax.legend(
    handles=legend_handles,
    loc="lower right",
    bbox_to_anchor=(1.0, 0.0),
    fontsize=7,
    framealpha=0.9,
    title="Layers",
    title_fontsize=8,
)

plt.tight_layout()
out_path = "retail_architecture.png"
plt.savefig(out_path, dpi=160, bbox_inches="tight", facecolor=COLOURS["bg"])
print(f"Diagram saved → {out_path}")
plt.show()
