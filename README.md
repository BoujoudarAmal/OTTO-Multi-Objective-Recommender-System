<div align="center">

# 🛒 OTTO Multi-Objective Recommender System

### Session-based recommendation with a weighted, time-decayed **co-visitation graph** — GPU-accelerated scoring with CuPy & Polars

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![CuPy](https://img.shields.io/badge/CuPy-GPU-76B900?logo=nvidia&logoColor=white)
![Polars](https://img.shields.io/badge/Polars-DataFrames-CD792C)
![Kaggle](https://img.shields.io/badge/Kaggle-OTTO%20Competition-20BEFF?logo=kaggle&logoColor=white)
![Public LB](https://img.shields.io/badge/Public%20LB-0.53360-2563EB)
![Private LB](https://img.shields.io/badge/Private%20LB-0.53288-7C3AED)

**Predict the next `clicks`, `carts` and `orders` of an e-commerce session — 12.9 M training sessions, 1.85 M products.**

[📓 Kaggle Notebook](https://www.kaggle.com/code/amalboujoudar/otto-boujoudaramal) · [🎬 Video Walkthrough (1 min)](#-video-walkthrough) · [🏗️ Architecture](#-architecture) · [📊 Results](#-results)

</div>

---

## 🎬 Video Walkthrough

> 1-minute explanation of the architecture below.

<!-- Option A (recommended): drag & drop your .mp4 into the GitHub README editor — it plays inline. -->
<!-- Option B: clickable thumbnail linking to YouTube / Drive: -->

[![Watch the video](https://img.shields.io/badge/▶_Watch_the_1--min_video-Google_Drive-4285F4?style=for-the-badge&logo=googledrive&logoColor=white)](https://drive.google.com/file/d/1jS5STro9094wwjlDWOlY3WHxYaNedbKf/view?usp=sharing)

---

## 🎯 Problem

[OTTO](https://www.kaggle.com/competitions/otto-recommender-system) provides real anonymised e-commerce sessions. For each test session (truncated), we must predict **20 product IDs** for each of three future behaviours:

| Target | Meaning | Weight in the metric |
|:------:|---------|:--------------------:|
| 🖱️ `clicks` | next item clicked | 0.10 |
| 🛍️ `carts` | items added to cart | 0.30 |
| ✅ `orders` | items ordered | 0.60 |

The final score is a weighted **Recall@20**: `0.10·R_clicks + 0.30·R_carts + 0.60·R_orders`.

---

## 🏗️ Architecture

### 1. Global pipeline

```mermaid
flowchart LR
    A[("train.jsonl<br/>12.9M sessions")]:::data --> B["Streaming reader<br/>line-by-line JSON"]:::blue
    B --> C["Sliding window<br/>next 20 events, max 24h"]:::blue
    C --> D["Pair scoring<br/>type x time x position"]:::violet
    D --> E[("Co-visitation graph<br/>covis[a1][a2]")]:::teal
    E --> F["Periodic pruning<br/>top-20 neighbours / 1M sessions"]:::amber
    F --> G["covis_top<br/>1.85M items"]:::teal

    T[("test.jsonl<br/>1.67M sessions")]:::data --> H["Last 10 unique<br/>items of session"]:::blue
    H --> I["Candidate generation<br/>history + neighbours + popularity"]:::violet
    G --> I
    I --> J["GPU re-ranking<br/>CuPy"]:::amber
    J --> K["Top-20 items"]:::teal
    K --> L[("submission.csv<br/>5,015,409 rows")]:::data

    classDef blue fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A,stroke-width:2px;
    classDef violet fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95,stroke-width:2px;
    classDef teal fill:#CCFBF1,stroke:#0D9488,color:#134E4A,stroke-width:2px;
    classDef amber fill:#FEF3C7,stroke:#D97706,color:#78350F,stroke-width:2px;
    classDef data fill:#F1F5F9,stroke:#475569,color:#0F172A,stroke-width:2px;
```

### 2. Phase 1 — Building the co-visitation graph

```mermaid
flowchart TB
    S["Session events<br/>e1, e2, ..., en"]:::blue --> P["For each event i<br/>look at j = i+1 ... i+20"]:::blue
    P --> Q{"dt ≤ 24h<br/>and a1 ≠ a2 ?"}:::amber
    Q -- no --> X["skip / break"]:::data
    Q -- yes --> W["score = w(type) × 1/(1+dt/1h) × 1/(j−i)"]:::violet
    W --> U["covis[a1][a2] += score<br/>covis[a2][a1] += score"]:::teal

    classDef blue fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A,stroke-width:2px;
    classDef violet fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95,stroke-width:2px;
    classDef teal fill:#CCFBF1,stroke:#0D9488,color:#134E4A,stroke-width:2px;
    classDef amber fill:#FEF3C7,stroke:#D97706,color:#78350F,stroke-width:2px;
    classDef data fill:#F1F5F9,stroke:#475569,color:#0F172A,stroke-width:2px;
```

**Edge weight formula**

$$
s(a_i, a_j) \;=\; w_{type(a_i)} \;\cdot\; \frac{1}{1+\Delta t_{h}} \;\cdot\; \frac{1}{j-i}
$$

with $w_{clicks}=1,\; w_{carts}=3,\; w_{orders}=6$ — the stronger the purchase intent, the stronger the link.

### 3. Phase 2 — Inference for one test session

```mermaid
flowchart LR
    H["Session history<br/>last 10 unique items"]:::blue
    H --> C1["(a) Recent items<br/>10 / (1 + 0.5·rank)"]:::blue
    H --> C2["(b) Co-visitation neighbours<br/>5 last items × top-10 nbrs"]:::violet
    H --> C3["(c) Popularity fallback<br/>if &lt; 25 candidates"]:::teal
    C1 --> M["Merged candidate scores"]:::data
    C2 --> M
    C3 --> M
    M --> T25["Top-25 candidates"]:::amber
    T25 --> G["GPU refinement<br/>score × 1/rank (CuPy argsort)"]:::amber
    G --> O["Top-20 → clicks / carts / orders"]:::teal

    classDef blue fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A,stroke-width:2px;
    classDef violet fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95,stroke-width:2px;
    classDef teal fill:#CCFBF1,stroke:#0D9488,color:#134E4A,stroke-width:2px;
    classDef amber fill:#FEF3C7,stroke:#D97706,color:#78350F,stroke-width:2px;
    classDef data fill:#F1F5F9,stroke:#475569,color:#0F172A,stroke-width:2px;
```

---

## ⚙️ Hyper-parameters

| Parameter | Value | Role |
|-----------|:-----:|------|
| `EVENT_WEIGHTS` | clicks 1 · carts 3 · orders 6 | purchase-intent weighting |
| `MAX_TIME_DIFF_MS` | 24 h | temporal window of a pair |
| Window size | 20 next events | pair generation per event |
| `TOP_K_NEIGHBORS` | 20 | neighbours kept per item |
| `PRUNE_EVERY` | 1,000,000 sessions | RAM control |
| History used at inference | 10 unique / 5 for expansion | candidate generation |

---

## 📊 Results

| Version | Public LB | Private LB |
|:-------:|:---------:|:----------:|
| V1 | 0.47872 | 0.47991 |
| V2 | 0.51091 | 0.51170 |
| V3 | 0.41707 | 0.41757 |
| **Final** | **0.53360** | **0.53288** |

**Scale:** 12,899,779 training sessions · 1,853,643 items in the graph · 5,015,409 submission rows · ≈ 74 min on GPU T4 ×2.

---

## 📁 Repository structure

```text
OTTO-Multi-Objective-Recommender-System/
├── otto-boujoudaramal.ipynb   # full solution (training + inference)
└── README.md
```

---

## ▶️ How to run

```bash
git clone https://github.com/<your-username>/otto-recommender.git
cd otto-recommender
pip install cupy-cuda12x polars numpy
```

1. Download the data from the [competition page](https://www.kaggle.com/competitions/otto-recommender-system) (`train.jsonl`, `test.jsonl`).
2. Set `DATA_DIR` in the first cell of the notebook (auto-detected on Kaggle).
3. Run all cells → `submission.csv` is written to `/kaggle/working/`.

> 💡 A GPU is optional: it only accelerates the final re-ranking step.

---

## 🔭 Possible improvements

- Separate co-visitation matrices per behaviour (click→cart, cart→order…)
- Learning-to-rank (LightGBM / XGBoost) on the generated candidates
- Session embeddings (Word2Vec / item2vec) as an additional candidate source
- Different predictions for `clicks`, `carts` and `orders` instead of a shared list

---

<div align="center">

**Amal Boujoudar** — Master WISD, Faculty of Sciences Dhar El Mahraz, Fès
Double degree with Université Sorbonne Paris Nord

</div>
