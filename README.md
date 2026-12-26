# Adaptive Hybrid Recommendation Engine with Blind Model Testing & Diversity-Aware Personalization

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/meenanshgupta-code/adaptive-hybrid-recsys/blob/main/adaptive_hybrid_recsys.ipynb)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Dataset](https://img.shields.io/badge/Dataset-MovieLens%201M-orange)
![License](https://img.shields.io/badge/License-MIT-green)

An interactive, end-to-end movie recommendation engine built on **1,000,209 ratings** from MovieLens 1M. It pits two distinct recommendation models head-to-head inside a **randomized Blind A/B Arena** in Google Colab, adapts in real time to every user click and skip, enforces a **rolling 55%/45% diversity ceiling**, and benchmarks **offline ranking accuracy against live human preference**.

---

## Live Interactive Demo & Results

### 1. Side-by-Side Blind A/B Arena (Colab `ipywidgets`)
Models are randomly shuffled between **List A (Left)** and **List B (Right)** each round with at most 1 overlapping film. Every card shows whether it earned a `[Core Match]` or `[Diversity Pick]` slot, and clicking any movie (or **Neither / Refresh Both**) updates your adaptive genre weights and persists to JSON immediately.

![Blind A/B Testing Arena](assets/assets_arena.png)

### 2. Live Analytics Dashboard (Offline vs. Online)
Reads directly from `experiment_log.json` and `user_profile.json` to compare held-out offline accuracy against live blind win rate, track cumulative model wins, verify rolling 55% genre-cap compliance, and visualize evolving taste weights.

![Live Evaluation Dashboard](assets/assets_dashboard.png)

### 3. KPI Summary, Position-Bias Check & Revealed Audit Trail
Tracks Left-vs-Right clicking bias via a two-sided binomial test alongside exact model win significance and a round-by-round reveal table.

![KPI Summary and Audit Trail](assets/assets_KPI_audit.png)

---

## System Architecture

```mermaid
flowchart LR
    A[MovieLens 1M<br/>1M Ratings · 6,040 Users · 3,883 Movies] --> B[Feature Engineering<br/>Release Eras · Bayesian Smoothing · Ridge Demo Model]
    B --> C1[Model 1: Truncated SVD<br/>50 Latent Factors + Online Folding-In]
    B --> C2[Model 2: Content-Era Hybrid<br/>Genre/Decade TF-IDF + Bayesian Quality]
    C1 --> D[Diversity Re-Ranker<br/>Rolling 55/45 Cap · MMR · Max-1 Overlap]
    C2 --> D
    D --> E[Interactive Blind A/B Arena<br/>Randomized List A vs List B]
    E -->|Click / Skip Feedback| F[Adaptive Session Engine & JSON Store<br/>user_profile.json · experiment_log.json]
    F -->|Real-Time Weight Update| C1
    F -->|Real-Time Weight Update| C2
    F --> G[Live Evaluation Monitor<br/>Offline vs Online · Position Bias · p-Value]
```

---

## Key Technical Highlights

- **Dual-Model Hybrid Engine:**
  - **Model 1 (Collaborative Filtering):** Mean-centered **Truncated SVD** (50 latent factors) trained across 6,040 users with instant **online folding-in** so session clicks update latent taste vectors without retraining.
  - **Model 2 (Content-Era Hybrid):** **TF-IDF + Cosine Similarity** over genres and extracted release decades (`1919–2000`), blended with **IMDb-style Bayesian weighted ratings** ($m = 50$) so low-vote outliers never outrank established films.
- **Demographic Cold-Start with Automatic Decay:** A regularized **Multi-Output Ridge Regression** model trained on `users.dat` (age, gender, occupation + pairwise interactions) predicts relative genre lifts (z-scores) for Round 0, then decays smoothly as real user clicks accumulate. Fully skippable for anonymous runs.
- **Diversity-Aware Re-Ranking (55%/45% Cap):** Greedy **Maximal Marginal Relevance (MMR)** re-ranking caps the dominant genre at ~55% (dynamically tightening between 3/5 and 2/5 based on rolling session exposure) and labels every slot as `[Core Match]` or `[Diversity Pick]`.
- **Unbiased Blind A/B Protocol:**
  - Fair first-mover coin flip before enforcing the **max-1-movie overlap** constraint between the two 5-movie slates.
  - Randomized Left/Right placement every round; clicks on shared films are scored as **Ties**.
  - **Neither / Refresh Both** action applies negative-feedback decay to skipped slates.
- **Persistent JSON Feedback Loop:** Serializes demographics, seed preferences, evolved genre weights, and every A/B round to `user_profile.json` and `experiment_log.json` for cross-session resume and future model calibration (see `sample_logs/` for an example export).

---

## Evaluation Framework

| Metric / Diagnostic | Scope | What It Measures |
| :--- | :--- | :--- |
| **Precision@5 & NDCG@5** | Offline (20% Held-Out Split) | Leak-free ranking accuracy across 300 active validation users |
| **Intra-List Diversity (ILD@5)** | Offline & Online | Mean pairwise genre cosine distance within each 5-movie slate |
| **Blind A/B Win Rate + p-Value** | Online (Live Clicks) | Direct human preference between hidden SVD and Content-Era slates |
| **Position Bias (Left A vs. Right B)** | Online Audit | Two-sided binomial test detecting accidental left/right click bias |
| **Rolling Top-Genre Share** | Online Guardrail | Verifies cumulative exposure stays within the 55% diversity ceiling |

---

## Dataset & Licensing (Required Download)

This project uses the **MovieLens 1M Dataset** (GroupLens Research, University of Minnesota). Per GroupLens redistribution terms, the raw `.dat` files are **not hosted** in this repository.

1. Download `ml-1m.zip` directly from GroupLens:  
   **https://grouplens.org/datasets/movielens/1m/**
2. Unzip the archive to extract the three required files:
   - `movies.dat` (3,883 movies)
   - `users.dat` (6,040 users)
   - `ratings.dat` (1,000,209 ratings)

**Citation:**  
> F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4, Article 19 (December 2015), 19 pages. https://doi.org/10.1145/2827872

---

## Quick Start (Google Colab)

1. Click the **Open in Colab** badge at the top of this README.
2. Drag `movies.dat`, `users.dat`, and `ratings.dat` into Colab's left-side **Files** panel (`/content/`).
3. Run the notebook cells in order:
   - **Cell 1:** Auto-locate & load MovieLens 1M (`::` delimiter, `latin-1` encoding).
   - **Cell 2 & 2B:** Release-era extraction, Bayesian smoothing, sparse matrices, and optional Demographic-to-Genre cold-start widget.
   - **Cell 3:** Train Model 1 (SVD) & Model 2 (Content-Era Hybrid) + leak-free offline benchmark.
   - **Cell 4:** 55%/45% diversity MMR re-ranker and max-1-overlap controller.
   - **Cell 5:** Adaptive session engine & persistent JSON logger.
   - **Cell 6:** Launch the interactive `ipywidgets` **Blind A/B Arena** (play 8–15 rounds).
   - **Cell 7:** View the **Live Analytics & Evaluation Monitor** (click **Refresh Dashboard** anytime).

---

## Repository Structure

```text
adaptive-hybrid-recsys/
├── adaptive_hybrid_recsys.ipynb   # 7-cell interactive Colab notebook (with saved outputs)
├── assets/
│   ├── arena.png                  # Cell 6 Blind A/B Arena UI
│   ├── dashboard.png              # Cell 7 2x2 Offline-vs-Online analytics charts
│   └── kpi_audit.png              # Cell 7 KPI cards, position bias & revealed audit trail
├── sample_logs/
│   ├── experiment_log.json        # Sample blind A/B session audit log
│   └── user_profile.json          # Sample adaptive user profile & evolved genre weights
├── requirements.txt               # Python dependencies
├── .gitignore                     # Excludes MovieLens .dat files & temp artifacts
└── README.md                      # Documentation, architecture & results
```
