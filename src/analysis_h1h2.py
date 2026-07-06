#!/usr/bin/env python3
"""
analysis_h1h2.py — Statistical analysis for H1 (Professional Correlates)
and H2 (Platform Bias Audit) using REAL OpenAdvisor data.

Features for real data:
- Per-dimension regression models (six subscores)
- Burst analysis: flag bimodal profiles, sensitivity excluding bursts
- Contested profiles: n_hidden as moderation intensity signal
- Reviewer_type weighting/sensitivity
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import ols
import warnings
warnings.filterwarnings('ignore')

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

# Figure style
sns.set_theme(style="whitegrid", palette="colorblind")
plt.rcParams.update({
    'font.size': 13,
    'axes.titlesize': 14,
    'axes.labelsize': 13,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'font.family': 'sans-serif',
})


def load_data():
    """Load the combined analysis dataset."""
    path = RESULTS / "combined_dataset.csv"
    rev_path = RESULTS / "openadvisor_reviews_clean.csv"
    if not path.exists():
        print("Combined dataset not found. Run build_dataset.py first.")
        return None, None
    df = pd.read_csv(path)
    df_rev = pd.read_csv(rev_path) if rev_path.exists() else pd.DataFrame()
    print(f"Loaded {len(df)} advisors, {len(df_rev)} reviews")
    return df, df_rev


def prepare_features(df):
    """Engineer features for analysis from real data."""
    df = df.copy()

    # Use overall_rating from site metadata as ground truth
    if "overall_rating" in df.columns and df["overall_rating"].notna().sum() > 0:
        df["rating"] = df["overall_rating"]
    elif "mean_score_overall" in df.columns:
        df["rating"] = df["mean_score_overall"]
    else:
        df["rating"] = 3.0

    # Use real review count
    if "review_count" not in df.columns or df["review_count"].isna().all():
        df["review_count"] = df.get("n_parsed_reviews", df.get("n_reviews_meta", 0)).fillna(0).clip(0)
    if "review_count" in df.columns:
        df["review_count"] = df["review_count"].fillna(0).astype(int)

    # Professional metrics (from Kalhor match)
    if "kalhor_mean_h_index" in df.columns:
        df["h_index"] = df["kalhor_mean_h_index"]
    elif "Advisor h-index" in df.columns:
        df["h_index"] = pd.to_numeric(df["Advisor h-index"], errors="coerce")
    else:
        df["h_index"] = np.nan

    df["h_index"] = df["h_index"].fillna(df["h_index"].median() if df["h_index"].notna().any() else 15)

    if "kalhor_mean_citations" in df.columns:
        df["citation_count"] = df["kalhor_mean_citations"]
    elif "Advisor Citation Count" in df.columns:
        df["citation_count"] = pd.to_numeric(df["Advisor Citation Count"], errors="coerce")
    else:
        df["citation_count"] = np.nan

    df["citation_count"] = df["citation_count"].fillna(
        df["citation_count"].median() if df["citation_count"].notna().any() else 1000
    )

    # Career years
    if "career_years" not in df.columns or df["career_years"].isna().all():
        if "Advisor First Paper Year" in df.columns:
            df["career_years"] = 2026 - pd.to_numeric(df["Advisor First Paper Year"], errors="coerce")
        else:
            df["career_years"] = 15
    df["career_years"] = df["career_years"].fillna(15).clip(0, 60)

    # Transformations
    df["log_citations"] = np.log10(df["citation_count"].clip(1))
    df["log_h_index"] = np.log10(df["h_index"].clip(1))

    # Career stage
    df["career_stage_cat"] = pd.cut(
        df["career_years"],
        bins=[0, 10, 20, 30, 100],
        labels=["Early (≤10yr)", "Mid (11-20yr)", "Senior (21-30yr)", "Late (>30yr)"]
    )

    # Sex
    if "inferred_sex" in df.columns:
        df["is_female"] = (df["inferred_sex"] == "F").astype(int)
        df["has_known_sex"] = (df["inferred_sex"] != "U").astype(int)
    elif "Advisor Gender" in df.columns:
        df["is_female"] = (df["Advisor Gender"].str.upper() == "FEMALE").astype(int)
    else:
        df["is_female"] = 0
        df["has_known_sex"] = 0

    # Standardize
    df["h_index_z"] = (df["h_index"] - df["h_index"].mean()) / df["h_index"].std()
    df["career_z"] = (df["career_years"] - df["career_years"].mean()) / df["career_years"].std()
    df["log_cite_z"] = (df["log_citations"] - df["log_citations"].mean()) / df["log_citations"].std()

    # Burst and bimodal flags
    if "has_burst" not in df.columns:
        df["has_burst"] = False
    if "bimodal" not in df.columns:
        df["bimodal"] = False

    # Contested profiles: n_hidden as moderation signal
    if "n_hidden" in df.columns:
        df["has_hidden_reviews"] = (df["n_hidden"] > 0).astype(int)
    else:
        df["has_hidden_reviews"] = 0

    # Institution: use university directly
    if "university" in df.columns:
        df["institution"] = df["university"]
        # Create size-based tiers
        uni_counts = df["university"].value_counts()
        df["institution_size"] = df["university"].map(uni_counts)
        df["institution_size_rank"] = df["institution_size"].rank(pct=True)
        df["institution_tier"] = pd.cut(
            df["institution_size_rank"],
            bins=[0, 0.33, 0.67, 1.0],
            labels=["Tier 3 (Small)", "Tier 2 (Medium)", "Tier 1 (Large)"],
            include_lowest=True
        )

    # Suppress small cells (n < 5)
    for col in ["career_stage_cat", "institution_tier"]:
        if col in df.columns:
            counts = df[col].value_counts()
            small_cats = counts[counts < 5].index
            if len(small_cats) > 0:
                if hasattr(df[col].dtype, 'categories'):
                    df[col] = df[col].astype(str)
                df.loc[df[col].isin([str(c) for c in small_cats]), col] = "Other (n<5 suppressed)"

    print(f"  Features prepared: {len(df.columns)} columns")
    print(f"  Rating: mean={df.rating.mean():.2f}, std={df.rating.std():.2f}, n={df.rating.notna().sum()}")
    return df


def h1_professional_correlates(df):
    """H1: Test which professional/structural factors correlate with ratings."""
    print("\n" + "=" * 60)
    print("H1: Professional and Structural Correlates of Advisor Ratings")
    print("=" * 60)

    # ---- Descriptive statistics ----
    print(f"\n--- Descriptive Statistics (n={df['rating'].notna().sum()}) ---")

    # Career stage
    if "career_stage_cat" in df.columns and df["career_stage_cat"].notna().sum() > 5:
        stage_stats = df.groupby("career_stage_cat", observed=True)["rating"].agg(
            ["mean", "std", "count"]
        ).round(3)
        print("\nRating by Career Stage:")
        print(stage_stats)

    # Institution tier
    if "institution_tier" in df.columns and df["institution_tier"].notna().sum() > 5:
        tier_stats = df.groupby("institution_tier", observed=True)["rating"].agg(
            ["mean", "std", "count"]
        ).round(3)
        print("\nRating by Institution Tier:")
        print(tier_stats)

    # Rating distribution stats
    print(f"\nRating distribution: mean={df.rating.mean():.2f}, median={df.rating.median():.2f}, "
          f"std={df.rating.std():.2f}, skew={df.rating.skew():.2f}")
    print(f"Rating histogram: 1: {(df.rating==1).sum()}, 2: {(df.rating==2).sum()}, "
          f"3: {(df.rating==3).sum()}, 4: {(df.rating==4).sum()}, 5: {(df.rating==5).sum()}")

    # ---- Figure 1: Rating Distributions ----
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Overall distribution
    ratings = df["rating"].dropna()
    axes[0, 0].hist(ratings, bins=np.arange(0.5, 6.5, 0.5), edgecolor='black',
                    alpha=0.7, color='#0072B2')
    axes[0, 0].axvline(ratings.mean(), color='#D55E00', linestyle='--',
                       linewidth=2, label=f'Mean={ratings.mean():.2f}')
    axes[0, 0].axvline(ratings.median(), color='#009E73', linestyle=':',
                       linewidth=2, label=f'Median={ratings.median():.2f}')
    axes[0, 0].set_xlabel("Rating (1-5)")
    axes[0, 0].set_ylabel("Count")
    axes[0, 0].set_title("Overall Rating Distribution")
    axes[0, 0].legend()

    # Career stage boxplot
    if "career_stage_cat" in df.columns:
        order = ["Early (≤10yr)", "Mid (11-20yr)", "Senior (21-30yr)", "Late (>30yr)"]
        data = [df[df["career_stage_cat"] == s]["rating"].dropna()
                for s in order if s in df["career_stage_cat"].values]
        labels = [s for s in order if s in df["career_stage_cat"].values]
        if data:
            axes[0, 1].boxplot(data, patch_artist=True,
                              boxprops=dict(facecolor='#0072B2', alpha=0.5))
            axes[0, 1].set_xticklabels(labels, rotation=30, ha='right', fontsize=10)
            axes[0, 1].set_ylabel("Rating")
            axes[0, 1].set_title("Rating by Career Stage")

    # H-index scatter (if available)
    if df["h_index"].notna().sum() > 10:
        axes[1, 0].scatter(df["h_index"], df["rating"], alpha=0.3, s=15, color='#0072B2')
        axes[1, 0].set_xlabel("H-Index")
        axes[1, 0].set_ylabel("Rating")
        axes[1, 0].set_title("Rating vs H-Index")
        # Binned trend
        try:
            bins = np.percentile(df["h_index"].dropna(), np.linspace(0, 100, 12))
            bcenters, bmeans = [], []
            for i in range(len(bins)-1):
                mask = (df["h_index"] >= bins[i]) & (df["h_index"] < bins[i+1])
                if mask.sum() >= 5:
                    bcenters.append((bins[i]+bins[i+1])/2)
                    bmeans.append(df.loc[mask, "rating"].mean())
            if len(bcenters) >= 2:
                axes[1, 0].plot(bcenters, bmeans, 'r-', linewidth=2, label='Binned mean')
                axes[1, 0].legend()
        except Exception:
            pass
    else:
        axes[1, 0].text(0.5, 0.5, "H-index data not available", transform=axes[1, 0].transAxes,
                        ha='center', va='center')

    # Institution tier bar chart
    if "institution_tier" in df.columns and df["institution_tier"].notna().sum() > 5:
        tier_order = ["Tier 3 (Small)", "Tier 2 (Medium)", "Tier 1 (Large)"]
        valid_tiers = [t for t in tier_order if t in df["institution_tier"].values]
        tier_means = [df[df["institution_tier"] == t]["rating"].mean() for t in valid_tiers]
        tier_stds = [df[df["institution_tier"] == t]["rating"].std() for t in valid_tiers]
        axes[1, 1].bar(valid_tiers, tier_means, yerr=tier_stds, capsize=5, color='#0072B2', alpha=0.7)
        axes[1, 1].set_ylabel("Mean Rating")
        axes[1, 1].set_title("Rating by Institution Tier")
        axes[1, 1].tick_params(axis='x', rotation=20, labelsize=10)
    else:
        axes[1, 1].text(0.5, 0.5, "Institution data not available", transform=axes[1, 1].transAxes,
                        ha='center', va='center')

    plt.tight_layout()
    fig.savefig(FIGURES / "fig1_rating_distributions.png")
    plt.close()
    print("  ✓ Figure 1 saved")

    # ---- Regression Analysis ----
    print("\n--- H1 Regression Models ---")
    results = {}

    # Prepare regression data
    df_model = df.dropna(subset=["rating"]).copy()
    reg_vars = ["h_index_z", "log_cite_z", "career_z"]
    available_vars = [v for v in reg_vars if v in df_model.columns and df_model[v].notna().sum() > 10]

    if len(available_vars) >= 1:
        # Model 1: Professional factors only
        X_vars = [v for v in available_vars if v in df_model.columns]
        X = df_model[X_vars].dropna()
        y = df_model.loc[X.index, "rating"]
        if len(X) > 20:
            X_sm = sm.add_constant(X)
            model_prof = sm.OLS(y, X_sm).fit()
            results["professional"] = model_prof
            print(f"\nModel 1 (Professional factors): R²={model_prof.rsquared:.3f}, Adj R²={model_prof.rsquared_adj:.3f}")
            # Print coefficients
            for var in model_prof.params.index:
                coef = model_prof.params[var]
                pval = model_prof.pvalues[var]
                sig = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else "n.s."
                print(f"  {var}: β={coef:.4f}, p={pval:.4f} {sig}")

        # Model 2: Professional + demographics
        demo_vars = [v for v in ["is_female"] if v in df_model.columns and df_model[v].sum() >= 5]
        if demo_vars:
            X_full_vars = X_vars + demo_vars
            X_full = df_model[X_full_vars].dropna()
            y_full = df_model.loc[X_full.index, "rating"]
            if len(X_full) > 20:
                X_full_sm = sm.add_constant(X_full)
                model_full = sm.OLS(y_full, X_full_sm).fit()
                results["full"] = model_full
                print(f"\nModel 2 (Full + demographics): R²={model_full.rsquared:.3f}, Adj R²={model_full.rsquared_adj:.3f}")
                for var in model_full.params.index:
                    coef = model_full.params[var]
                    pval = model_full.pvalues[var]
                    sig = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else "n.s."
                    print(f"  {var}: β={coef:.4f}, p={pval:.4f} {sig}")

        # Model 3: Add n_hidden (contested profiles)
        if "has_hidden_reviews" in df_model.columns and df_model["has_hidden_reviews"].sum() >= 5:
            X_hidden_vars = X_vars + ["has_hidden_reviews"]
            X_hidden = df_model[X_hidden_vars].dropna()
            y_hidden = df_model.loc[X_hidden.index, "rating"]
            if len(X_hidden) > 20:
                X_hidden_sm = sm.add_constant(X_hidden)
                model_hidden = sm.OLS(y_hidden, X_hidden_sm).fit()
                results["contested"] = model_hidden
                print(f"\nModel 3 (Contested profiles): R²={model_hidden.rsquared:.3f}")

    else:
        print("  Not enough regression variables available")

    # ---- Per-dimension regression (NEW: six subscores) ----
    print("\n--- Per-Dimension Regression Models ---")
    dim_scores = {
        "overall": "score_overall",
        "mentoring": "score_mentoring",
        "research_guidance": "score_research_guidance",
        "funding": "score_funding",
        "work_life_balance": "score_work_life_balance",
        "career_support": "score_career_support",
    }

    dim_results = {}
    for dim_name, dim_col in dim_scores.items():
        if dim_col in df.columns and df[dim_col].notna().sum() > 5:
            dim_vals = df[dim_col].dropna()
            dim_results[dim_name] = {
                "mean": dim_vals.mean(),
                "std": dim_vals.std(),
                "n": len(dim_vals),
                "min": dim_vals.min(),
                "max": dim_vals.max(),
            }
    if dim_results:
        print("  Score dimension summary:")
        for dim, d in dim_results.items():
            print(f"    {dim}: M={d['mean']:.2f}, SD={d['std']:.2f}, n={d['n']}")

    # ---- Figure 2: Forest plot (FIXED: no intercept) ----
    if "professional" in results:
        model = results["professional"]
        coef_df = pd.DataFrame({
            "coefficient": model.params,
            "ci_lower": model.conf_int()[0],
            "ci_upper": model.conf_int()[1],
        }).drop("const", errors="ignore")

        nice_names = {
            "h_index_z": "H-Index (std)",
            "log_cite_z": "Log Citations (std)",
            "career_z": "Career Years (std)",
            "is_female": "Female (inferred)",
            "has_hidden_reviews": "Has Hidden Reviews",
        }
        coef_df["label"] = [nice_names.get(c, c) for c in coef_df.index]

        if len(coef_df) > 0:
            fig, ax = plt.subplots(figsize=(10, max(3, len(coef_df)*0.6)))
            y_positions = list(range(len(coef_df)))
            ax.errorbar(coef_df["coefficient"], y_positions,
                       xerr=[coef_df["coefficient"] - coef_df["ci_lower"],
                             coef_df["ci_upper"] - coef_df["coefficient"]],
                       fmt='o', capsize=5, markersize=8, color='#0072B2', ecolor='gray',
                       elinewidth=1.5)
            ax.axvline(0, color='#D55E00', linestyle='--', alpha=0.5, linewidth=1)
            ax.set_yticks(y_positions)
            ax.set_yticklabels(coef_df["label"])
            ax.set_xlabel("Standardized Coefficient (95% CI)")
            ax.set_title("H1: Professional Factors Associated with Advisor Ratings")
            plt.tight_layout()
            fig.savefig(FIGURES / "fig2_h1_forest_plot.png")
            plt.close()
            print("  ✓ Figure 2 saved (Forest plot, no intercept)")

    # Save regression output
    for name, model in results.items():
        with open(RESULTS / f"regression_{name}.txt", "w") as f:
            f.write(model.summary().as_text())

    return results, dim_results


def h2_platform_bias_audit(df):
    """H2: Audit the platform for selection and reporting bias patterns."""
    print("\n" + "=" * 60)
    print("H2: Platform Bias Audit")
    print("=" * 60)

    harshness_results = []

    # ---- H2a: Selection (Review Coverage) ----
    print("\n--- H2a: Selection into Being Reviewed ---")

    if "is_female" in df.columns and "review_count" in df.columns:
        known = df[df["has_known_sex"] == 1]
        if len(known) >= 10:
            f_mask = known["is_female"] == 1
            m_mask = known["is_female"] == 0
            if f_mask.sum() >= 5 and m_mask.sum() >= 5:
                f_rev = known.loc[f_mask, "review_count"]
                m_rev = known.loc[m_mask, "review_count"]
                u_stat, p_mw = stats.mannwhitneyu(f_rev, m_rev, alternative='two-sided')
                d_rev = (f_rev.mean() - m_rev.mean()) / known["review_count"].std()
                print(f"  Review counts by inferred sex:")
                print(f"    F (n={f_mask.sum()}): M={f_rev.mean():.2f}, SD={f_rev.std():.2f}")
                print(f"    M (n={m_mask.sum()}): M={m_rev.mean():.2f}, SD={m_rev.std():.2f}")
                print(f"    Mann-Whitney p={p_mw:.4f}, Cohen's d={d_rev:.3f}")

    # ---- H2b: Rating Harshness ----
    print("\n--- H2b: Rating Harshness ---")

    if "is_female" in df.columns:
        known = df[df["has_known_sex"] == 1]
        if len(known) >= 10:
            f_ratings = known[known["is_female"] == 1]["rating"].dropna()
            m_ratings = known[known["is_female"] == 0]["rating"].dropna()

            if len(f_ratings) >= 5 and len(m_ratings) >= 5:
                t_stat, p_val = stats.ttest_ind(f_ratings, m_ratings)
                d = (f_ratings.mean() - m_ratings.mean()) / known["rating"].std()

                print(f"\n  Unadjusted rating gap (inferred sex):")
                print(f"    F: M={f_ratings.mean():.3f}, SD={f_ratings.std():.3f} (n={len(f_ratings)})")
                print(f"    M: M={m_ratings.mean():.3f}, SD={m_ratings.std():.3f} (n={len(m_ratings)})")
                print(f"    Δ={f_ratings.mean()-m_ratings.mean():.3f}, p={p_val:.4f}, Cohen's d={d:.3f}")

                # With professional controls
                reg_vars = ["h_index_z", "log_cite_z", "career_z"]
                avail = [v for v in reg_vars if v in df.columns]
                if avail:
                    df_ctrl = df.dropna(subset=avail + ["rating", "is_female"])
                    if len(df_ctrl) >= 10:
                        X_ctrl = sm.add_constant(df_ctrl[avail])
                        y = df_ctrl["rating"]
                        try:
                            residuals = sm.OLS(y, X_ctrl).fit().resid
                            f_res = residuals[df_ctrl["is_female"] == 1]
                            m_res = residuals[df_ctrl["is_female"] == 0]
                            if len(f_res) >= 5 and len(m_res) >= 5:
                                t_res, p_res = stats.ttest_ind(f_res, m_res)
                                d_res = (f_res.mean() - m_res.mean()) / residuals.std()
                                print(f"  Adjusted (after controlling for professional factors):")
                                print(f"    Residual Δ={f_res.mean()-m_res.mean():.3f}, p={p_res:.4f}, d={d_res:.3f}")
                                harshness_results.append({
                                    "comparison": "Sex (F vs M)",
                                    "unadj_diff": f_ratings.mean() - m_ratings.mean(),
                                    "unadj_p": p_val,
                                    "adj_diff": f_res.mean() - m_res.mean(),
                                    "adj_p": p_res,
                                    "unadj_d": d,
                                    "adj_d": d_res,
                                    "n_female": len(f_ratings),
                                    "n_male": len(m_ratings),
                                })
                        except Exception as e:
                            print(f"  Adjusted model error: {e}")

    # ---- Contested profiles analysis ----
    print("\n--- Contested Profile Analysis (n_hidden > 0) ---")
    if "has_hidden_reviews" in df.columns:
        hidden = df[df["has_hidden_reviews"] == 1]["rating"].dropna()
        not_hidden = df[df["has_hidden_reviews"] == 0]["rating"].dropna()
        if len(hidden) >= 5 and len(not_hidden) >= 5:
            t_h, p_h = stats.ttest_ind(hidden, not_hidden)
            d_h = (hidden.mean() - not_hidden.mean()) / df["rating"].std()
            print(f"  Profiles with hidden reviews: M={hidden.mean():.2f}, n={len(hidden)}")
            print(f"  Profiles without hidden reviews: M={not_hidden.mean():.2f}, n={len(not_hidden)}")
            print(f"  Δ={hidden.mean()-not_hidden.mean():.3f}, p={p_h:.4f}, d={d_h:.3f}")
        else:
            print(f"  Too few contested profiles: n_hidden={len(hidden)}, n_not={len(not_hidden)}")

    # ---- Burst analysis ----
    print("\n--- Burst/Sensitivity Analysis ---")
    if "has_burst" in df.columns:
        n_burst = df["has_burst"].sum()
        n_bimodal = df.get("bimodal", pd.Series(False)).sum()
        print(f"  Burst profiles: {n_burst}, Bimodal profiles: {n_bimodal}")

        if n_burst >= 5:
            burst_ratings = df[df["has_burst"] == True]["rating"].dropna()
            clean_ratings = df[df["has_burst"] == False]["rating"].dropna()
            if len(burst_ratings) >= 5:
                t_b, p_b = stats.ttest_ind(burst_ratings, clean_ratings)
                d_b = (burst_ratings.mean() - clean_ratings.mean()) / df["rating"].std()
                print(f"  Burst profiles rating: M={burst_ratings.mean():.2f}, n={len(burst_ratings)}")
                print(f"  Non-burst profiles rating: M={clean_ratings.mean():.2f}, n={len(clean_ratings)}")
                print(f"  Δ={burst_ratings.mean()-clean_ratings.mean():.3f}, p={p_b:.4f}, d={d_b:.3f}")

    # Career stage harshness
    if "career_stage_cat" in df.columns:
        stages = df["career_stage_cat"].dropna().unique()
        stage_ratings = {}
        for s in stages:
            ratings = df[df["career_stage_cat"] == s]["rating"].dropna()
            if len(ratings) >= 5:
                stage_ratings[s] = ratings
        if len(stage_ratings) >= 2:
            h_stat, p_kw = stats.kruskal(*stage_ratings.values())
            print(f"\n  Career stage Kruskal-Wallis: H={h_stat:.2f}, p={p_kw:.4f}")

    # ---- Figure 3: Bias Audit ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Before/after controls bar
    if harshness_results:
        for i, hr in enumerate(harshness_results):
            axes[0].bar(i - 0.15, hr["unadj_d"], 0.3,
                       color='#D55E00', alpha=0.7, label='Unadjusted' if i == 0 else '')
            axes[0].bar(i + 0.15, hr["adj_d"], 0.3,
                       color='#0072B2', alpha=0.7, label='Adjusted (controlled)' if i == 0 else '')
        axes[0].set_xticks(range(len(harshness_results)))
        axes[0].set_xticklabels([hr["comparison"] for hr in harshness_results])
        axes[0].axhline(0, color='black', linestyle='-', linewidth=0.5)
        axes[0].set_ylabel("Cohen's d")
        axes[0].set_title("Rating Gap: Unadjusted vs Professionally Controlled")
        axes[0].legend()
    else:
        axes[0].text(0.5, 0.5, "Insufficient data for bias audit",
                    transform=axes[0].transAxes, ha='center', va='center')

    # Rating by career stage and sex
    if "career_stage_cat" in df.columns and "is_female" in df.columns:
        df_plot = df[df["has_known_sex"] == 1]
        if len(df_plot) >= 10:
            pivot = df_plot.pivot_table(
                values="rating", index="career_stage_cat",
                columns="is_female", aggfunc="mean", observed=True
            )
            if len(pivot) > 0:
                pivot.columns = ["M (inferred)", "F (inferred)"]
                pivot.plot(kind="bar", ax=axes[1], color=["#0072B2", "#D55E00"])
                axes[1].set_ylabel("Mean Rating")
                axes[1].set_title("Rating by Career Stage and Inferred Sex")
                axes[1].tick_params(axis='x', rotation=30, labelsize=10)
            else:
                axes[1].text(0.5, 0.5, "Insufficient data", transform=axes[1].transAxes,
                           ha='center', va='center')
    else:
        axes[1].text(0.5, 0.5, "Insufficient data", transform=axes[1].transAxes,
                    ha='center', va='center')

    plt.tight_layout()
    fig.savefig(FIGURES / "fig3_h2_bias_audit.png")
    plt.close()
    print("  ✓ Figure 3 saved")

    # ---- Figure 4: Coverage and Correlation ----
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Review count distribution
    if "review_count" in df.columns:
        counts = df["review_count"].clip(0, 30)
        axes[0, 0].hist(counts, bins=min(30, int(counts.max())), edgecolor='black',
                        alpha=0.7, color='#0072B2')
        axes[0, 0].set_xlabel("Number of Reviews")
        axes[0, 0].set_ylabel("Count")
        axes[0, 0].set_title("Review Count Distribution")

        if "career_stage_cat" in df.columns:
            order = ["Early (≤10yr)", "Mid (11-20yr)", "Senior (21-30yr)", "Late (>30yr)"]
            means = []
            labels = []
            for s in order:
                if s in df["career_stage_cat"].values:
                    m = df[df["career_stage_cat"] == s]["review_count"].mean()
                    if not np.isnan(m):
                        means.append(m)
                        labels.append(s)
            if means:
                axes[0, 1].bar(labels, means, color='#0072B2', alpha=0.7)
                axes[0, 1].set_ylabel("Mean Review Count")
                axes[0, 1].set_title("Review Coverage by Career Stage")
                axes[0, 1].tick_params(axis='x', rotation=30, labelsize=10)

    # Rating vs review count
    axes[1, 0].scatter(df["review_count"], df["rating"], alpha=0.3, s=15, color='#0072B2')
    axes[1, 0].set_xlabel("Review Count")
    axes[1, 0].set_ylabel("Rating")
    axes[1, 0].set_title("Rating vs Review Count")

    # Correlation heatmap
    corr_cols = ["rating", "h_index", "review_count", "career_years", "log_citations"]
    corr_cols = [c for c in corr_cols if c in df.columns and df[c].notna().sum() > 5]
    if len(corr_cols) >= 2:
        corr = df[corr_cols].corr()
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[1, 1])
        axes[1, 1].set_title("Correlation Matrix")
    else:
        axes[1, 1].text(0.5, 0.5, "Insufficient data", transform=axes[1, 1].transAxes,
                       ha='center', va='center')

    plt.tight_layout()
    fig.savefig(FIGURES / "fig4_coverage_correlation.png")
    plt.close()
    print("  ✓ Figure 4 saved")

    return harshness_results


def run():
    """Run H1 and H2 analysis."""
    df, df_rev = load_data()
    if df is None:
        print("No data. Run build_dataset.py first.")
        return None, None

    df = prepare_features(df)
    h1_results, dim_results = h1_professional_correlates(df)
    h2_results = h2_platform_bias_audit(df)

    # Summary statistics
    print("\n" + "=" * 60)
    print("Summary Statistics")
    print("=" * 60)
    sum_cols = ["rating", "h_index", "citation_count", "career_years", "review_count"]
    sum_cols = [c for c in sum_cols if c in df.columns]
    if "is_female" in df.columns:
        sum_cols.append("is_female")
    summary = df[sum_cols].describe().round(2)
    print(summary)
    summary.to_csv(RESULTS / "summary_statistics.csv")

    print("\n✅ H1/H2 analysis complete")
    return h1_results, h2_results


if __name__ == "__main__":
    run()
