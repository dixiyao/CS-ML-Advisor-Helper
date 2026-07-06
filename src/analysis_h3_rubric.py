#!/usr/bin/env python3
"""
analysis_h3_rubric.py — Text analysis of REAL bilingual (Chinese/English)
review texts, behavioral theme extraction, and evidence-based
advisor-selection rubric for PhD applicants.

Uses VADER sentiment, keyword-based classification, LDA, and
DeepSeek LLM classification for validation (50-review sample).
"""

import pandas as pd
import numpy as np
import json
import os
import re
from pathlib import Path
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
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

# Behavioral themes for classification (NO demographic factors)
BEHAVIORAL_THEMES = {
    "authorship_credit": [
        "authorship", "credit", "co-author", "first author",
        "contribution", "paper credit", "not listed", "署名", "一作",
        "作者顺序", "挂名"
    ],
    "meeting_availability": [
        "meeting", "available", "responsive", "schedule", "office hour",
        "never available", "hard to reach", "rarely meets", "cancelled",
        "weekly", "regular meeting", "no meeting", "组会", "见面",
        "联系", "找不到", "不回复", "回复", "开会", "沟通", "交流",
    ],
    "funding_support": [
        "funding", "grant", "stipend", "salary", "financial", "money",
        "RA", "TA", "tuition", "paid", "unpaid", "funding cut",
        "no funding", "经费", "工资", "补助", "钱", "发钱",
        "没钱", "给钱", "奖学金", "劳务费",
    ],
    "research_direction": [
        "research direction", "project", "topic", "idea", "guidance",
        "technical", "hands-on", "hands-off", "independent",
        "scope", "thesis", "dissertation", "方向", "课题",
        "指导", "学术", "科研", "水平", "论文",
    ],
    "career_development": [
        "career", "job", "internship", "placement", "network",
        "recommendation", "postdoc", "industry", "academia",
        "job market", "professional", "工作", "就业", "毕业",
        "前途", "出路", "推荐", "实习",
    ],
    "work_pressure": [
        "pressure", "deadline", "expectation", "workload", "burnout",
        "stress", "weekend", "night", "long hours", "demanding",
        "unreasonable", "overwork", "pace", "压力", "加班",
        "熬夜", "push", "压榨", "累", "996", "轻松",
    ],
    "respect_communication": [
        "respect", "communication", "listen", "supportive",
        "understanding", "rude", "dismissive", "ignored",
        "belittled", "professional", "approachable", "kind",
        "patient", "尊重", "态度", "脾气", "耐心", "骂",
        "吼", "好说话", "和善", "关心", "人品",
    ],
    "immigration_visa_leverage": [
        "visa", "immigration", "international", "status",
        "OPT", "CPT", "green card", "foreign", "visa status",
        "签证", "身份", "国际学生", "绿卡",
    ],
    "graduation_timeline": [
        "graduate", "graduation", "defense", "comprehensive",
        "qualifying", "timeline", "delay", "stuck", "years",
        "finish", "ABD", "proposal", "毕业时间", "延期",
        "答辩", "毕不了业", "年限", "退学",
    ],
    "lab_culture": [
        "culture", "environment", "collaboration", "competition",
        "lab", "group", "colleagues", "peers", "team", "community",
        "social", "isolation", "belonging", "实验室", "氛围",
        "关系", "同学", "师兄", "师姐", "师弟", "师妹",
    ],
}


def load_data():
    """Load advisor and review data."""
    df = pd.read_csv(RESULTS / "combined_dataset.csv")
    rev_path = RESULTS / "openadvisor_reviews_clean.csv"
    df_rev = pd.read_csv(rev_path) if rev_path.exists() else pd.DataFrame()
    print(f"Loaded {len(df)} advisors, {len(df_rev)} reviews for H3")
    return df, df_rev


def vader_sentiment_analysis(df_rev):
    """Run VADER sentiment analysis on reviews (works best on English text)."""
    print("\n--- VADER Sentiment Analysis ---")
    analyzer = SentimentIntensityAnalyzer()

    sentiments = []
    for text in df_rev.get("body", []):
        if pd.notna(text) and len(str(text)) > 10:
            # Extract English portions for VADER (it works poorly on Chinese)
            text_str = str(text)
            # Simple English extraction: find ASCII-heavy segments
            english_parts = re.findall(r'[A-Za-z][A-Za-z\s.,!?;:\'\"-]{20,}', text_str)
            if english_parts:
                text_for_vader = ' '.join(english_parts)
            else:
                text_for_vader = text_str
            scores = analyzer.polarity_scores(text_for_vader)
        else:
            scores = {"neg": 0, "neu": 0, "pos": 0, "compound": 0}
        sentiments.append(scores)

    sent_df = pd.DataFrame(sentiments)
    df_rev = pd.concat([df_rev.reset_index(drop=True), sent_df.reset_index(drop=True)], axis=1)

    print(f"  Mean compound: {df_rev['compound'].mean():.3f}")
    print(f"  Mean positive: {df_rev['pos'].mean():.3f}")
    print(f"  Mean negative: {df_rev['neg'].mean():.3f}")
    print(f"  Mean neutral:  {df_rev['neu'].mean():.3f}")

    return df_rev


def classify_review_theme(text, theme_keywords):
    """Classify a review as containing a behavioral theme based on keyword matching."""
    if pd.isna(text) or not str(text).strip():
        return 0
    text_lower = str(text).lower()
    matches = sum(1 for kw in theme_keywords if kw in text_lower)
    return 1 if matches > 0 else 0


def manual_classification(df_rev):
    """Classify reviews into behavioral themes using keyword-based approach."""
    print("\n--- Theme Classification (Keyword-based) ---")

    body_col = "body" if "body" in df_rev.columns else "review_text"

    for theme_name, keywords in BEHAVIORAL_THEMES.items():
        col = f"theme_{theme_name}"
        df_rev[col] = df_rev[body_col].apply(
            lambda x: classify_review_theme(x, keywords)
        )

    # Calculate theme prevalence
    theme_cols = [f"theme_{name}" for name in BEHAVIORAL_THEMES]
    theme_prevalence = df_rev[theme_cols].mean().sort_values(ascending=False)
    theme_prevalence = (theme_prevalence * 100).round(1)

    print("  Theme Prevalence (% of reviews containing theme):")
    for theme, prev in theme_prevalence.items():
        short_name = theme.replace("theme_", "")
        print(f"    {short_name}: {prev:.1f}%")

    return df_rev, theme_prevalence


def deepseek_classify_reviews(df_rev, sample_size=50):
    """
    Use DeepSeek API to classify a sample of reviews into behavioral themes.
    Uses deepseek-v4-pro for validation quality.
    """
    api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not api_key:
        print("\n⚠️  No DEEPSEEK_API_KEY found — skipping LLM classification validation")
        return None

    print(f"\n--- DeepSeek LLM Classification (sample={sample_size}) ---")

    body_col = "body" if "body" in df_rev.columns else "review_text"
    if body_col not in df_rev.columns:
        print("  No review text column found")
        return None

    # Filter reviews with substantive text
    has_text = df_rev[body_col].fillna("").str.strip().str.len() > 20
    sample_pool = df_rev[has_text]
    if len(sample_pool) < sample_size:
        sample_size = min(len(sample_pool), 50)
    if sample_size < 5:
        print(f"  Too few reviews with text: {len(sample_pool)}")
        return None

    sample = sample_pool.sample(sample_size, random_state=42)

    theme_list = "\n".join([
        f"- {k}: signals include {', '.join(v[:8])}"
        for k, v in BEHAVIORAL_THEMES.items()
    ])

    predictions = []
    n_success = 0

    for i, (_, row) in enumerate(sample.iterrows()):
        text = str(row.get(body_col, ""))[:2000]
        if len(text) < 20:
            continue

        prompt = f"""Classify this graduate advisor review into behavioral themes.

Themes (choose from; include ALL that apply):
{theme_list}

Review text (may contain Chinese and English):
\"\"\"{text}\"\"\"

Return ONLY a JSON array of theme keys that apply. Example: ["meeting_availability", "work_pressure"]
If no themes match, return [].

JSON:"""

        try:
            import requests
            resp = requests.post(
                "https://api.deepseek.com/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "deepseek-v4-pro",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                    "max_tokens": 300,
                },
                timeout=45,
            )
            if resp.status_code == 200:
                result = resp.json()
                content = result["choices"][0]["message"]["content"]
                n_success += 1
                try:
                    themes = json.loads(content)
                except json.JSONDecodeError:
                    match = re.search(r'\[.*?\]', content, re.DOTALL)
                    if match:
                        try:
                            themes = json.loads(match.group(0))
                        except Exception:
                            themes = []
                    else:
                        themes = []
                predictions.append({
                    "review_idx": sample.index[i],
                    "themes": themes,
                    "text_preview": text[:150],
                })
            else:
                if i < 3:
                    print(f"  API error {resp.status_code} on review {i}")
        except Exception as e:
            if i < 3:
                print(f"  Error on review {i}: {e}")

    print(f"  Successfully classified: {n_success}/{sample_size} reviews")

    if predictions:
        df_llm = pd.DataFrame(predictions)
        df_llm.to_csv(RESULTS / "llm_classification_validation.csv", index=False)

        # Calculate agreement with keyword method
        print("\n  Keyword vs LLM classification (agreement):")
        agreement_results = []
        for theme in BEHAVIORAL_THEMES:
            theme_col = f"theme_{theme}"
            keyword_hits = 0
            llm_hits = 0
            for p in predictions:
                idx = p["review_idx"]
                if idx in sample.index and theme_col in df_rev.columns:
                    if df_rev.loc[idx, theme_col] == 1:
                        keyword_hits += 1
                    if theme in p.get("themes", []):
                        llm_hits += 1

            if keyword_hits + llm_hits > 0:
                agreement_results.append({
                    "theme": theme,
                    "keyword_count": keyword_hits,
                    "llm_count": llm_hits,
                })

        if agreement_results:
            df_agreement = pd.DataFrame(agreement_results)
            print(df_agreement.to_string())

            # Overall agreement
            total_kw = sum(r["keyword_count"] for r in agreement_results)
            total_llm = sum(r["llm_count"] for r in agreement_results)
            print(f"\n  Total keyword hits: {total_kw}, Total LLM hits: {total_llm}")
            print(f"  LLM/Keyword ratio: {total_llm/total_kw:.2f}" if total_kw > 0 else "  N/A")

        return df_llm

    return None


def build_lda_topics(df_rev):
    """Run LDA topic modeling on review texts."""
    print("\n--- LDA Topic Modeling ---")
    body_col = "body" if "body" in df_rev.columns else "review_text"
    if body_col not in df_rev.columns:
        return None

    texts = df_rev[body_col].fillna("").tolist()
    texts = [str(t) for t in texts if len(str(t)) > 20]

    if len(texts) < 10:
        print("  Not enough review texts for LDA")
        return None

    vectorizer = TfidfVectorizer(
        max_features=500, stop_words='english',
        ngram_range=(1, 2), max_df=0.9, min_df=2
    )
    tfidf = vectorizer.fit_transform(texts)

    n_topics = min(6, max(2, len(texts) // 50))
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=10)
    lda.fit(tfidf)

    feature_names = vectorizer.get_feature_names_out()
    topics = {}
    for topic_idx, topic in enumerate(lda.components_):
        top_words = [feature_names[i] for i in topic.argsort()[-10:]][::-1]
        topics[f"Topic_{topic_idx+1}"] = top_words
        print(f"  Topic {topic_idx+1}: {', '.join(top_words[:8])}")

    return topics


def build_rubric(df, df_rev, theme_prevalence):
    """Build evidence-based advisor-selection rubric from behavioral themes."""
    print("\n" + "=" * 60)
    print("H3: Evidence-Based Advisor-Selection Rubric")
    print("=" * 60)

    rubric_map = {
        "meeting_availability": {
            "question": "How often does the advisor meet with students? What is the typical meeting duration?",
            "sources_to_check": "Ask current/former students; check if meetings are regularly scheduled",
            "weight": 0.20,
        },
        "respect_communication": {
            "question": "How do current students describe the advisor's communication and interpersonal style?",
            "sources_to_check": "Observe lab interactions during visit; ask students privately",
            "weight": 0.18,
        },
        "funding_support": {
            "question": "What is the funding situation? How many semesters of guaranteed support? RA/TA ratio?",
            "sources_to_check": "Grant databases; department funding policy; ask lab members",
            "weight": 0.15,
        },
        "work_pressure": {
            "question": "What are the work expectations? Are weekends/evenings expected? Lab attrition rate?",
            "sources_to_check": "Ask about typical work hours; check student completion rates",
            "weight": 0.12,
        },
        "career_development": {
            "question": "Where do alumni go after graduating? Does the advisor actively support career development?",
            "sources_to_check": "Lab website alumni page; LinkedIn; ask about internship policy",
            "weight": 0.10,
        },
        "research_direction": {
            "question": "How are projects assigned? How much independence do students have in research direction?",
            "sources_to_check": "Read recent publications; ask about project selection process",
            "weight": 0.10,
        },
        "lab_culture": {
            "question": "What is the lab environment like? Collaborative or competitive?",
            "sources_to_check": "Visit the lab; observe interactions; ask about social dynamics",
            "weight": 0.07,
        },
        "graduation_timeline": {
            "question": "What is the average time to degree? How many students have left without completing?",
            "sources_to_check": "Department statistics; ask about ABD students and outcomes",
            "weight": 0.05,
        },
        "authorship_credit": {
            "question": "What are the authorship norms in the lab? How are contributions credited?",
            "sources_to_check": "Review author order patterns in publications; ask students directly",
            "weight": 0.02,
        },
        "immigration_visa_leverage": {
            "question": "How does the advisor support international students with visa/immigration issues?",
            "sources_to_check": "International student office; ask international lab members privately",
            "weight": 0.01,
        },
    }

    # Adjust weights based on prevalence in reviews
    if theme_prevalence is not None:
        for theme_name in BEHAVIORAL_THEMES:
            col = f"theme_{theme_name}"
            if col in theme_prevalence.index:
                prevalence = theme_prevalence[col] / 100
                if theme_name in rubric_map:
                    expert_w = rubric_map[theme_name]["weight"]
                    rubric_map[theme_name]["weight"] = 0.7 * expert_w + 0.3 * prevalence

        total_w = sum(v["weight"] for v in rubric_map.values())
        for k in rubric_map:
            rubric_map[k]["weight"] = rubric_map[k]["weight"] / total_w

    # Build rubric table
    rubric_rows = []
    for theme, info in sorted(rubric_map.items(), key=lambda x: x[1]["weight"], reverse=True):
        rubric_rows.append({
            "Dimension": theme.replace("_", " ").title(),
            "Key Question": info["question"],
            "Weight": f"{info['weight']:.2f}",
            "Verification Source": info["sources_to_check"],
        })

    df_rubric = pd.DataFrame(rubric_rows)
    df_rubric.to_csv(RESULTS / "advisor_selection_rubric.csv", index=False)
    print("  ✓ Rubric saved")

    return rubric_map, df_rubric


def generate_figures(df, df_rev, theme_prevalence, rubric_map):
    """Generate H3 figures with colorblind palette."""
    body_col = "body" if "body" in df_rev.columns else "review_text"

    # ---- Figure 5: Theme Prevalence ----
    fig, ax = plt.subplots(figsize=(10, 6))
    if theme_prevalence is not None:
        prev = theme_prevalence.sort_values(ascending=True)
        nice_names = [x.replace("theme_", "").replace("_", " ").title() for x in prev.index]
        colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(prev)))
        ax.barh(range(len(prev)), prev.values, color="#0072B2", alpha=0.8)
        ax.set_yticks(range(len(prev)))
        ax.set_yticklabels(nice_names)
        ax.set_xlabel("Prevalence (% of reviews)")
        ax.set_title("Behavioral Theme Prevalence in Advisor Reviews")
    plt.tight_layout()
    fig.savefig(FIGURES / "fig5_theme_prevalence.png")
    plt.close()
    print("  ✓ Figure 5 saved (Theme prevalence)")

    # ---- Figure 6: Sentiment Analysis ----
    if "compound" in df_rev.columns:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].hist(df_rev["compound"], bins=30, edgecolor='black', alpha=0.7, color='#0072B2')
        axes[0].axvline(df_rev["compound"].mean(), color='#D55E00', linestyle='--',
                       linewidth=2, label=f'Mean={df_rev["compound"].mean():.2f}')
        axes[0].axvline(0, color='gray', linestyle=':')
        axes[0].set_xlabel("VADER Compound Score")
        axes[0].set_ylabel("Count")
        axes[0].set_title("Sentiment Distribution of Reviews")
        axes[0].legend()

        sent_means = df_rev[["pos", "neu", "neg"]].mean()
        colors = ['#009E73', 'gray', '#D55E00']
        axes[1].bar(["Positive", "Neutral", "Negative"], sent_means.values,
                   color=colors, alpha=0.7)
        axes[1].set_ylabel("Mean Score")
        axes[1].set_title("Average Sentiment Components")
        plt.tight_layout()
        fig.savefig(FIGURES / "fig6_sentiment_analysis.png")
        plt.close()
        print("  ✓ Figure 6 saved (Sentiment analysis)")

    # ---- Figure 7: Theme Co-occurrence ----
    theme_cols = [c for c in df_rev.columns if c.startswith("theme_")]
    available_themes = [c for c in theme_cols if c in df_rev.columns and df_rev[c].sum() >= 3]

    # ---- Figure 8: Rubric Dimensions ----
    if rubric_map:
        sorted_rubric = sorted(rubric_map.items(), key=lambda x: x[1]["weight"], reverse=True)
        names = [r[0].replace("_", " ").title() for r in sorted_rubric]
        weights = [r[1]["weight"] for r in sorted_rubric]

        # Pair Figure 7 and Figure 8 side by side when possible
        if len(available_themes) >= 3:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

            # Theme co-occurrence
            theme_cooc = df_rev[available_themes].corr()
            nice_labels = [c.replace("theme_", "").replace("_", " ").title() for c in theme_cooc.columns]
            sns.heatmap(theme_cooc, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                       xticklabels=nice_labels, yticklabels=nice_labels, ax=ax1,
                       annot_kws={"fontsize": 8})
            ax1.set_title("Theme Co-occurrence Matrix")
            ax1.tick_params(labelsize=8)

            # Rubric
            colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(names)))
            ax2.barh(range(len(names)), weights, color='#0072B2', alpha=0.8)
            ax2.set_yticks(range(len(names)))
            ax2.set_yticklabels(names)
            ax2.set_xlabel("Rubric Weight")
            ax2.set_title("Advisor Selection Rubric Dimensions\n(Behavioral & Structural Factors Only)")
            ax2.invert_yaxis()
        else:
            # Just rubric
            fig, ax2 = plt.subplots(1, 1, figsize=(8, 6))
            ax2.barh(range(len(names)), weights, color='#0072B2', alpha=0.8)
            ax2.set_yticks(range(len(names)))
            ax2.set_yticklabels(names)
            ax2.set_xlabel("Rubric Weight")
            ax2.set_title("Advisor Selection Rubric Dimensions\n(Behavioral & Structural Factors Only)")
            ax2.invert_yaxis()

        plt.tight_layout()
        fig.savefig(FIGURES / "fig7_theme_cooccurrence.png")
        plt.close()
        print("  ✓ Figure 7+8 saved (Theme co-occurrence + Rubric)")

    # Also save rubric separately
    if rubric_map:
        fig, ax = plt.subplots(figsize=(8, 6))
        sorted_rubric = sorted(rubric_map.items(), key=lambda x: x[1]["weight"], reverse=True)
        names = [r[0].replace("_", " ").title() for r in sorted_rubric]
        weights = [r[1]["weight"] for r in sorted_rubric]
        ax.barh(range(len(names)), weights, color='#0072B2', alpha=0.8)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names)
        ax.set_xlabel("Rubric Weight")
        ax.set_title("Advisor Selection Rubric Dimensions")
        ax.invert_yaxis()
        plt.tight_layout()
        fig.savefig(FIGURES / "fig8_rubric_dimensions.png")
        plt.close()
        print("  ✓ Figure 8 saved (Rubric dimensions)")


def run():
    """Run H3 text analysis and rubric synthesis."""
    df, df_rev = load_data()
    if df is None:
        print("No data. Run build_dataset.py first.")
        return None, None

    # Sentiment analysis
    df_rev = vader_sentiment_analysis(df_rev)

    # Theme classification
    df_rev, theme_prevalence = manual_classification(df_rev)

    # LDA topic modeling
    lda_topics = build_lda_topics(df_rev)

    # DeepSeek LLM validation (if API key available)
    llm_results = deepseek_classify_reviews(df_rev, sample_size=50)

    # Build rubric
    rubric_map, df_rubric = build_rubric(df, df_rev, theme_prevalence)

    # Generate figures
    generate_figures(df, df_rev, theme_prevalence, rubric_map)

    # Save processed reviews
    df_rev.to_csv(RESULTS / "reviews_processed.csv", index=False)

    print("\n✅ H3 text analysis and rubric synthesis complete")
    return rubric_map, None


if __name__ == "__main__":
    run()
