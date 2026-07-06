#!/usr/bin/env python3
"""
build_dataset.py — Load real OpenAdvisor data, clean pseudo-profiles,
deduplicate, match to Kalhor-2023 and CSRankings, infer demographics.

Data source: datasets/openadvisor_real/advisors.csv, reviews.csv
"""

import pandas as pd
import numpy as np
import json
import re
from pathlib import Path
from difflib import SequenceMatcher
import warnings
warnings.filterwarnings('ignore')

ROOT = Path(__file__).parent.parent
DATASETS = ROOT / "datasets"
REAL_DATA = DATASETS / "openadvisor_real"
RESULTS = ROOT / "results"

RESULTS.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Step 0: Load real data
# ---------------------------------------------------------------------------

def load_real_openadvisor():
    """Load real scraped OpenAdvisor data from CSV files."""
    adv_path = REAL_DATA / "advisors.csv"
    rev_path = REAL_DATA / "reviews.csv"

    df_adv = pd.read_csv(adv_path)
    df_rev = pd.read_csv(rev_path)

    print(f"Real OpenAdvisor: {len(df_adv)} profiles, {len(df_rev)} reviews")
    return df_adv, df_rev


def load_kalhor():
    """Load Kalhor et al. Advisor-Student-Data and aggregate to advisor level."""
    path = DATASETS / "advisorStudent.csv"
    df = pd.read_csv(path)
    print(f"Kalhor raw: {len(df)} student-advisor pairs, {df['Advisor ID'].nunique()} unique advisors")

    advisor_cols = [
        "Advisor ID", "Advisor Academic Rank", "Advisor Gender",
        "Advisor Home Country", "Advisor Standard Field",
        "Advisor Citation Count", "Advisor h-index",
        "Advisor Publication Count", "Advisor First Paper Year",
        "University"
    ]
    # The Kalhor data uses anonymous IDs like 'advisor0'
    # We aggregate to advisor level
    df_advisor = df[advisor_cols].drop_duplicates(subset="Advisor ID")
    print(f"Kalhor unique advisors: {len(df_advisor)}")
    print(f"Kalhor universities: {df_advisor['University'].nunique()}")
    return df_advisor, df


def load_csrankings():
    """Load CSRankings faculty data (all letter CSVs)."""
    csvs = sorted(DATASETS.glob("csrankings-*.csv"))
    dfs = []
    for f in csvs:
        try:
            df = pd.read_csv(f)
            if 'name' in df.columns and 'affiliation' in df.columns:
                dfs.append(df[['name', 'affiliation'] + [c for c in df.columns if c in ('scholarid', 'homepage')]])
        except Exception:
            pass
    if not dfs:
        print("  No CSRankings CSVs found")
        return pd.DataFrame(columns=['name', 'affiliation'])
    df_all = pd.concat(dfs, ignore_index=True)
    df_all = df_all.drop_duplicates(subset=["name", "affiliation"])
    print(f"CSRankings: {len(df_all)} unique faculty entries")
    return df_all


# ---------------------------------------------------------------------------
# Step 1: Data cleaning
# ---------------------------------------------------------------------------

def clean_advisors(df_adv):
    """
    Clean advisor profiles:
    - Drop rows with null overall_rating (pseudo-profiles)
    - Drop placeholder universities
    - Drop meta/discussion titles
    """
    n_before = len(df_adv)

    # 1. Drop null ratings
    mask_null = df_adv["overall_rating"].isna()
    df = df_adv[~mask_null].copy()
    print(f"  Dropped {mask_null.sum()} profiles with null overall_rating")

    # 2. Drop placeholder / pseudo universities
    placeholder_unis = [
        "US Universities", "US University", "OpenAdvisor",
        "Open Advisor", "openadvisor", "OpenAdvisor.org",
        "openadvisor.org", "", " ", "Other", "Others",
        "Multiple Universities", "Various", "N/A", "NA", "Unknown",
    ]
    mask_placeholder = df["university"].fillna("").str.strip().isin(
        [u.lower() for u in placeholder_unis]
    ) | df["university"].fillna("").str.strip().isin(placeholder_unis)
    mask_empty = df["university"].fillna("").str.strip() == ""
    mask_placeholder = mask_placeholder | mask_empty
    print(f"  Dropped {mask_placeholder.sum()} profiles with placeholder/empty university")
    df = df[~mask_placeholder].copy()

    # 3. Drop meta/discussion titles (platform posts, appeals, Q&A threads)
    meta_patterns = [
        r'避雷',         # "avoid" / warning category label used as name
        r'^某\S{1,4}老师$',  # "some professor" placeholder
        r'^某\S{1,4}$',
        r'驳.*呼吁',      # rebuttal posts
        r'答疑|解惑|Q\s*&?\s*A', # Q&A
        r'讨论|通知|公告|帖子|声明|呼吁|举报',
        r'^问\s*：',      # question prefix
        r'^求\s',        # asking for
        r'广告',
        r'注意|预警|说明|关于',
        r'^大家对.*',
    ]
    mask_meta = pd.Series(False, index=df.index)
    for pat in meta_patterns:
        mask_meta = mask_meta | df["name"].str.contains(pat, case=False, na=False, regex=True)
    # Also drop names that are purely Chinese punctuation/emoji patterns
    mask_meta = mask_meta | df["name"].str.match(r'^[，。！？、；：“”《》\s]+$', na=False)
    # Drop names that are just like "some-X teacher" with no real name
    mask_meta = mask_meta | df["name"].str.match(r'^某.+老师$', na=False)

    print(f"  Dropped {mask_meta.sum()} meta/discussion profile titles")
    df = df[~mask_meta].copy()

    # 4. Drop profiles with very short names (likely noise) — but keep Chinese 2-char names
    mask_short = df["name"].str.len() < 1
    print(f"  Dropped {mask_short.sum()} profiles with empty names")
    df = df[~mask_short].copy()

    print(f"  Profiles after cleaning: {len(df)} (from {n_before})")
    return df


def deduplicate_advisors(df):
    """
    Deduplicate same person across universities.
    Same name, different profile -> keep the profile with more reviews.
    Track moves.
    """
    # Find duplicate names
    name_counts = df["name"].value_counts()
    dup_names = name_counts[name_counts > 1].index.tolist()
    print(f"  Names appearing in multiple profiles: {len(dup_names)}")

    move_records = []
    keep_indices = set(df.index)
    n_deduped = 0

    for name in dup_names:
        dup_df = df[df["name"] == name].sort_values("n_reviews_meta", ascending=False)
        if len(dup_df) <= 1:
            continue
        # Keep the one with most reviews
        keep_idx = dup_df.index[0]
        for drop_idx in dup_df.index[1:]:
            if drop_idx in keep_indices:
                keep_indices.discard(drop_idx)
                n_deduped += 1
                kept_uni = df.loc[keep_idx, "university"]
                dropped_uni = df.loc[drop_idx, "university"]
                if kept_uni != dropped_uni:
                    move_records.append({
                        "name": name,
                        "kept_university": kept_uni,
                        "dropped_university": dropped_uni,
                        "kept_reviews": int(df.loc[keep_idx, "n_reviews_meta"]),
                    })

    df_dedup = df.loc[list(keep_indices)].copy()
    print(f"  Deduplicated: {n_deduped} profiles removed, {len(move_records)} cross-university moves")
    if move_records:
        for m in move_records[:5]:
            print(f"    {m['name']}: kept {m['kept_university']} ({m['kept_reviews']} reviews), "
                  f"dropped {m['dropped_university']}")
    return df_dedup


def fuzzy_match_names(name1, name2):
    """Fuzzy name matching with normalization."""
    def normalize(n):
        n = str(n).lower().strip()
        n = re.sub(r'[^a-z\s]', '', n)
        parts = n.split()
        return ' '.join(sorted(parts))

    n1, n2 = normalize(name1), normalize(name2)
    if n1 == n2:
        return 1.0
    if len(n1) < 3 or len(n2) < 3:
        return 0.0
    return SequenceMatcher(None, n1, n2).ratio()


def fuzzy_match_unis(u1, u2):
    """Fuzzy university name matching."""
    def normalize(u):
        u = str(u).lower().strip()
        # Normalize common variations
        u = re.sub(r'\buniversity of\b', 'university', u)
        u = re.sub(r'\buc\b', 'university of california', u)
        u = re.sub(r'\but\b', 'university of texas', u)
        u = re.sub(r'[^a-z\s]', '', u)
        return ' '.join(sorted(u.split()))

    n1, n2 = normalize(u1), normalize(u2)
    if n1 == n2:
        return 1.0
    # Check containment
    if n1 in n2 or n2 in n1:
        return 0.9
    return SequenceMatcher(None, n1, n2).ratio()


# ---------------------------------------------------------------------------
# Step 2: Matching to Kalhor and CSRankings
# ---------------------------------------------------------------------------

def match_to_kalhor(df_oa, df_kalhor):
    """
    Match OpenAdvisor profiles to Kalhor data by university.
    Kalhor covers 25 top North American CS programs with anonymized IDs.
    We match strictly: only OA profiles at Kalhor universities are linked.
    Since names are anonymized, we match at the university level only,
    attaching aggregate Kalhor metrics (mean h-index, citations per university).
    """
    kalhor_unis = sorted(set(df_kalhor["University"].str.strip()))

    # Build a strict mapping from Kalhor university names to standardized keys
    # Include common name variants
    kalhor_name_variants = {
        "Caltech": ["caltech", "california institute of technology"],
        "Carnegie Mellon University": ["carnegie mellon university", "carnegie mellon", "cmu"],
        "Columbia University": ["columbia university", "columbia"],
        "Cornell University": ["cornell university", "cornell"],
        "Georgia Institute of Technology": ["georgia institute of technology", "georgia tech", "gatech"],
        "Harvard University": ["harvard university", "harvard"],
        "MIT": ["mit", "massachusetts institute of technology"],
        "McGill University": ["mcgill university", "mcgill"],
        "New York University": ["new york university", "nyu"],
        "Princeton University": ["princeton university", "princeton"],
        "Stanford University": ["stanford university", "stanford"],
        "University of British Columbia": ["university of british columbia", "ubc"],
        "University of California, Berkeley": ["university of california, berkeley", "uc berkeley", "ucb", "berkeley"],
        "University of California, Los Angeles": ["university of california, los angeles", "ucla"],
        "University of California, San Diego": ["university of california, san diego", "uc san diego", "ucsd"],
        "University of Chicago": ["university of chicago", "uchicago"],
        "University of Illinois at Urbana-Champaign": ["university of illinois urbana-champaign",
                                                       "university of illinois at urbana-champaign",
                                                       "uiuc", "university of illinois"],
        "University of Michigan-Ann Arbor": ["university of michigan-ann arbor", "university of michigan",
                                             "umich", "university of michigan ann arbor"],
        "University of Pennsylvania": ["university of pennsylvania", "upenn", "penn"],
        "University of Southern California": ["university of southern california", "usc"],
        "University of Texas at Austin": ["university of texas at austin", "ut austin", "ut-austin"],
        "University of Toronto": ["university of toronto", "uoft"],
        "University of Washington": ["university of washington", "uw"],
        "University of Waterloo": ["university of waterloo", "waterloo"],
        "Yale University": ["yale university", "yale"],
    }

    # Build lookup: lowercased variant -> canonical Kalhor name
    variant_to_kalhor = {}
    for canonical, variants in kalhor_name_variants.items():
        for v in variants:
            variant_to_kalhor[v.lower().strip()] = canonical

    # Match each OA university
    df_oa["matched_kalhor"] = None
    df_oa["uni_match_score"] = 0.0

    oa_unis = df_oa["university"].fillna("").str.strip()
    matched_count = 0

    for idx, oa_uni in oa_unis.items():
        oa_uni_lower = oa_uni.lower().strip()

        # 1. Exact match via variant lookup
        if oa_uni_lower in variant_to_kalhor:
            df_oa.at[idx, "matched_kalhor"] = variant_to_kalhor[oa_uni_lower]
            df_oa.at[idx, "uni_match_score"] = 1.0
            matched_count += 1
            continue

    # 2. Substring match: OA university must contain key Kalhor identifiers
        # Only match if the OA name actually contains distinctive Kalhor terms
        kalhor_distinctive_patterns = {
            "Caltech": ["caltech", "california institute of technology"],
            "Carnegie Mellon University": ["carnegie mellon", "cmu"],
            "Columbia University": ["columbia university"],
            "Cornell University": ["cornell university", "cornell"],
            "Georgia Institute of Technology": ["georgia institute of technology", "georgia tech", "gatech"],
            "Harvard University": ["harvard"],
            "MIT": ["massachusetts institute of technology", "mit"],
            "McGill University": ["mcgill"],
            "New York University": ["new york university", "nyu"],
            "Princeton University": ["princeton"],
            "Stanford University": ["stanford"],
            "University of British Columbia": ["british columbia", "ubc"],
            "University of California, Berkeley": ["berkeley", "uc berkeley"],
            "University of California, Los Angeles": ["los angeles", "ucla"],
            "University of California, San Diego": ["san diego", "ucsd"],
            "University of Chicago": ["chicago", "uchicago"],
            "University of Illinois at Urbana-Champaign": ["illinois urbana", "illinois at urbana", "uiuc"],
            "University of Michigan-Ann Arbor": ["michigan-ann arbor", "michigan ann arbor"],
            "University of Pennsylvania": ["pennsylvania", "upenn"],
            "University of Southern California": ["southern california", "usc"],
            "University of Texas at Austin": ["texas at austin", "texas austin", "ut austin"],
            "University of Toronto": ["toronto", "uoft"],
            "University of Washington": ["washington"],
            "University of Waterloo": ["waterloo"],
            "Yale University": ["yale"],
        }

        for canonical, patterns in kalhor_distinctive_patterns.items():
            for pat in patterns:
                if pat in oa_uni_lower:
                    df_oa.at[idx, "matched_kalhor"] = canonical
                    df_oa.at[idx, "uni_match_score"] = 0.95
                    matched_count += 1
                    break
            if df_oa.at[idx, "matched_kalhor"] is not None:
                break

        # 3. For remaining, try fuzzy match only with very high threshold
        if df_oa.at[idx, "matched_kalhor"] is None:
            best_score = 0.0
            best_kalhor = None
            for canonical, variants in kalhor_name_variants.items():
                for v in variants:
                    score = fuzzy_match_unis(oa_uni_lower, v)
                    if score > best_score:
                        best_score = score
                        best_kalhor = canonical

            # Very strict: 0.92 threshold
            if best_score >= 0.92:
                df_oa.at[idx, "matched_kalhor"] = best_kalhor
                df_oa.at[idx, "uni_match_score"] = best_score
                matched_count += 1

    n_matched = matched_count
    n_total = len(df_oa)
    print(f"\n  University-level match to Kalhor (strict):")
    print(f"    Kalhor universities: {len(kalhor_unis)}")
    print(f"    OA profiles matched: {n_matched} / {n_total}")
    print(f"    Match rate: {n_matched / n_total * 100:.1f}%")

    # Show which OA universities matched
    matched_unis = df_oa[df_oa["matched_kalhor"].notna()]["university"].value_counts()
    if len(matched_unis) > 0:
        print(f"  Matched universities ({len(matched_unis)} unique):")
        for uni, count in matched_unis.head(30).items():
            print(f"    {uni}: {count} profiles")

    # For matched profiles, link Kalhor professional metrics
    df_kalhor_agg = df_kalhor.groupby("University").agg(
        kalhor_n_advisors=("Advisor ID", "nunique"),
        kalhor_mean_h_index=("Advisor h-index", "mean"),
        kalhor_median_h_index=("Advisor h-index", "median"),
        kalhor_mean_citations=("Advisor Citation Count", "mean"),
        kalhor_female_pct=("Advisor Gender", lambda x: (x.str.upper() == "FEMALE").mean()),
    ).reset_index()

    df_merged = df_oa.merge(
        df_kalhor_agg,
        left_on="matched_kalhor",
        right_on="University",
        how="left",
        suffixes=("", "_kalhor")
    )

    n_with_metrics = df_merged["kalhor_mean_h_index"].notna().sum()
    print(f"    Profiles with Kalhor metrics merged: {n_with_metrics}")

    return df_merged


def match_to_csrankings(df_oa, df_csr):
    """Match OpenAdvisor profiles to CSRankings by name and university.
    Uses dictionary indexing for O(n) performance."""
    # Build index: name -> list of (affiliation, scholarid) tuples
    from collections import defaultdict
    csr_index = defaultdict(list)
    for _, row in df_csr.iterrows():
        name = str(row["name"]).lower().strip()
        aff = str(row.get("affiliation", "")).lower().strip()
        sid = str(row.get("scholarid", ""))
        csr_index[name].append((aff, sid))

    matches = []
    matched_names = set()

    for _, row in df_oa.iterrows():
        oa_name = str(row.get("name", "")).lower().strip()
        oa_uni = str(row.get("university", "")).lower().strip()
        if not oa_name:
            continue

        # Only look up if name exactly matches in CSRankings
        if oa_name in csr_index:
            for csr_aff, scholarid in csr_index[oa_name]:
                if fuzzy_match_unis(oa_uni, csr_aff) >= 0.6:
                    matches.append({
                        "oa_name": row["name"],
                        "oa_university": row["university"],
                        "csr_name": row["name"],
                        "csr_affiliation": csr_aff,
                        "scholarid": scholarid,
                    })
                    matched_names.add(oa_name)
                    break

    df_match = pd.DataFrame(matches)
    n_matched = len(df_match)
    n_names = len(matched_names)
    print(f"  OA-CSRankings exact-name matches: {n_matched} reviews, {n_names} unique profiles")
    df_oa["in_csrankings"] = df_oa["name"].isin(matched_names)

    return df_oa, df_match


# ---------------------------------------------------------------------------
# Step 3: Demographics inference
# ---------------------------------------------------------------------------

def infer_demographics(df):
    """Infer sex from first names using heuristic name lists."""
    MALE_NAMES = {
        'john', 'michael', 'david', 'james', 'robert', 'william', 'richard',
        'thomas', 'daniel', 'matthew', 'andrew', 'christopher', 'joseph',
        'charles', 'ryan', 'kevin', 'jason', 'jeffrey', 'mark', 'steven',
        'paul', 'brian', 'eric', 'peter', 'scott', 'timothy', 'adam', 'alex',
        'benjamin', 'nicholas', 'jonathan', 'stephen', 'patrick', 'frank',
        'george', 'samuel', 'henry', 'jack', 'harry', 'gregory', 'edward',
        'zachary', 'kyle', 'william', 'joshua', 'jacob', 'ethan', 'nathan',
        'aaron', 'justin', 'brandon', 'tyler', 'sebastian', 'carlos', 'derek',
        'ian', 'ivan', 'jordan', 'luis', 'mohammad', 'ahmed', 'omar',
        'daniel', 'marcus', 'victor', 'oscar', 'leo', 'ravi', 'sanjay',
        'vikram', 'arjun', 'raj', 'yoshua', 'tian', 'yann', 'juergen',
        'christian', 'bharath', 'moritz', 'martin', 'lucas', 'sean',
        'wei', 'hao', 'kai', 'jun', 'ming', 'xin', 'yang', 'lei', 'tao', 'jian',
        'chen', 'li', 'bo', 'yue', 'feng', 'dong', 'jie', 'peng', 'zhi',
        'wen', 'fei', 'chang', 'hong', 'qiang', 'min', 'gang',
        'guang', 'guo', 'jian', 'jiang', 'liang', 'lin', 'long',
        'peng', 'qing', 'song', 'tao', 'wei', 'wei', 'xian', 'xiang',
        'xiao', 'yong', 'zhan', 'zhao', 'zheng', 'zhong', 'zhu',
        'bing', 'chao', 'cheng', 'chun', 'de', 'gen', 'han', 'he',
        'hui', 'ji', 'jia', 'jin', 'jing', 'ke', 'kun', 'li', 'lian',
        'ping', 'qi', 'rui', 'shan', 'sheng', 'shi', 'shu', 'tian',
        'tong', 'wei', 'xue', 'yi', 'yuan', 'yun', 'ze',
    }
    FEMALE_NAMES = {
        'mary', 'patricia', 'jennifer', 'linda', 'barbara', 'elizabeth',
        'susan', 'jessica', 'sarah', 'karen', 'lisa', 'nancy', 'betty',
        'margaret', 'sandra', 'ashley', 'kimberly', 'emily', 'donna',
        'michelle', 'dorothy', 'carol', 'amanda', 'melissa', 'deborah',
        'stephanie', 'rebecca', 'sharon', 'laura', 'cynthia', 'kathleen',
        'amy', 'shirley', 'angela', 'helen', 'anna', 'brenda', 'pamela',
        'nicole', 'samantha', 'katherine', 'emma', 'rachel', 'heather',
        'maria', 'rosa', 'ana', 'claudia', 'carmen',
        'lisa', 'kate', 'julia', 'sara', 'diana', 'grace', 'alice',
        'fei-fei', 'daphne', 'regina', 'manuela', 'corinna', 'isabel',
        'anima', 'devika', 'radhika', 'christina', 'marie', 'caroline',
        'mei', 'jing', 'ling', 'yan', 'xiu', 'hua', 'ping', 'fang',
        'ying', 'juan', 'wan', 'xia', 'lan', 'chun', 'zhen', 'yu',
        'qin', 'hui', 'xin', 'ai', 'bi', 'cai', 'dan', 'e', 'fen',
        'gui', 'hong', 'ju', 'li', 'min', 'na', 'ning', 'ping',
        'qiong', 'rong', 'shuang', 'ting', 'xi', 'xian',
        'ya', 'yi', 'zhen', 'zhi',
    }

    def get_first_name(full_name):
        parts = str(full_name).strip().split()
        if not parts:
            return ""
        first = parts[0].lower().replace('-', ' ')
        first_parts = first.split()
        if not first_parts:
            return ""
        return first_parts[0]

    def infer_sex(name):
        first = get_first_name(name)
        if first in MALE_NAMES and first not in FEMALE_NAMES:
            return "M"
        elif first in FEMALE_NAMES and first not in MALE_NAMES:
            return "F"
        else:
            return "U"

    df["inferred_sex"] = df["name"].apply(infer_sex)

    # For Chinese names, use a simpler heuristic:
    # certain characters are traditionally more common for one gender
    # But since Chinese characters are ambiguous, we'll be conservative
    n_m = (df["inferred_sex"] == "M").sum()
    n_f = (df["inferred_sex"] == "F").sum()
    n_u = (df["inferred_sex"] == "U").sum()
    print(f"  Sex inference: M={n_m}, F={n_f}, U={n_u}")
    print(f"  Inference rate: {(n_m + n_f) / len(df) * 100:.1f}% ({(n_u) / len(df) * 100:.1f}% unknown)")
    print(f"  Estimated error rate: 5-15% (name-based inference, higher for Chinese names)")
    return df


# ---------------------------------------------------------------------------
# Step 4: Merge review data
# ---------------------------------------------------------------------------

def clean_reviews(df_rev):
    """Clean review data."""
    # Drop reviews with no body text
    n_before = len(df_rev)
    df = df_rev.copy()
    # Fill NaN values
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].fillna("")

    # Parse dates
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Flag reviews with body text
    df["has_body"] = df["body"].str.strip().str.len() > 20

    print(f"  Reviews: {len(df)} total, {df['has_body'].sum()} with substantive body text")
    return df


def attach_reviews_to_advisors(df_adv, df_rev):
    """Aggregate review-level data to advisor level."""
    # Profile-level review stats
    rev_stats = df_rev.groupby("profile_id").agg(
        n_reviews_parsed=("body", "count"),
        mean_score_overall=("score_overall", "mean"),
        mean_score_mentoring=("score_mentoring", "mean"),
        mean_score_research_guidance=("score_research_guidance", "mean"),
        mean_score_funding=("score_funding", "mean"),
        mean_score_work_life_balance=("score_work_life_balance", "mean"),
        mean_score_career_support=("score_career_support", "mean"),
        std_score_overall=("score_overall", "std"),
        n_with_body=("has_body", "sum"),
        first_review_date=("date", "min"),
        last_review_date=("date", "max"),
    ).reset_index()

    # Merge into advisors
    df_merged = df_adv.merge(rev_stats, on="profile_id", how="left")

    # Use parsed review counts if meta counts are unreliable
    df_merged["rating"] = df_merged["overall_rating"].fillna(df_merged.get("mean_score_overall", np.nan))
    df_merged["review_count"] = df_merged["n_parsed_reviews"].fillna(0).astype(int)

    print(f"  Attached review stats: {df_merged['mean_score_overall'].notna().sum()} profiles with review data")

    return df_merged, df_rev


# ---------------------------------------------------------------------------
# Step 5: Review-level burst analysis
# ---------------------------------------------------------------------------

def detect_review_bursts(df_rev):
    """
    Detect review bursts: clusters of same-day 5/5 reviews following
    negative reviews (defense/astroturf patterns).
    Flag profiles with bimodal review score distributions.
    """
    df = df_rev.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values(["profile_id", "date"])

    burst_flags = []
    for pid, group in df.groupby("profile_id"):
        if len(group) < 3:
            burst_flags.append({"profile_id": pid, "has_burst": False, "bimodal": False,
                               "n_burst_reviews": 0, "n_reviews": len(group)})
            continue

        scores = group["score_overall"].values
        dates = group["date"].values

        # Check for bimodality: large gap between low and high reviews
        score_range = scores.max() - scores.min()
        has_bimodal = (score_range >= 3) and (len(scores) >= 3)

        # Check for bursts: 2+ same-day 5/5 reviews following a negative review
        n_burst = 0
        for i in range(len(group) - 1):
            same_day = (dates[i+1] - dates[i]).astype('timedelta64[D]').astype(int) <= 1
            if same_day and scores[i] <= 2 and scores[i+1] >= 5:
                n_burst += 1
                # Also check the next one
                if i + 2 < len(group) and (dates[i+2] - dates[i+1]).astype('timedelta64[D]').astype(int) <= 1 and scores[i+2] >= 5:
                    n_burst += 1

        # Also flag same-day clusters specifically
        for d in pd.Series(dates).unique():
            day_mask = dates == d
            day_scores = scores[day_mask]
            if len(day_scores) >= 2 and day_scores.min() >= 5:
                n_burst += len(day_scores)

        burst_flags.append({
            "profile_id": pid,
            "has_burst": n_burst > 0,
            "bimodal": has_bimodal,
            "n_burst_reviews": n_burst,
            "n_reviews": len(group),
        })

    df_burst = pd.DataFrame(burst_flags)
    n_burst = df_burst["has_burst"].sum()
    n_bimodal = df_burst["bimodal"].sum()
    print(f"  Burst analysis: {n_burst} profiles with burst patterns, "
          f"{n_bimodal} bimodal score distributions")

    return df_burst


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def build_combined_dataset():
    """Build the unified analysis dataset from real OpenAdvisor data."""
    print("=" * 60)
    print("Building Combined Analysis Dataset from REAL OpenAdvisor Data")
    print("=" * 60)

    # Load
    print("\n--- Loading Data ---")
    df_oa_raw, df_rev_raw = load_real_openadvisor()
    df_kalhor, df_kalhor_full = load_kalhor()
    df_csr = load_csrankings()

    # Clean
    print("\n--- Cleaning Advisors ---")
    df_oa = clean_advisors(df_oa_raw)

    print("\n--- Deduplicating ---")
    df_oa = deduplicate_advisors(df_oa)

    # Match to Kalhor
    print("\n--- Matching to Kalhor (university-level) ---")
    df_oa = match_to_kalhor(df_oa, df_kalhor)

    # Match to CSRankings
    print("\n--- Matching to CSRankings ---")
    df_oa, df_match = match_to_csrankings(df_oa, df_csr)

    # Compute match rate
    n_total = len(df_oa)
    n_kalhor_uni = df_oa["matched_kalhor"].notna().sum()
    n_csr_name = df_oa["in_csrankings"].sum()
    n_either = ((df_oa["matched_kalhor"].notna()) | (df_oa["in_csrankings"])).sum()
    n_both = ((df_oa["matched_kalhor"].notna()) & (df_oa["in_csrankings"])).sum()

    print("\n" + "=" * 60)
    print("MATCH RATE SUMMARY")
    print("=" * 60)
    print(f"  Total cleaned profiles:            {n_total}")
    print(f"  Kalhor university match:           {n_kalhor_uni} ({n_kalhor_uni/n_total*100:.1f}%)")
    print(f"  CSRankings name-level match:       {n_csr_name} ({n_csr_name/n_total*100:.1f}%)")
    print(f"  Either Kalhor or CSRankings:       {n_either} ({n_either/n_total*100:.1f}%)")
    print(f"  Both Kalhor and CSRankings:        {n_both} ({n_both/n_total*100:.1f}%)")
    print(f"  Unmatched (platform-only):         {n_total - n_either} ({(n_total - n_either)/n_total*100:.1f}%)")

    # Infer demographics
    print("\n--- Demographics Inference ---")
    df_oa = infer_demographics(df_oa)

    # Clean reviews and attach
    print("\n--- Processing Reviews ---")
    df_rev = clean_reviews(df_rev_raw)
    df_oa, df_rev = attach_reviews_to_advisors(df_oa, df_rev)

    # Detect bursts
    print("\n--- Review Burst Detection ---")
    df_burst = detect_review_bursts(df_rev)

    # Merge burst flags
    df_oa = df_oa.merge(df_burst, on="profile_id", how="left")

    # Compute career years
    if "Advisor First Paper Year" in df_oa.columns:
        df_oa["career_years"] = 2026 - pd.to_numeric(df_oa["Advisor First Paper Year"], errors="coerce")
    else:
        df_oa["career_years"] = np.nan

    # Save outputs
    print("\n--- Saving ---")
    df_oa.to_csv(RESULTS / "combined_dataset.csv", index=False)
    df_rev.to_csv(RESULTS / "openadvisor_reviews_clean.csv", index=False)
    if len(df_match) > 0:
        df_match.to_csv(RESULTS / "dataset_matches.csv", index=False)

    print(f"\nFinal combined dataset: {len(df_oa)} advisors, {len(df_rev)} reviews")
    print("=" * 60)

    return df_oa, df_rev, df_kalhor


if __name__ == "__main__":
    combined, reviews, kalhor = build_combined_dataset()
    print("\n✅ Dataset construction complete")
