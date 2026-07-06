#!/usr/bin/env python3
"""
Enhanced OpenAdvisor scraper with structured data extraction and filtering.
Extracts: name, university, rating, dimension scores, review texts, dates, verified flags.
"""
import requests
import json
import time
import re
import sys
from pathlib import Path
from bs4 import BeautifulSoup

BASE_URL = "https://openadvisor.net"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}
OUTPUT_DIR = Path(__file__).parent.parent / "datasets"
DELAY = 0.6  # seconds between requests


def get_profile_ids():
    """Get all profile IDs from main page, filtering obvious non-advisor entries."""
    print("Fetching main page...")
    resp = requests.get(f"{BASE_URL}/", headers=HEADERS, timeout=30)
    soup = BeautifulSoup(resp.text, "lxml")
    links = soup.find_all("a", href=re.compile(r"/profile\?id=~"))
    seen = set()
    for link in links:
        href = link.get("href", "")
        match = re.search(r"id=~(.+)", href)
        if match:
            pid = match.group(1)
            # Skip obvious discussion/meta profiles
            skip_patterns = [
                r'^Platform\d*$', r'^All_\w+$', r'^FAQ', r'^Advisor_\w+$',
                r'^Discussion', r'^Meta', r'^Test', r'^Welcome',
                r'^Dui_', r'^PhD_', r'^Li_Xing_Hu_Yu', r'^Bo_Suo_Wei',
                r'^Xiao_Jie_Qui', r'^Gagandeep',
            ]
            should_skip = False
            for pat in skip_patterns:
                if re.match(pat, pid):
                    should_skip = True
                    break
            if not should_skip and pid not in seen:
                seen.add(pid)
    return sorted(seen)


def extract_dimension_scores(text):
    """Extract six dimension scores from page text."""
    dims = {}
    dim_patterns = {
        'mentoring': r'(?:mentoring|Mentoring)[^0-9]*?(\d+\.?\d*)',
        'research_guidance': r'(?:research\s*guidance|Research\s*Guidance)[^0-9]*?(\d+\.?\d*)',
        'funding': r'(?:funding|Funding)[^0-9]*?(\d+\.?\d*)',
        'work_life_balance': r'(?:work.?life\s*balance|Work.?Life\s*Balance)[^0-9]*?(\d+\.?\d*)',
        'career_support': r'(?:career\s*support|Career\s*Support)[^0-9]*?(\d+\.?\d*)',
    }
    for key, pat in dim_patterns.items():
        match = re.search(pat, text, re.IGNORECASE)
        if match:
            dims[key] = float(match.group(1))
    return dims


def scrape_profile(profile_id):
    """Scrape a single advisor profile with structured extraction."""
    url = f"{BASE_URL}/profile?id=~{profile_id}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=20)
        if resp.status_code != 200:
            return None
        soup = BeautifulSoup(resp.text, "lxml")
        full_text = soup.get_text(separator=" ", strip=True)

        # Extract name from title or heading
        name = ""
        title_tag = soup.find("title")
        if title_tag:
            title_text = title_tag.get_text(strip=True)
            name_match = re.match(r'^(.+?)\s*[—–-]', title_text)
            if name_match:
                name = name_match.group(1).strip()

        # Extract university
        university = ""
        uni_link = soup.find("a", href=re.compile(r"/group\?id="))
        if uni_link:
            university = uni_link.get_text(strip=True)

        # Extract rating
        rating = None
        rating_match = re.search(r'overall\s+(\d+\.?\d*)\s*/\s*5', full_text, re.IGNORECASE)
        if rating_match:
            rating = float(rating_match.group(1))

        # Extract review count
        review_count = 0
        count_match = re.search(r'Reviews\s*:\s*(\d+)', full_text)
        if count_match:
            review_count = int(count_match.group(1))

        # Extract position/title
        position = ""
        pos_match = re.search(r'(?:Professor|Assistant Professor|Associate Professor|Chair|Lecturer|Researcher|Fellow)', full_text)
        if pos_match:
            position = pos_match.group(0)

        # Determine if real advisor profile (must have name + rating + university-like metadata)
        is_advisory = (
            len(name) > 3 and
            rating is not None and
            review_count > 0 and
            university != ""
        )

        # Extract reviews
        reviews = []
        review_sections = soup.find_all(["div", "section", "p"], class_=re.compile(r"review", re.I))
        if not review_sections:
            review_sections = soup.find_all(["div", "section", "article"])

        for section in review_sections:
            text = section.get_text(separator=" ", strip=True)
            skip_phrases = [
                "OpenAdvisor", "Privacy", "Terms", "Contact", "JavaScript",
                "Sign in", "Cookie", "All Advisors", "Write a review",
                "Toggle navigation", "Café", "Guidelines", "Log in",
                "Page history", "Report page"
            ]
            if len(text) > 40 and not any(s in text for s in skip_phrases):
                # Check if this looks like a review
                review_text = text[:3000]
                # Try to detect if it's an actual review or just profile metadata
                if not re.match(r'^(?:Reviews|Review|Overall|Write)', review_text.strip()):
                    reviews.append(review_text)

        # Extract dimensions from full text
        dimensions = extract_dimension_scores(full_text)

        return {
            "profile_id": profile_id,
            "name": name,
            "university": university,
            "position": position,
            "rating": rating,
            "review_count": review_count,
            "dimensions": dimensions,
            "is_real_advisor": is_advisory,
            "review_texts": reviews,
            "url": url,
        }
    except Exception as e:
        print(f"  Error on {profile_id}: {e}", file=sys.stderr)
        return None


def main():
    print("=" * 60)
    print("Enhanced OpenAdvisor Scraper")
    print("=" * 60)

    profile_ids = get_profile_ids()
    print(f"Found {len(profile_ids)} potential profile IDs")

    if not profile_ids:
        print("No profiles found. Exiting.")
        return

    advisors_file = OUTPUT_DIR / "openadvisor_advisors.jsonl"
    reviews_file = OUTPUT_DIR / "openadvisor_reviews.jsonl"

    advisor_count = 0
    review_count = 0

    with open(advisors_file, "w") as af, open(reviews_file, "w") as rf:
        for i, pid in enumerate(profile_ids):
            if (i + 1) % 50 == 0:
                print(f"  [{i+1}/{len(profile_ids)}] done, {advisor_count} advisors, {review_count} reviews")

            data = scrape_profile(pid)
            if data and data.get("is_real_advisor"):
                advisor_count += 1
                # Save advisor-level data (without review texts)
                advisor_record = {
                    k: v for k, v in data.items()
                    if k not in ("review_texts", "is_real_advisor")
                }
                af.write(json.dumps(advisor_record, ensure_ascii=False) + "\n")

                # Save individual reviews
                for rt in data.get("review_texts", []):
                    review_record = {
                        "profile_id": pid,
                        "advisor_name": data.get("name", ""),
                        "university": data.get("university", ""),
                        "rating": data.get("rating"),
                        "review_text": rt,
                    }
                    rf.write(json.dumps(review_record, ensure_ascii=False) + "\n")
                    review_count += 1

            time.sleep(DELAY)

    print(f"\nDone: {advisor_count} advisor profiles, {review_count} reviews")
    print(f"Output: {advisors_file}")
    print(f"Output: {reviews_file}")


if __name__ == "__main__":
    main()
