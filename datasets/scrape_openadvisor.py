#!/usr/bin/env python3
"""
Scraper for OpenAdvisor.net — collects advisor profiles, ratings, and reviews.

Usage:
    .venv/bin/python3 datasets/scrape_openadvisor.py

Output:
    datasets/openadvisor_advisors.jsonl — Advisor-level metadata + ratings
    datasets/openadvisor_reviews.jsonl — Individual review entries
"""

import requests
import json
import time
import re
from pathlib import Path
from bs4 import BeautifulSoup

BASE_URL = "https://openadvisor.net"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}
OUTPUT_DIR = Path(__file__).parent
DELAY = 1.5  # seconds between requests to be polite


def get_advisor_ids_from_main():
    """Scrape the main page to find all advisor profile IDs."""
    advisor_ids = []
    print(f"Fetching: {BASE_URL}/")
    try:
        resp = requests.get(f"{BASE_URL}/", headers=HEADERS, timeout=30)
        if resp.status_code != 200:
            print(f"  HTTP {resp.status_code}")
            return advisor_ids
        soup = BeautifulSoup(resp.text, "lxml")
        links = soup.find_all("a", href=re.compile(r"/profile\?id=~"))
        seen = set()
        for link in links:
            href = link.get("href", "")
            match = re.search(r"id=~(.+)", href)
            if match:
                pid = match.group(1)
                if pid not in seen:
                    seen.add(pid)
                    advisor_ids.append(pid)
        print(f"  Found {len(advisor_ids)} unique profile IDs")
    except Exception as e:
        print(f"  Error: {e}")
    return advisor_ids


def scrape_profile(profile_id):
    """Scrape a single advisor profile page."""
    url = f"{BASE_URL}/profile?id=~{profile_id}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=30)
        if resp.status_code != 200:
            return None
        soup = BeautifulSoup(resp.text, "lxml")

        # Find the main content area
        name = ""
        university = ""

        # Try to find the advisor name
        for tag in soup.find_all(["h1", "h2", "h3"]):
            text = tag.get_text(strip=True)
            if text and len(text) > 2 and not text.startswith("<"):
                name = text
                break

        # Find university link
        uni_link = soup.find("a", href=re.compile(r"/group\?id="))
        if uni_link:
            university = uni_link.get_text(strip=True)

        # Find rating
        rating_text = ""
        rating_match = re.search(r"(\d+\.?\d*)\s*/\s*5", soup.get_text())
        if rating_match:
            rating_text = rating_match.group(0)

        # Extract all text blocks that look like reviews
        reviews = []

        # Look for review-like divs or paragraphs
        for elem in soup.find_all(["div", "p", "section", "article"]):
            text = elem.get_text(separator=" ", strip=True)
            # Filter: reviews are typically 20+ chars and not navigation/boilerplate
            skip_phrases = ["OpenAdvisor", "Privacy", "Terms", "Contact",
                          "JavaScript", "Sign in", "Cookie", "All Advisors"]
            if len(text) > 30 and not any(s in text for s in skip_phrases):
                reviews.append(text[:2000])  # cap length

        return {
            "profile_id": profile_id,
            "name": name,
            "university": university,
            "rating": rating_text,
            "review_count": len(reviews),
            "reviews": reviews,
            "url": url,
        }
    except Exception as e:
        print(f"  Error on {profile_id}: {e}")
        return None


def main():
    print("=" * 60)
    print("OpenAdvisor Scraper")
    print("=" * 60)

    advisor_ids = get_advisor_ids_from_main()
    if not advisor_ids:
        print("No advisor IDs found. Exiting.")
        return
    print(f"\nCollected {len(advisor_ids)} advisor profiles to scrape")

    advisors_file = OUTPUT_DIR / "openadvisor_advisors.jsonl"
    reviews_file = OUTPUT_DIR / "openadvisor_reviews.jsonl"

    count = 0
    with open(advisors_file, "w") as af, open(reviews_file, "w") as rf:
        for i, pid in enumerate(advisor_ids):
            if (i + 1) % 50 == 0:
                print(f"  [{i+1}/{len(advisor_ids)}] ...")
            profile = scrape_profile(pid)
            if profile:
                count += 1
                # Advisor-level
                advisor_record = {k: v for k, v in profile.items() if k != "reviews"}
                af.write(json.dumps(advisor_record, ensure_ascii=False) + "\n")
                # Individual reviews
                for review_text in profile["reviews"]:
                    review_record = {
                        "profile_id": pid,
                        "advisor_name": profile["name"],
                        "university": profile["university"],
                        "review_text": review_text,
                    }
                    rf.write(json.dumps(review_record, ensure_ascii=False) + "\n")
            time.sleep(DELAY)

    print(f"\nScraped {count}/{len(advisor_ids)} profiles")
    print(f"Output: {advisors_file}")
    print(f"Output: {reviews_file}")


if __name__ == "__main__":
    main()
