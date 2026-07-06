#!/usr/bin/env python3
"""Scrape OpenAdvisor (openadvisor.net) advisor profiles + structured reviews.

Verified against live page structure 2026-07-05:
- Profile meta og:description: "Overall {rating}/5 across {n} reviews. Anonymous
  reviews of {Name} at {University}..."
- Review blocks contain six structured 1-5 dimensions: Overall, Mentoring,
  Research Guidance, Funding, Work-Life Balance, Career Support
- Moderator-hidden reviews appear as "Hidden by moderator" (no text/scores)

Respectful crawling: ~0.8s delay, custom UA, retry/backoff on 429/5xx.
Outputs (datasets/openadvisor_real/): advisors.csv, reviews.csv, raw_html/ cache.
"""
import csv, json, re, sys, time
from pathlib import Path
from urllib.parse import unquote

import requests
from bs4 import BeautifulSoup

BASE = "https://openadvisor.net"
OUT = Path(__file__).resolve().parent.parent / "datasets" / "openadvisor_real"
RAW = OUT / "raw_html"
UA = {"User-Agent": "NeuriCo-academic-research/1.0 (aggregate statistical study of advising climate; contact: dixi@uchicago.edu)"}
DELAY = 0.5
DIMS = ["Overall", "Mentoring", "Research Guidance", "Funding", "Work-Life Balance", "Career Support"]


def get(url, tries=4):
    for i in range(tries):
        try:
            r = requests.get(url, headers=UA, timeout=30)
            if r.status_code == 200:
                time.sleep(DELAY)
                return r.text
            if r.status_code in (429, 500, 502, 503):
                time.sleep(5 * (i + 1))
                continue
            return None  # 404 etc.
        except requests.RequestException:
            time.sleep(3 * (i + 1))
    return None


def discover_profiles():
    """Enumerate university groups from /venues, then profile ids per group."""
    seen_groups, profiles = set(), set()
    for seed in ["/venues", "/"]:
        html = get(BASE + seed) or ""
        seen_groups |= set(re.findall(r'group\?id=([^"&\'\s]+)', html))
        profiles |= set(re.findall(r'profile\?id=(~[A-Za-z0-9_]+)', html))
    print(f"[discover] {len(seen_groups)} groups from seeds", flush=True)
    for g in sorted(seen_groups):
        html = get(f"{BASE}/group?id={g}")
        if not html:
            continue
        found = set(re.findall(r'profile\?id=(~[A-Za-z0-9_]+)', html))
        profiles |= found
        print(f"[group] {unquote(g)[:60]:60s} +{len(found)} (total {len(profiles)})", flush=True)
    return sorted(profiles)


META_RE = re.compile(r"Overall ([\d.]+)/5 across (\d+) reviews?\. Anonymous reviews of (.+?) at (.+?)\.")


def parse_profile(pid, html):
    soup = BeautifulSoup(html, "html.parser")
    desc = ""
    tag = soup.find("meta", attrs={"property": "og:description"}) or soup.find("meta", attrs={"name": "description"})
    if tag:
        desc = tag.get("content", "")
    m = META_RE.search(desc)
    advisor = {
        "profile_id": pid,
        "name": None, "university": None,
        "overall_rating": None, "n_reviews_meta": None,
        "n_hidden": 0, "n_parsed_reviews": 0,
    }
    if m:
        advisor.update(overall_rating=float(m.group(1)), n_reviews_meta=int(m.group(2)),
                       name=m.group(3).strip(), university=m.group(4).strip())
    else:
        # meta/discussion pseudo-profile or empty profile -> keep name from og:title for filtering
        t = soup.find("meta", attrs={"property": "og:title"})
        advisor["name"] = t.get("content", "").strip() if t else None

    text = soup.get_text("\n")
    advisor["n_hidden"] = len(re.findall(r"Hidden by moderator", text))

    # each review/comment block ends with an "Add: Comment / Rebuttal" widget;
    # split there, keep chunks that carry a structured Overall score
    reviews = []
    blocks = re.split(r"\nAdd:\s*", text)
    for b in blocks:
        am = re.search(r"\bby\s*\n?\s*([A-Za-z][\w-]{2,40})", b)
        if not am:
            continue
        scores = {}
        for d in DIMS:
            sm = re.search(rf"{re.escape(d)}:\s*\n?\s*(\d)\s*:", b)
            if sm:
                scores[d] = int(sm.group(1))
        if "Overall" not in scores:
            continue  # comment blocks, not reviews
        dm = re.search(r"(\d{4}-\d{2}-\d{2})", b)
        body = re.search(r"Review Body:\s*\n?(.{0,4000}?)(?:\nOverall:|\Z)", b, re.S)
        pros = re.search(r"Pros:\s*\n?(.{0,2000}?)(?:\nCons:|\nReview Body:|\Z)", b, re.S)
        cons = re.search(r"Cons:\s*\n?(.{0,2000}?)(?:\nReview Body:|\Z)", b, re.S)
        rtype = re.search(r"(PhD student|Postdoc|Master|Undergrad|Intern|Other) Review", b)
        reviews.append({
            "profile_id": pid, "reviewer": am.group(1),
            "date": dm.group(1) if dm else None,
            "reviewer_type": rtype.group(1) if rtype else None,
            **{f"score_{d.lower().replace(' ', '_').replace('-', '_')}": scores.get(d) for d in DIMS},
            "pros": (pros.group(1).strip() or None) if pros else None,
            "cons": (cons.group(1).strip() or None) if cons else None,
            "body": (body.group(1).strip() or None) if body else None,
        })
    advisor["n_parsed_reviews"] = len(reviews)
    return advisor, reviews


def fetch_one(pid):
    cache = RAW / f"{pid.strip('~')}.html"
    if cache.exists():
        return pid, cache.read_text()
    html = get(f"{BASE}/profile?id={pid}")
    if html:
        cache.write_text(html)
    return pid, html


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(exist_ok=True)
    pid_cache = OUT / "profile_ids.json"
    if pid_cache.exists():
        pids = json.load(open(pid_cache))
        print(f"[main] loaded {len(pids)} profile ids from cache", flush=True)
    else:
        pids = discover_profiles()
        json.dump(pids, open(pid_cache, "w"))
    print(f"[main] {len(pids)} profiles to fetch", flush=True)
    advisors, all_reviews = [], []
    from concurrent.futures import ThreadPoolExecutor
    done = 0
    with ThreadPoolExecutor(max_workers=3) as ex:
        for pid, html in ex.map(fetch_one, pids):
            done += 1
            if not html:
                continue
            a, revs = parse_profile(pid, html)
            advisors.append(a)
            all_reviews.extend(revs)
            if done % 100 == 0:
                print(f"[main] {done}/{len(pids)} profiles, {len(all_reviews)} reviews", flush=True)

    with open(OUT / "advisors.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(advisors[0].keys()))
        w.writeheader(); w.writerows(advisors)
    if all_reviews:
        with open(OUT / "reviews.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_reviews[0].keys()))
            w.writeheader(); w.writerows(all_reviews)
    json.dump({"n_profiles": len(advisors), "n_reviews": len(all_reviews),
               "n_rated": sum(1 for a in advisors if a["overall_rating"] is not None),
               "n_hidden_total": sum(a["n_hidden"] for a in advisors)},
              open(OUT / "scrape_stats.json", "w"), indent=2)
    print(f"[done] advisors={len(advisors)} rated={sum(1 for a in advisors if a['overall_rating'] is not None)} reviews={len(all_reviews)}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        pid = "~Chenyu_You1"
        html = get(f"{BASE}/profile?id={pid}")
        a, revs = parse_profile(pid, html)
        print(json.dumps(a, indent=2, ensure_ascii=False))
        for r in revs:
            print({k: (v[:60] + "…" if isinstance(v, str) and len(v) > 60 else v) for k, v in r.items() if v is not None})
    else:
        main()
