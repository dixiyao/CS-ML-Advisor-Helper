# CS-ML-Advisor-Helper

**An evidence-based helper for choosing a CS/ML PhD advisor**, built on the first large-scale analysis of real advisor reviews from the OpenAdvisor platform: **11,311 advisor profiles across 490 universities and 12,344 bilingual (Chinese/English) reviews**, integrated with CSRankings faculty metadata and professional metrics from Kalhor et al. (2023).

- 📄 **Paper (PDF):** [Portraits of Graduate Advising: Advisor Rating Correlates and an Evidence-Based Rubric for PhD Applicants](https://github.com/dixiyao/dixiyao.github.io/blob/master/assests/papers/portraits-of-graduate-advising.pdf) ([source in this repo](paper/main.pdf))
- 🧭 **Interactive Advisor Helper (project page):** https://dixiyao.github.io/csmladvisor/
- ✍️ **Blog post:** [How to Pick a PhD Advisor, According to 12,344 Reviews](https://dixiyao.github.io/blog_posts/csmladvisor.md)

## Why this exists

Choosing a PhD advisor is one of the highest-stakes decisions in a research career, yet applicants rely mostly on informal signals and anonymous review platforms whose data is self-selected and unverified. This project asks what those reviews can — and cannot — tell you, and turns the answer into a practical questionnaire tool.

## Key findings

1. **Ratings are strongly bimodal.** Anonymous platforms attract extreme experiences: 32.7% of profiles are rated 1 star and 20.8% are rated 5 (mean 2.74). A single number is close to uninformative — read the review text.
2. **Professional metrics don't predict ratings.** Within the subset matched to professional data (h-index, citations, career stage), structural factors explain essentially zero rating variance (R² ≈ 0.000). Fame is not mentorship.
3. **Western NLP tooling fails on this data.** Name-based sex inference classifies only 1.4% of (mostly Chinese) names, and keyword-based theme classification over-identifies themes in Chinese text by ~35× compared with LLM (DeepSeek) classification.
4. **What students actually complain about is behavioral.** Negative reviews concentrate in recurring behavioral themes, from which we construct a **10-dimension, behavior-only advisor-selection rubric** (no demographic factors).

## The rubric

| Dimension | Key question for applicants | Weight |
|---|---|---|
| Meeting Availability | How often does the advisor meet with students? Typical duration? | 0.20 |
| Respect & Communication | How do current students describe the communication style? | 0.18 |
| Funding Support | What is the funding situation? Guaranteed RA/TA semesters? | 0.15 |
| Work Pressure | What are work expectations? Attrition rate in the lab? | 0.12 |
| Career Development | Where do alumni go? Does the advisor support internships? | 0.10 |
| Research Direction | How are projects assigned? Student autonomy in direction? | 0.10 |
| Lab Culture | Collaborative or competitive? How do lab members interact? | 0.07 |
| Graduation Timeline | Average time to degree? Students who left without completing? | 0.05 |
| Authorship Credit | What are authorship norms? How are contributions credited? | 0.02 |
| Immigration/Visa | How does the advisor support international students' visa needs? | 0.01 |

Weights are qualitative starting points (see paper §5 for caveats). The [interactive tool](https://dixiyao.github.io/csmladvisor/) walks you through these dimensions with multiple-choice and numeric questions, gives a preliminary read, and generates a structured prompt you can paste into any LLM for a deeper analysis of your specific situation.

## Repository layout

```
├── src/                      # Analysis pipeline
│   ├── run_pipeline.py       #   Master script: dataset → H1/H2 → H3 + rubric
│   ├── build_dataset.py      #   Clean, deduplicate, and match profiles
│   ├── analysis_h1h2.py      #   H1 professional correlates, H2 bias audit
│   ├── analysis_h3_rubric.py #   Text analysis, LLM validation, rubric synthesis
│   └── scrape_openadvisor_*.py  # Scrapers
├── datasets/                 # Dataset docs + scraper (raw data not committed; see datasets/README.md)
├── paper/                    # LaTeX source, figures, and compiled PDF
└── pyproject.toml            # Python >= 3.10 dependencies
```

## Reproducing the analysis

```bash
# with uv (recommended)
uv sync
uv run python src/run_pipeline.py
```

Raw review data is not redistributed (see Ethics below); `datasets/README.md` documents each source and how to obtain it, and `datasets/scrape_openadvisor.py` rebuilds the OpenAdvisor corpus.

## Ethics

No named individuals appear in the paper, figures, or code output; analysis is aggregate with small cells (n < 5) suppressed; reviews are treated as subjective reports, never ground truth about any person; the rubric uses only behavioral and structural factors. The tool is meant to help you *investigate* advisors — by talking to current and former students — not to rank them.

## Citation

```bibtex
@misc{yao2026portraits,
  title  = {Portraits of Graduate Advising: Advisor Rating Correlates and an
            Evidence-Based Rubric for PhD Applicants},
  author = {Dixi Yao},
  year   = {2026},
  url    = {https://dixiyao.github.io/csmladvisor/},
}
```
