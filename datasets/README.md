# Downloaded Datasets

This directory contains datasets for the research project. Large data files are NOT committed to git due to size. Follow the download instructions below.

---

## Dataset 1: Advisor-Student-Data (CS Graduate Advising)

**File**: `advisorStudent.csv`

### Overview
- **Source**: [GitHub: kalhorghazal/Advisor-Student-Data](https://github.com/kalhorghazal/Advisor-Student-Data)
- **Size**: 13,936 rows, ~2.1 MB
- **Format**: CSV
- **Research**: Graduate admissions bias in CS
- **Citation**: Kalhor, G., Zeraati, T. & Bahrak, B. (2023). EPJ Data Sci. 12, 44.

### Columns
| Column | Description |
|--------|-------------|
| University | University name (top 25 NA CS programs) |
| Advisor ID | Anonymized advisor identifier |
| Advisor Academic Rank | Professor / Associate Professor / Assistant Professor |
| Advisor Gender | Male / Female |
| Advisor Home Country | Country of origin |
| Advisor Standard Field | CS research area (e.g., "Machine learning") |
| Advisor Previous Universities | Education history |
| Advisor Citation Count | Total citations |
| Advisor h-index | h-index |
| Advisor Publication Count | Total publications |
| Advisor First Paper Year | Year of first publication |
| Student ID | Anonymized student identifier |
| Student Degree | PhD / Masters |
| Student Start Year | Year started |
| Student Gender | Male / Female |
| Student Home Country | Country of origin |
| Student Previous Universities | Prior education |

### Loading
```python
import pandas as pd
df = pd.read_csv("datasets/advisorStudent.csv")
```

---

## Dataset 2: CSRankings Faculty Directory

**Files**: `csrankings-a.csv` through `csrankings-z.csv` (26 files)

### Overview
- **Source**: [GitHub: emeryberger/CSrankings](https://github.com/emeryberger/CSrankings)
- **Size**: 32,262 faculty entries total
- **Format**: CSV (one file per letter of last name)
- **Purpose**: Mapping CS faculty to institutions with Google Scholar IDs

### Columns
| Column | Description |
|--------|-------------|
| name | Faculty full name |
| affiliation | University/department |
| homepage | Personal/academic website |
| scholarid | Google Scholar ID |
| orcid | ORCID identifier |

### Additional Files
- `countries.csv`: Country mapping data
- `acm-fellows.csv`: List of ACM Fellows

### Loading
```python
import pandas as pd
import glob
# Load all CSRankings files
files = glob.glob("datasets/csrankings-*.csv")
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
```

---

## Dataset 3: OpenAdvisor Advisor Reviews

### Overview
- **Source**: [openadvisor.net](https://openadvisor.net/) (anonymous graduate advisor review platform)
- **Size**: ~400+ advisor profiles (est.)
- **Format**: JSONL (JSON Lines)
- **Collection Method**: Web scraping (see `scrape_openadvisor.py`)

### Download Instructions

**Primary method — run the scraper:**
```bash
cd /path/to/workspace
.venv/bin/python3 datasets/scrape_openadvisor.py
```

This will generate:
- `datasets/openadvisor_advisors.jsonl` — Advisor metadata + aggregate ratings
- `datasets/openadvisor_reviews.jsonl` — Individual review text entries

**Expected output format (advisors.jsonl):**
```json
{
  "profile_id": "Arman_Cohan1",
  "name": "Arman Cohan",
  "university": "Yale University",
  "rating": "4.2/5",
  "review_count": 14,
  "url": "https://openadvisor.net/profile?id=~Arman_Cohan1"
}
```

**Expected output format (reviews.jsonl):**
```json
{
  "profile_id": "Arman_Cohan1",
  "advisor_name": "Arman Cohan",
  "university": "Yale University",
  "review_text": "..."
}
```

---

## Dataset 4: RateMyProfessors Data (External — Requires Separate Acquisition)

### Overview
- **Source**: RateMyProfessors.com
- **Available datasets**:
  - ICPSR archive: [doi.org/10.3886/E163141V1](https://doi.org/10.3886/E163141V1) (~1M reviews, 1999-2020, with DistilBERT-based emotion classification)
  - HuggingFace: Search for RateMyProfessors datasets
  - Raw scraping: Use the RMP GraphQL API (unofficial, subject to change)

### Download Instructions

**Option 1 — ICPSR dataset (recommended for cross-validation):**
1. Visit https://www.openicpsr.org/openicpsr/project/163141/
2. Download the dataset (may require account)

**Option 2 — HuggingFace:**
```python
from datasets import load_dataset
# Search for available RMP datasets
# Example (dataset ID may vary):
# dataset = load_dataset("RateMyProfessors")
```

---

## Dataset 5: Semantic Scholar API Data

### Overview
- **Source**: [api.semanticscholar.org](https://api.semanticscholar.org/)
- **Access**: Free API key (register at semanticscholar.org)
- **Use cases**: Author citation data, paper metadata, co-author networks

### Access Instructions
1. Register at https://www.semanticscholar.org/product/api
2. Use the API key in requests:
```python
import requests
headers = {"x-api-key": "YOUR_KEY"}
resp = requests.get(
    "https://api.semanticscholar.org/graph/v1/author/search?query=author_name",
    headers=headers
)
```

---

## Dataset 6: OpenReview API Data

### Overview
- **Source**: [api.openreview.net](https://api.openreview.net/)
- **Access**: Free (rate-limited, ~1000 requests/day anonymous)
- **Use cases**: CS conference submissions, reviews, author profiles, decisions

### Access Instructions
```python
import openreview
client = openreview.Client(baseurl='https://api2.openreview.net')
# Get ICLR/NeurIPS/ICML submissions
notes = client.get_all_notes(invitation='ICLR.cc/2023/Conference/-/Blind_Submission')
```
