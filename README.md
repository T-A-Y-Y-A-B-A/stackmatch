# StackMatch — Tech Stack Recommender
### DecodeLabs Industrial Training Kit · Batch 2026 · Project 3

A content-based AI recommendation engine that maps your skills to the most relevant tech career paths using **TF-IDF vectorization** and **Cosine Similarity**.

---

## What it does

You enter 3+ skills (e.g. Python, Docker, Machine Learning) and the engine:
1. Converts your skills and all job roles into TF-IDF weighted vectors
2. Computes cosine similarity between your profile and every job role
3. Returns the Top 3 most relevant career matches with a percentage score

---

## Project structure

```
project3/
├── index.html          # Browser UI — open this to use the app
├── recommender.py      # Python CLI version of the same engine
├── raw_skills.csv      # Dataset — 20 job roles with skill tags
└── README.md           # This file
```

---

## How to run

### Browser (recommended)
Just open `index.html` in any browser. No setup, no server needed.
The full TF-IDF + cosine similarity engine runs in JavaScript inside the file.

### Python CLI
```bash
pip install scikit-learn pandas numpy
python recommender.py
```
Follow the prompts — enter skills one by one, type `done` when finished.

---

## The algorithm

This project uses **Content-Based Filtering** via a 4-step pipeline:

| Step | Name | What happens |
|------|------|--------------|
| 1 | Ingestion | User inputs 3+ skills → captured as a profile |
| 2 | Scoring | TF-IDF vectors built; cosine similarity computed against all job roles |
| 3 | Sorting | All roles ranked descending by similarity score |
| 4 | Filtering | Top 3 results returned to prevent choice overload |

### TF-IDF
- **TF (Term Frequency):** rewards skills that appear often in a job role
- **IDF (Inverse Document Frequency):** penalizes generic skills that appear everywhere (e.g. "Git"), boosting specific ones (e.g. "Solidity")

### Cosine Similarity
Measures the angle between two vectors — ignores magnitude, focuses on orientation. Score of `1.0` = perfect alignment, `0.0` = no overlap.

```
cos(θ) = (A · B) / (||A|| × ||B||)
```

---

## Dataset

`raw_skills.csv` contains 20 job roles across the tech industry:

Data Scientist, Machine Learning Engineer, Backend Developer, Frontend Developer,
Full Stack Developer, DevOps Engineer, Cloud Architect, Data Engineer,
Cybersecurity Analyst, Mobile Developer, AI Engineer, Database Administrator,
Systems Administrator, Blockchain Developer, Game Developer, Data Analyst,
Site Reliability Engineer, NLP Engineer, Computer Vision Engineer, Automation Engineer

---

## Key concepts demonstrated

- Content-based filtering (vs collaborative filtering)
- TF-IDF feature extraction
- Cosine similarity scoring
- IPO (Input → Process → Output) architecture
- Cold start problem awareness
- Top-N ranking pipeline

---

## Built with

- **Python** — `scikit-learn`, `pandas`, `numpy`
- **JavaScript** — vanilla JS, TF-IDF + cosine implemented from scratch
- **HTML/CSS** — no frameworks, no dependencies

---

*DecodeLabs · Project 3 · AI Recommendation Logic*
