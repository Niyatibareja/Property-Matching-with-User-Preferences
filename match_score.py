"""
@NiyatiBareja

Logic

Property Matching - Match Score Calculator

Method:
  1. Structured Score (50%): Numeric features — budget tolerance, bedroom/bathroom match
  2. Semantic Score (50%): TF-IDF cosine similarity between user qualitative description
     and property description (captures amenity preferences, lifestyle keywords)

Total Match Score = 0.50 * structured_score + 0.50 * semantic_score  (0–100 scale)
"""

import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings("ignore")

# 1. LOAD DATA

XLSX_PATH = r"Case Study 2 Data (1).xlsx"

users_df = pd.read_excel(XLSX_PATH, sheet_name="User Data")
props_df = pd.read_excel(XLSX_PATH, sheet_name="Property Data")


# 2. PREPROCESS

def parse_price(val):
    """Convert '$500k', '$1.2M' etc. to numeric (USD)."""
    s = str(val).replace(",", "").replace("$", "").strip().lower()
    if "m" in s:
        return float(s.replace("m", "")) * 1_000_000
    elif "k" in s:
        return float(s.replace("k", "")) * 1_000
    return float(s)

users_df["Budget_num"] = users_df["Budget"].apply(parse_price)
props_df["Price_num"]  = props_df["Price"].apply(parse_price)

# Fill any missing descriptions
users_df["Qualitative Description"] = users_df["Qualitative Description"].fillna("")
props_df["Qualitative Description"] = props_df["Qualitative Description"].fillna("")


# 3. STRUCTURED SCORE  (0–1)

def structured_score(user, prop):
    """
    Sub-scores:
      - Budget fit      (40%): within budget = 1.0; over by ≤20% = 0.5; else = 0
      - Bedrooms match  (30%): exact=1, ±1=0.7, ±2=0.4, else=0
      - Bathrooms match (30%): exact=1, ±1=0.7, else=0
    """
    # Budget
    if prop["Price_num"] <= user["Budget_num"]:
        budget_score = 1.0
    elif prop["Price_num"] <= user["Budget_num"] * 1.20:
        budget_score = 0.5
    else:
        budget_score = 0.0

    # Bedrooms
    bed_diff = abs(int(prop["Bedrooms"]) - int(user["Bedrooms"]))
    if bed_diff == 0:
        bed_score = 1.0
    elif bed_diff == 1:
        bed_score = 0.7
    elif bed_diff == 2:
        bed_score = 0.4
    else:
        bed_score = 0.0

    # Bathrooms
    bath_diff = abs(int(prop["Bathrooms"]) - int(user["Bathrooms"]))
    if bath_diff == 0:
        bath_score = 1.0
    elif bath_diff == 1:
        bath_score = 0.7
    else:
        bath_score = 0.0

    return 0.40 * budget_score + 0.30 * bed_score + 0.30 * bath_score


# 4. SEMANTIC SCORE via TF-IDF (0–1)

all_texts = (
    list(users_df["Qualitative Description"]) +
    list(props_df["Qualitative Description"])
)

vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),   # unigrams + bigrams capture phrases like "ocean view"
    max_features=5000
)
vectorizer.fit(all_texts)

user_vectors = vectorizer.transform(users_df["Qualitative Description"])
prop_vectors = vectorizer.transform(props_df["Qualitative Description"])

# cosine similarity matrix: shape (n_users, n_props)
semantic_matrix = cosine_similarity(user_vectors, prop_vectors)

# 5. COMBINED MATCH SCORE (0–100)

STRUCT_WEIGHT  = 0.50
SEMANTIC_WEIGHT = 0.50

records = []
for i, user in users_df.iterrows():
    for j, prop in props_df.iterrows():
        s_score = structured_score(user, prop)
        sem_score = semantic_matrix[i, j]
        combined = (STRUCT_WEIGHT * s_score + SEMANTIC_WEIGHT * sem_score) * 100

        records.append({
            "User ID":         int(user["User ID"]),
            "Property ID":     int(prop["Property ID"]),
            "Structured Score": round(s_score * 100, 2),
            "Semantic Score":   round(sem_score * 100, 2),
            "Match Score":      round(combined, 2),
        })

results_df = pd.DataFrame(records)


# 6. TOP MATCHES

top_matches = (
    results_df
    .sort_values("Match Score", ascending=False)
    .groupby("User ID")
    .head(3)
    .reset_index(drop=True)
)

print("=" * 65)
print("TOP 3 PROPERTY MATCHES PER USER")
print("=" * 65)
print(top_matches.to_string(index=False))

# Full matrix
results_df.to_csv("output.xlsx", index=False)
top_matches.to_csv("match_scores_top3.csv", index=False)
print("\n✓ Full results → output.xlsx")
print("✓ Top-3 results → match_scores_top3.csv")
