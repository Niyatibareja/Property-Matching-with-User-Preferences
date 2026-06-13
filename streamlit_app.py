"""
@Niyati Bareja

Logic
Streamlit UI for Real-Time Property Match Score Calculator
Run with: streamlit run streamlit_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Page configuration
st.set_page_config(
    page_title="Property Match Score Calculator",
    page_icon="🏠",
    layout="wide",
)

st.title("🏠 Property Match Score Calculator")
st.markdown("**Agent Mira – Data Science Case Study 2**")
st.divider()

# Load & cache data 
@st.cache_data
def load_data(path="Case_Study_2_Data__1_.xlsx"):
    users = pd.read_excel(path, sheet_name="User Data")
    props = pd.read_excel(path, sheet_name="Property Data")
    return users, props

def parse_price(val):
    s = str(val).replace(",","").replace("$","").strip().lower()
    if "m" in s:   return float(s.replace("m","")) * 1_000_000
    elif "k" in s: return float(s.replace("k","")) * 1_000
    return float(s)

@st.cache_resource
def build_vectorizer(users_df, props_df):
    all_texts = list(users_df["Qualitative Description"].fillna("")) + \
                list(props_df["Qualitative Description"].fillna(""))
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1,2), max_features=5000)
    vec.fit(all_texts)
    return vec

def structured_score(budget, bedrooms, bathrooms, price, prop_beds, prop_baths):
    budget_score = 1.0 if price <= budget else (0.5 if price <= budget*1.2 else 0.0)
    bed_diff     = abs(prop_beds - bedrooms)
    bed_score    = 1.0 if bed_diff==0 else (0.7 if bed_diff==1 else (0.4 if bed_diff==2 else 0.0))
    bath_diff    = abs(prop_baths - bathrooms)
    bath_score   = 1.0 if bath_diff==0 else (0.7 if bath_diff==1 else 0.0)
    return 0.40*budget_score + 0.30*bed_score + 0.30*bath_score

def compute_match(user_desc, u_budget, u_beds, u_baths, prop_desc, p_price, p_beds, p_baths, vectorizer):
    vecs = vectorizer.transform([user_desc, prop_desc])
    sem  = cosine_similarity(vecs[0], vecs[1])[0][0]
    struct = structured_score(u_budget, u_beds, u_baths, p_price, p_beds, p_baths)
    return round((0.5*struct + 0.5*sem)*100, 1), round(struct*100,1), round(sem*100,1)

#Try loading the xlsx; fall back to manual entry
try:
    users_df, props_df = load_data()
    users_df["Budget_num"] = users_df["Budget"].apply(parse_price)
    props_df["Price_num"]  = props_df["Price"].apply(parse_price)
    vectorizer = build_vectorizer(users_df, props_df)
    data_loaded = True
except Exception:
    data_loaded = False
    vectorizer  = None

#Tabs 
tab1, tab2, tab3 = st.tabs(["📊 Dataset Results", "🔍 Real-Time Calculator", "ℹ️ Methodology"])

# Tab 1: Dataset results 
with tab1:
    if data_loaded:
        st.subheader("Top 3 Property Matches per User")
        records = []
        prop_vecs  = vectorizer.transform(props_df["Qualitative Description"].fillna(""))
        user_vecs  = vectorizer.transform(users_df["Qualitative Description"].fillna(""))
        sem_matrix = cosine_similarity(user_vecs, prop_vecs)

        for i, user in users_df.iterrows():
            for j, prop in props_df.iterrows():
                s = structured_score(user["Budget_num"], int(user["Bedrooms"]), int(user["Bathrooms"]),
                                     prop["Price_num"], int(prop["Bedrooms"]), int(prop["Bathrooms"]))
                sem  = sem_matrix[i, j]
                total= round((0.5*s + 0.5*sem)*100, 1)
                records.append({"User ID": int(user["User ID"]),
                                 "Property ID": int(prop["Property ID"]),
                                 "Structured (50%)": round(s*100,1),
                                 "Semantic (50%)":   round(sem*100,1),
                                 "Match Score":      total})

        df_all  = pd.DataFrame(records)
        df_top3 = df_all.sort_values("Match Score", ascending=False).groupby("User ID").head(3)

        filter_user = st.selectbox("Filter by User", ["All"] + sorted(users_df["User ID"].tolist()))
        show_df = df_top3 if filter_user == "All" else df_top3[df_top3["User ID"]==filter_user]
        st.dataframe(show_df.style.background_gradient(subset=["Match Score"], cmap="Blues"),
                     use_container_width=True)

        csv = df_all.to_csv(index=False).encode()
        st.download_button("⬇ Download Full Results CSV", csv, "match_scores_full.csv", "text/csv")
    else:
        st.warning("Upload Case_Study_2_Data__1_.xlsx in the same directory to see dataset results.")

#Tab 2: Real-time calculator 
with tab2:
    st.subheader("Enter Preferences & Property Details")
    col_u, col_p = st.columns(2)

    with col_u:
        st.markdown("#### 👤 User Preferences")
        u_budget   = st.number_input("Budget (USD)", min_value=50000, max_value=5000000,
                                      value=500000, step=10000, format="%d")
        u_beds     = st.slider("Desired Bedrooms",    1, 6, 3)
        u_baths    = st.slider("Desired Bathrooms",   1, 5, 2)
        u_desc     = st.text_area("Describe your dream home",
            placeholder="e.g. I want a modern apartment near public transport with a gym and pool...",
            height=140)

    with col_p:
        st.markdown("#### 🏡 Property Details")
        p_price    = st.number_input("Property Price (USD)", min_value=50000, max_value=5000000,
                                      value=450000, step=10000, format="%d")
        p_beds     = st.slider("Bedrooms",  1, 6, 3)
        p_baths    = st.slider("Bathrooms", 1, 5, 2)
        p_desc     = st.text_area("Property Description",
            placeholder="e.g. Modern apartment with floor-to-ceiling windows, gym, pool and city views...",
            height=140)

    if st.button("⚡ Calculate Match Score", use_container_width=True, type="primary"):
        if not u_desc.strip() or not p_desc.strip():
            st.error("Please fill in both description fields.")
        else:
            if vectorizer is None:
                # Build on the fly from the two inputs
                vec = TfidfVectorizer(stop_words="english", ngram_range=(1,2))
                vec.fit([u_desc, p_desc])
            else:
                vec = vectorizer

            score, struct, sem = compute_match(u_desc, u_budget, u_beds, u_baths,
                                               p_desc, p_price, p_beds, p_baths, vec)
            c1, c2, c3 = st.columns(3)
            c1.metric("🎯 Match Score", f"{score}/100")
            c2.metric("📐 Structured Score", f"{struct}/100")
            c3.metric("🧠 Semantic Score", f"{sem}/100")

            if score >= 65:
                st.success("✅ Excellent match! This property strongly aligns with your preferences.")
            elif score >= 45:
                st.info("🟡 Moderate match. Some preferences align well.")
            else:
                st.warning("🔴 Low match. This property may not suit your preferences.")

with tab3:
    st.subheader("Methodology")
    st.markdown("""
    ### Match Score = 0.50 × Structured Score + 0.50 × Semantic Score

    #### 1. Structured Score (50% weight)
    Evaluates numeric/categorical features:

    | Feature | Weight | Scoring Logic |
    | Budget Fit | 40% | Within budget → 1.0; up to 20% over → 0.5; else → 0 |
    | Bedrooms Match | 30% | Exact=1.0, ±1=0.7, ±2=0.4, else=0 |
    | Bathrooms Match | 30% | Exact=1.0, ±1=0.7, else=0 |

2. Semantic Score (50% weight)
    Uses **TF-IDF vectorization** (unigrams + bigrams) on qualitative descriptions, followed by
    **cosine similarity** to measure how well the user's lifestyle keywords (e.g., *pool, fireplace,
    ocean view*) appear in the property description.

    #### Why TF-IDF + Cosine Similarity?
    - Lightweight, interpretable, and requires no external API keys
    - Bigrams capture multi-word amenities (e.g., *home theater*, *floor-to-ceiling*)
    - Cosine similarity is robust to description length differences
    """)
