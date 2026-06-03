import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ─────────────────────────────────────────────
#  STEP 1: INGESTION — Load the dataset
# ─────────────────────────────────────────────
def load_data(filepath="raw_skills.csv"):
    df = pd.read_csv(filepath)
    df["skills"] = df["skills"].str.lower().str.strip()
    return df


# ─────────────────────────────────────────────
#  STEP 2: SCORING — Build TF-IDF + score user
# ─────────────────────────────────────────────
def build_recommender(df):
    """
    Fits a TF-IDF vectorizer on all job role skill strings.
    Returns the vectorizer and the item matrix.
    """
    vectorizer = TfidfVectorizer()
    item_matrix = vectorizer.fit_transform(df["skills"])
    return vectorizer, item_matrix


def get_user_vector(user_skills: list, vectorizer):
    """
    Transforms the user's input skills into the same TF-IDF vector space.
    user_skills: list of strings e.g. ["Python", "Cloud", "Automation"]
    """
    # Join skills into a single string — same format as dataset rows
    user_profile = " ".join(user_skills).lower().strip()
    user_vector = vectorizer.transform([user_profile])
    return user_vector


# ─────────────────────────────────────────────
#  STEPS 3 & 4: SORTING + FILTERING — Top-N
# ─────────────────────────────────────────────
def recommend(user_skills: list, df, vectorizer, item_matrix, top_n=3):
    """
    Full pipeline: takes user skills, returns Top-N job role recommendations.
    """
    if len(user_skills) < 3:
        raise ValueError("Please provide at least 3 skills for accurate matching.")

    # Get user vector in the shared TF-IDF space
    user_vector = get_user_vector(user_skills, vectorizer)

    # Compute cosine similarity between user and every job role
    scores = cosine_similarity(user_vector, item_matrix).flatten()

    # Sort descending — best matches first
    sorted_indices = np.argsort(scores)[::-1]

    # Filter to Top-N
    results = []
    for i in sorted_indices[:top_n]:
        results.append({
            "rank": len(results) + 1,
            "job_role": df.iloc[i]["job_role"],
            "match_score": round(float(scores[i]) * 100, 2),  # as percentage
            "required_skills": df.iloc[i]["skills"]
        })

    return results


# ─────────────────────────────────────────────
#  MAIN — Run from terminal
# ─────────────────────────────────────────────
def main():
    print("\n" + "="*50)
    print("   🤖 Tech Stack Recommender — DecodeLabs P3")
    print("="*50)

    # Load data and build the engine
    df = load_data("raw_skills.csv")
    vectorizer, item_matrix = build_recommender(df)

    print("\nEnter your skills one by one (minimum 3).")
    print("Type 'done' when finished.\n")

    user_skills = []
    while True:
        skill = input(f"  Skill {len(user_skills)+1}: ").strip()
        if skill.lower() == "done":
            if len(user_skills) < 3:
                print("  ⚠️  Please enter at least 3 skills first.")
                continue
            break
        if skill:
            user_skills.append(skill)

    print(f"\n📥 Your skills: {', '.join(user_skills)}")
    print("\n⚙️  Running similarity engine...\n")

    # Get recommendations
    results = recommend(user_skills, df, vectorizer, item_matrix, top_n=3)

    print("─"*50)
    print("  🏆 TOP 3 RECOMMENDED JOB ROLES")
    print("─"*50)
    for r in results:
        print(f"\n  #{r['rank']}  {r['job_role']}")
        print(f"       Match Score : {r['match_score']}%")
        print(f"       Key Skills  : {r['required_skills'][:60]}...")
    print("\n" + "="*50 + "\n")


if __name__ == "__main__":
    main()
