# FUTURE_ML_03
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# Job Description
# ==========================================

job_description = """
Looking for a Python Developer with experience in
Python, Machine Learning, Data Analysis,
SQL, Pandas, NumPy, Scikit-Learn and APIs.
"""

# ==========================================
# Sample Candidate Resumes
# ==========================================

candidates = {
    "Candidate": [
        "John",
        "Alice",
        "David",
        "Sophia"
    ],

    "Resume": [

        """
        Python Developer with experience in
        Python, Machine Learning, SQL,
        Pandas, NumPy and Scikit-Learn.
        """,

        """
        Frontend Developer skilled in
        HTML, CSS, JavaScript and React.
        """,

        """
        Data Analyst with Python,
        Pandas, SQL, Data Visualization
        and Machine Learning experience.
        """,

        """
        Software Engineer experienced in
        Java, Spring Boot, APIs and Databases.
        """
    ]
}

df = pd.DataFrame(candidates)

# ==========================================
# Combine Job Description + Resumes
# ==========================================

documents = [job_description] + df["Resume"].tolist()

# ==========================================
# TF-IDF Vectorization
# ==========================================

vectorizer = TfidfVectorizer(stop_words="english")

tfidf_matrix = vectorizer.fit_transform(documents)

# ==========================================
# Similarity Calculation
# ==========================================

job_vector = tfidf_matrix[0]

resume_vectors = tfidf_matrix[1:]

scores = cosine_similarity(
    job_vector,
    resume_vectors
)

# ==========================================
# Match Percentage
# ==========================================

df["Match_Percentage"] = (
    scores.flatten() * 100
).round(2)

# ==========================================
# Ranking
# ==========================================

df = df.sort_values(
    by="Match_Percentage",
    ascending=False
)

# ==========================================
# Results
# ==========================================

print("\nCandidate Ranking")
print("=" * 50)

for index, row in df.iterrows():

    print(f"\nCandidate : {row['Candidate']}")
    print(f"Match %   : {row['Match_Percentage']}%")

# ==========================================
# Best Candidate
# ==========================================

best_candidate = df.iloc[0]

print("\n" + "=" * 50)
print("BEST CANDIDATE")
print("=" * 50)

print("Name :", best_candidate["Candidate"])
print("Match Percentage :", best_candidate["Match_Percentage"], "%")