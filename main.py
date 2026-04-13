# ============================================================
# FUTURE INTERNS - MACHINE LEARNING
# Resume Screening System (FINAL VERSION)
# ============================================================

# pip install pandas numpy scikit-learn nltk matplotlib seaborn

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk
import ssl
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

# ------------------------------------------------
# 🔥 FIX SSL ISSUE (VERY IMPORTANT)
# ------------------------------------------------
try:
    _create_unverified_https_context = ssl._create_unverified_context
    ssl._create_default_https_context = _create_unverified_https_context
except:
    pass

# Download required data
nltk.download('stopwords')

print("Libraries loaded successfully!")

# ------------------------------------------------
# STEP 1: Job Description
# ------------------------------------------------
job_description = """
We are looking for a Machine Learning Engineer with experience in Python, TensorFlow,
scikit-learn, deep learning, NLP, data preprocessing, model deployment, REST APIs,
SQL, and cloud platforms like AWS or GCP. Experience with pandas, numpy, and
computer vision is a plus. Strong communication and teamwork skills required.
"""

required_skills = [
    'python', 'tensorflow', 'scikit-learn', 'deep learning', 'nlp',
    'data preprocessing', 'model deployment', 'rest api', 'sql',
    'aws', 'gcp', 'pandas', 'numpy', 'computer vision'
]

# ------------------------------------------------
# STEP 2: Sample Resumes
# ------------------------------------------------
resumes = {
    'Alice': """
        Experienced ML Engineer with Python, TensorFlow, scikit-learn, pandas, numpy.
        Built NLP pipelines and deployed models using REST APIs on AWS.
        Strong SQL skills and experience with deep learning and computer vision.
    """,
    'Bob': """
        Data Analyst skilled in Python, SQL, pandas, numpy and visualization.
        Basic ML knowledge using scikit-learn.
    """,
    'Carol': """
        AI Researcher with deep learning, NLP, TensorFlow, computer vision.
        Familiar with GCP and model deployment.
    """,
    'David': """
        Junior developer with Python and SQL skills. Learning ML basics.
    """,
    'Eva': """
        Full-stack ML Engineer with Python, TensorFlow, scikit-learn, deep learning,
        NLP, data preprocessing, model deployment, REST APIs, AWS, GCP, SQL,
        pandas, numpy, computer vision.
    """
}

print(f"Total candidates: {len(resumes)}")

# ------------------------------------------------
# STEP 3: Text Cleaning
# ------------------------------------------------
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    tokens = text.split()
    tokens = [w for w in tokens if w not in stop_words]
    return ' '.join(tokens)

cleaned_resumes = {k: clean_text(v) for k, v in resumes.items()}
cleaned_jd = clean_text(job_description)

# ------------------------------------------------
# STEP 4: Skill Matching
# ------------------------------------------------
def extract_skills(text, skills):
    return [skill for skill in skills if skill in text]

results = []

for name, text in resumes.items():
    text_lower = text.lower()
    matched = extract_skills(text_lower, required_skills)
    missing = [s for s in required_skills if s not in matched]

    match_pct = round(len(matched) / len(required_skills) * 100, 2)

    results.append({
        'Candidate': name,
        'Matched_Skills': matched,
        'Missing_Skills': missing,
        'Skills_Matched': len(matched),
        'Skills_Missing': len(missing),
        'Skill_Match_%': match_pct
    })

df = pd.DataFrame(results)

# ------------------------------------------------
# STEP 5: Cosine Similarity
# ------------------------------------------------
corpus = [cleaned_jd] + list(cleaned_resumes.values())

tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(corpus)

similarity_scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:])[0]

df['Cosine_Similarity'] = np.round(similarity_scores * 100, 2)

# Final Score Calculation
df['Final_Score'] = np.round(
    0.6 * df['Skill_Match_%'] + 0.4 * df['Cosine_Similarity'], 2
)

# Ranking
df = df.sort_values('Final_Score', ascending=False).reset_index(drop=True)
df['Rank'] = df.index + 1

print("\n=== FINAL RANKINGS ===")
print(df[['Rank', 'Candidate', 'Skill_Match_%', 'Cosine_Similarity', 'Final_Score']])

# ------------------------------------------------
# STEP 6: Skill Gap Report
# ------------------------------------------------
print("\n=== SKILL GAP REPORT ===")
for _, row in df.iterrows():
    print(f"\nRank {row['Rank']}: {row['Candidate']}")
    print(f"Matched: {', '.join(row['Matched_Skills'])}")
    print(f"Missing: {', '.join(row['Missing_Skills'])}")

# ------------------------------------------------
# STEP 7: Visualization
# ------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Resume Screening Dashboard", fontsize=14, fontweight='bold')

# Final Score
axes[0].barh(df['Candidate'], df['Final_Score'])
axes[0].invert_yaxis()
axes[0].set_title("Final Ranking")

# Skills Matched vs Missing
x = np.arange(len(df))
axes[1].bar(x - 0.2, df['Skills_Matched'], 0.4, label='Matched')
axes[1].bar(x + 0.2, df['Skills_Missing'], 0.4, label='Missing')
axes[1].set_xticks(x)
axes[1].set_xticklabels(df['Candidate'])
axes[1].legend()
axes[1].set_title("Skills Comparison")

# Similarity
axes[2].bar(df['Candidate'], df['Cosine_Similarity'])
axes[2].set_title("Cosine Similarity")

plt.tight_layout()
plt.savefig("resume_screening.png")
plt.show()

print("\n✅ Chart saved as resume_screening.png")