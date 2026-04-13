# ============================================================
# FUTURE INTERNS - MACHINE LEARNING
# Task: Support Ticket Classification
# ============================================================

# Install required libraries (run once if needed)
# pip install pandas numpy scikit-learn nltk matplotlib seaborn

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk
import ssl

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

import warnings
warnings.filterwarnings('ignore')

# ------------------------------------------------
# 🔥 FIX SSL ISSUE (IMPORTANT)
# ------------------------------------------------
try:
    _create_unverified_https_context = ssl._create_unverified_context
    ssl._create_default_https_context = _create_unverified_https_context
except:
    pass

# Download required NLTK data
nltk.download('stopwords')
nltk.download('punkt')

print("Libraries loaded successfully!")

# ------------------------------------------------
# STEP 1: Create Dataset
# ------------------------------------------------
data = {
    'ticket_text': [
        'My account has been hacked and I cannot login',
        'I was charged twice for the same order please refund',
        'The app crashes every time I try to open it',
        'How do I reset my password',
        'My payment failed but money was deducted',
        'Cannot access my account after password change',
        'App is very slow and keeps freezing',
        'I need a refund for my last purchase',
        'How do I update my billing information',
        'Login page shows error 500',
        'Unauthorized transaction on my account',
        'Feature request: dark mode support',
        'Database connection error in production',
        'How do I change my email address',
        'App not loading on Android 12',
        'Refund not received after 7 days',
        'Two-factor authentication not working',
        'Website is down for all users',
        'I need invoice for my last payment',
        'Cannot upload profile picture',
        'Critical security breach detected',
        'Minor UI alignment issue on mobile',
        'Payment gateway timeout error',
        'How to export my data',
        'Server is not responding',
    ],
    'category': [
        'Security', 'Billing', 'Technical', 'Account', 'Billing',
        'Account', 'Technical', 'Billing', 'Billing', 'Technical',
        'Security', 'General', 'Technical', 'Account', 'Technical',
        'Billing', 'Security', 'Technical', 'Billing', 'Technical',
        'Security', 'General', 'Billing', 'General', 'Technical'
    ]
}

df = pd.DataFrame(data)

print("\nDataset loaded:")
print(df['category'].value_counts())

# ------------------------------------------------
# STEP 2: Assign Priority
# ------------------------------------------------
priority_map = {
    'Security': 'High',
    'Technical': 'High',
    'Billing': 'Medium',
    'Account': 'Medium',
    'General': 'Low'
}

df['priority'] = df['category'].map(priority_map)

print("\nPriority distribution:")
print(df['priority'].value_counts())
print(df.head())

# ------------------------------------------------
# STEP 3: Text Preprocessing
# ------------------------------------------------
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [stemmer.stem(w) for w in tokens if w not in stop_words]
    return ' '.join(tokens)

df['cleaned_text'] = df['ticket_text'].apply(clean_text)

print("\nSample cleaned texts:")
print(df[['ticket_text', 'cleaned_text']].head())

# ------------------------------------------------
# STEP 4: Model Training
# ------------------------------------------------
tfidf = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
X = tfidf.fit_transform(df['cleaned_text'])
y = df['category']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42,
    stratify=y if len(df) > 20 else None
)

model = LogisticRegression(max_iter=500)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred))
print(f"Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")

# ------------------------------------------------
# STEP 5: Visualization
# ------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Support Ticket Classification Dashboard', fontsize=14, fontweight='bold')

# Category distribution
df['category'].value_counts().plot(kind='bar', ax=axes[0])
axes[0].set_title('Tickets by Category')
axes[0].tick_params(axis='x', rotation=30)

# Priority distribution
priority_counts = df['priority'].value_counts()
axes[1].pie(priority_counts, labels=priority_counts.index, autopct='%1.1f%%')
axes[1].set_title('Priority Distribution')

# Confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
sns.heatmap(cm, annot=True, fmt='d', ax=axes[2],
            xticklabels=model.classes_,
            yticklabels=model.classes_)

axes[2].set_title('Confusion Matrix')
axes[2].set_xlabel('Predicted')
axes[2].set_ylabel('Actual')

plt.tight_layout()
plt.savefig('ticket_classification.png')
plt.show()

print("\nChart saved!")

# ------------------------------------------------
# STEP 6: Predict New Tickets
# ------------------------------------------------
def classify_ticket(text):
    cleaned = clean_text(text)
    vector = tfidf.transform([cleaned])
    category = model.predict(vector)[0]
    priority = priority_map[category]
    return category, priority

print("\n=== New Ticket Predictions ===")
test_tickets = [
    'My credit card was charged without my permission',
    'The dashboard is not loading properly',
    'How do I cancel my subscription?'
]

for t in test_tickets:
    cat, pri = classify_ticket(t)
    print(f"{t} --> {cat} ({pri})")