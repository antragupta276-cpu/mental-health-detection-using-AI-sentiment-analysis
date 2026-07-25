"""
Mental Health Detection - Model Training Script
Run this ONCE to create the trained model file.
"""

import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# =============================================
# TRAINING DATA (Mental Health Text Samples)
# =============================================
texts = [
    # DEPRESSION / HIGH RISK
    "I feel so hopeless and empty inside, nothing makes me happy anymore",
    "I can't get out of bed, everything feels pointless and worthless",
    "I have been crying all day without any reason",
    "I don't want to talk to anyone, I just want to disappear",
    "Life feels meaningless, I have no reason to continue",
    "I feel like a burden on everyone around me",
    "I can't sleep, I can't eat, everything is falling apart",
    "Nobody cares about me, I feel completely alone",
    "I've been feeling extremely sad and hopeless for weeks",
    "I don't see any future for myself, just darkness ahead",
    "I feel numb and disconnected from everything and everyone",
    "Sometimes I wish I could just stop existing",
    "I have no motivation to do anything at all",
    "Everything feels overwhelming and I can't cope anymore",
    "I keep thinking about how much better everyone would be without me",

    # ANXIETY / MODERATE RISK
    "I am always worried and stressed about everything",
    "I feel nervous and anxious all the time, can't relax",
    "My heart races and I feel panic attacks frequently",
    "I overthink everything and it's exhausting me",
    "I feel constant pressure and can't handle the stress",
    "I am scared of failing and it keeps me up at night",
    "I feel tense and uneasy most of the time",
    "Work pressure and deadlines are making me anxious",
    "I feel overwhelmed with responsibilities and can't cope",
    "Social situations make me very anxious and uncomfortable",
    "I worry constantly about things going wrong",
    "I feel restless and unable to sit still or relax",
    "The future scares me and I don't know what to do",
    "I feel like things are spinning out of control",
    "I'm always on edge and expecting something bad to happen",

    # POSITIVE / LOW RISK
    "I feel great today, life is wonderful and I'm happy",
    "I had an amazing day with my family and friends",
    "I feel motivated and ready to tackle my goals",
    "Everything is going well and I feel very positive",
    "I am grateful for everything I have in my life",
    "I feel energetic and excited about the future",
    "Today was a productive day and I feel accomplished",
    "I love spending time with the people who matter to me",
    "I feel calm, peaceful, and content with my life",
    "I am looking forward to new opportunities and challenges",
    "Life is beautiful and I feel blessed every day",
    "I feel confident and capable of achieving my dreams",
    "My relationships are strong and I feel supported",
    "I woke up feeling refreshed and full of energy",
    "I am happy with where I am in life right now",
    "Things are going really well and I feel optimistic",
    "I enjoy my work and feel fulfilled in what I do",
    "I have great friends who support and understand me",
    "Today I accomplished something I'm really proud of",
    "I feel a deep sense of joy and gratitude today",
]

labels = (
    ["Depression Risk"] * 15 +
    ["Anxiety / Stress"] * 15 +
    ["Positive / Healthy"] * 20
)

# =============================================
# TRAIN THE MODEL
# =============================================
print("Training Mental Health Detection Model...")

X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, random_state=42
)

model = Pipeline([
    ('tfidf', TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=5000,
        stop_words='english'
    )),
    ('clf', LogisticRegression(max_iter=1000, C=1.0))
])

model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("\n--- Model Evaluation ---")
print(classification_report(y_test, y_pred))

# Save model
os.makedirs("model", exist_ok=True)
with open("model/sentiment_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model saved to model/sentiment_model.pkl")
print("🚀 Now run: python app.py")
