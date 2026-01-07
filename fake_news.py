import pandas as pd
import nltk
import string

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

nltk.download('stopwords')
from nltk.corpus import stopwords

# Load dataset
data = pd.read_csv("dataset/news.csv")

# Convert labels to numeric (REAL=1, FAKE=0)
if data['label'].dtype == 'object':
    data['label'] = data['label'].map({'REAL': 1, 'FAKE': 0, 1: 1, 0: 0})

# Text preprocessing
def clean_text(text):
    text = text.lower()
    text = "".join([c for c in text if c not in string.punctuation])
    words = text.split()
    words = [w for w in words if w not in stopwords.words('english')]
    return " ".join(words)

data['text'] = data['text'].apply(clean_text)

# Split data
X = data['text']
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Vectorization
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Model training
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Prediction
y_pred = model.predict(X_test_vec)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Test predictions
test_samples = [
    "Breaking news: New scientific discovery announced today",
    "Shocking fake story that is completely made up",
    "Government announces new policy changes"
]

print("\n--- Test Predictions ---")
for sample in test_samples:
    sample_clean = clean_text(sample)
    sample_vec = vectorizer.transform([sample_clean])
    prediction = model.predict(sample_vec)[0]
    print(f"Text: {sample}")
    print(f"Prediction: {prediction}\n")
