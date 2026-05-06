
import numpy as np
import gradio as gr
import joblib
import re
import nltk
import nltk.downloader
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from scipy.sparse import hstack, csr_matrix

# Download NLTK data directly - no try/except needed
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt')
nltk.download('punkt_tab')

# Load the trained model and TF-IDF vectorizer
try:
    best_model = joblib.load('model/best_model.pkl')
    tfidf_vectorizer = joblib.load('model/tfidf_vectorizer.pkl')
    print("Model and TF-IDF vectorizer loaded successfully.")
except FileNotFoundError:
    print("Error: model files not found. Run the training notebook first.")
    best_model = None
    tfidf_vectorizer = None

# Initialize NLTK components
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

URGENCY_KEYWORDS = ['urgent', 'verify', 'suspended', 'action required', 'security alert', 'unauthorized']

def preprocess_email(email_text):
    clean_text = re.sub(r'<[^>]+>', '', email_text)
    char_count = len(email_text)
    exclamation_count = email_text.count('!')
    urgency_flag = 0
    detected_urgency_keywords = []
    for keyword in URGENCY_KEYWORDS:
        if keyword in clean_text.lower():
            urgency_flag = 1
            detected_urgency_keywords.append(keyword)
    clean_text = re.sub(r'[^a-zA-Z0-9\s]', '', clean_text)
    clean_text = clean_text.lower()
    tokens = nltk.word_tokenize(clean_text)
    lemmatized_tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    processed_text = ' '.join(lemmatized_tokens)
    return processed_text, urgency_flag, char_count, exclamation_count, detected_urgency_keywords

def predict_phishing(email_input):
    if best_model is None or tfidf_vectorizer is None:
        return "Error: Model not loaded.", "", "None"
    processed_text, urgency_flag, char_count, exclamation_count, detected_keywords = preprocess_email(email_input)
    input_tfidf = tfidf_vectorizer.transform([processed_text])
    numerical_features = csr_matrix(np.array([[urgency_flag, char_count, exclamation_count]]))
    combined_features = hstack([input_tfidf, numerical_features])
    prediction = best_model.predict(combined_features)[0]
    probability = best_model.predict_proba(combined_features)[0, 1]
    label = "🚨 Phishing" if prediction == 1 else "✅ Legitimate"
    probability_percent = f"{probability * 100:.2f}%"
    keywords_found = ', '.join(detected_keywords) if detected_keywords else "None"
    return label, probability_percent, keywords_found

gr.Interface(
    fn=predict_phishing,
    inputs=gr.Textbox(lines=10, label="Paste Email Here", placeholder="Enter an email to check..."),
    outputs=[
        gr.Textbox(label="Prediction"),
        gr.Textbox(label="Phishing Probability"),
        gr.Textbox(label="Detected Urgency Keywords")
    ],
    title="Phishing Email Detector",
    description="Paste an email below to check if it's legitimate or a phishing attempt."
).launch()
