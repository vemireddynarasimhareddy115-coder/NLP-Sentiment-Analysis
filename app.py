import streamlit as st
import joblib
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


# Setup NLTK Resources & Preprocessing

nltk.download('stopwords')
nltk.download('wordnet')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [word for word in words if word not in stop_words]
    words = [lemmatizer.lemmatize(word) for word in words]
    return ' '.join(words)


#  Load Trained Model and Vectorizer

@st.cache_resource
def load_artifacts():
    model = joblib.load("best_sentiment_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer

try:
    model, vectorizer = load_artifacts()
except Exception as e:
    st.error(f"Error loading model/vectorizer artifacts: {e}")
    st.stop()

# Label mapping (handles both text labels or integer-encoded labels)
label_mapping = {
    0: "Negative",
    1: "Neutral", 
    2: "Positive"
}


#  Streamlit User Interface

st.title("Sentiment Analysis App 🎭")
st.write("Predict sentiment from customer reviews using the tuned Linear SVM model.")

user_review = st.text_area("Enter Review:", placeholder="Type product review here...")

if st.button("Analyze Sentiment"):
    if user_review.strip():
        # Preprocess input text
        cleaned_review = clean_text(user_review)
        
        # Transform using loaded vectorizer
        vectorized_review = vectorizer.transform([cleaned_review])
        
        # Predict class
        prediction = model.predict(vectorized_review)[0]
        
        # Convert numeric prediction to string label if necessary
        result_label = label_mapping.get(prediction, prediction)
        
        # Display output
        st.subheader("Result:")
        if result_label == "Positive":
            st.success(f"**Sentiment:** {result_label} 😄")
        elif result_label == "Neutral":
            st.info(f"**Sentiment:** {result_label} 😐")
        else:
            st.error(f"**Sentiment:** {result_label} 🙁")
    else:
        st.warning("Please enter some text before analyzing.")