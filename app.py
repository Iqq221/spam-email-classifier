import streamlit as st
import joblib

# 1. Page Configuration (Sets the browser tab title and icon)
st.set_page_config(
    page_title="Spam Email Classifier",
    page_icon="📧",
    layout="centered"
)

# 2. Load the trained brain (model) and text converter (vectorizer)
@st.cache_resource
def load_assets():
    model = joblib.load('spam_model.pkl')
    vectorizer = joblib.load('vectorizer.pkl')
    return model, vectorizer

model, vectorizer = load_assets()

# 3. Header Section
st.title("📧 Spam Email & SMS Classifier")
st.write("Paste an incoming email, message, or subject line below to check if it's safe or spam.")

# 4. User Input Field
user_input = st.text_area(
    "Message Content:", 
    height=150, 
    placeholder="e.g., Congratulations! You've won a $1000 gift card. Click here to claim..."
)

# 5. Prediction Logic
if st.button("Analyze Message", type="primary"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter a message to analyze.")
    else:
        # Step A: Convert raw text to numbers using the exact same vectorizer
        transformed_input = vectorizer.transform([user_input])
        
        # Step B: Get prediction and confidence score
        prediction = model.predict(transformed_input)[0]
        probabilities = model.predict_proba(transformed_input)[0]
        
        # Get confidence percentage
        spam_confidence = probabilities[1] * 100 if len(probabilities) > 1 else 0
        
        st.divider()
        
        # Step C: Render results on screen
        if prediction.lower() == "spam":
            st.error("🚨 **Result: SPAM DETECTED**")
            st.write(f"This message exhibits characteristics common in spam/phishing emails.")
        else:
            st.success("✅ **Result: SAFE (HAM)**")
            st.write("This message appears to be safe and legitimate.")