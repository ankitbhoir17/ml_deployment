import joblib

model = joblib.load('sentiment_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

text = "I really enjoyed this film"
text_vec = vectorizer.transform([text])
prediction = model.predict(text_vec)[0]
print({'text': text, 'predicted': 'positive' if prediction == 1 else 'negative'})
