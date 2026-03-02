from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)

# Load model and vectorizer
model = joblib.load('sentiment_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

# Correct POST route
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()  # Get JSON data
    text = data['text']
    text_vec = vectorizer.transform([text])
    prediction = model.predict(text_vec)[0]
    return jsonify({'sentiment': 'positive' if prediction == 1 else 'negative'})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)