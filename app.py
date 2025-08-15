from flask import Flask, request, jsonify
from flask_cors import CORS  # <-- Add this
import tensorflow as tf
import numpy as np
import cv2

app = Flask(__name__)
CORS(app)  # <-- Enable CORS

# Load trained model
model = tf.keras.models.load_model("medical_ai_model.h5")

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    file = request.files['image']
    image = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
    image = cv2.resize(image, (256, 256)) / 255.0
    image = np.expand_dims(image, axis=-1)
    image = np.expand_dims(image, axis=0)

    prediction = model.predict(image)[0][0]
    result = "Pneumonia Detected" if prediction > 0.5 else "Normal"

    return jsonify({
        "Prediction": result,
        "Confidence": float(prediction)
    })

if __name__ == '__main__':
    app.run(debug=True)
