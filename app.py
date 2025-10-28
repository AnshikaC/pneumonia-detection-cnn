from flask import Flask, request, jsonify, render_template
import tensorflow as tf
import numpy as np
from PIL import Image

# Initialize Flask app
app = Flask(__name__)

# Load the trained model
MODEL_PATH = "pneumonia_model.h5"
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✓ Model loaded successfully.")
except Exception as e:
    print(f"✗ Error loading model: {e}")
    model = None


# Helper: check allowed file types
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'png', 'jpg', 'jpeg'}


@app.route('/')
def home():
    return render_template('index.html')

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'success': False, 'error': 'Model not loaded'}), 500

    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'}), 400
    if not allowed_file(file.filename):
        return jsonify({'success': False, 'error': 'Invalid file type (use PNG/JPG/JPEG)'}), 400

    try:
        # Preprocess image
        img = Image.open(file.stream).convert('RGB')
        img = img.resize((128, 128))  # must match your training size
        img_array = np.expand_dims(np.array(img) / 255.0, axis=0)

        # Predict
        prediction = model.predict(img_array, verbose=0)
        prob = float(prediction[0][0])
        label = "Pneumonia Detected" if prob > 0.5 else "Normal"
        confidence = round(prob * 100, 2) if prob > 0.5 else round((1 - prob) * 100, 2)

        return jsonify({
            'success': True,
            'prediction': label,
            'confidence': confidence
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
