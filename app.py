from flask import Flask, request, render_template
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import base64
from io import BytesIO

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

app = Flask(__name__)

try:
    model = tf.keras.models.load_model('best_model.h5', compile=False)
except Exception as e:
    print("Failed to load model:", e)
    model = None

class_names = ['cataract', 'conjunctivitis', 'normal']

def preprocess_image(image):
    image = image.resize((224, 224))
    image = np.array(image) / 255.0
    return np.expand_dims(image, axis=0)

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    confidence = None

    if request.method == 'POST':
        img_data = request.form.get('captured_image')
        if img_data and model:
            try:
                header, encoded = img_data.split(",", 1)
                img_bytes = base64.b64decode(encoded)
                img = Image.open(BytesIO(img_bytes)).convert("RGB")
                input_img = preprocess_image(img)
                pred = model.predict(input_img)
                prediction = class_names[np.argmax(pred)]
                confidence = round(100 * np.max(pred), 2)
            except Exception as e:
                print("Prediction error:", e)
                prediction = "Error"
                confidence = 0

    return render_template('index.html', prediction=prediction, confidence=confidence)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080)
