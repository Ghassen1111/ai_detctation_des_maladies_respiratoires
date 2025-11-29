# src/flask_api.py
import io
import os
import base64
from PIL import Image
import numpy as np
from flask import Flask, request, jsonify
import tensorflow as tf
import cv2

# Config
MODEL_PATH = os.path.join("models", "best_model.keras")
IMG_SIZE = 150

# Load model once at startup
model = tf.keras.models.load_model(MODEL_PATH)

app = Flask(__name__)

def preprocess_image_file(file_stream, img_size=IMG_SIZE):
    image = Image.open(io.BytesIO(file_stream)).convert("L")  # grayscale
    image = image.resize((img_size, img_size))
    arr = np.array(image).astype("float32") / 255.0
    arr = arr.reshape(1, img_size, img_size, 1)
    return arr

def to_base64_img_bgr(arr_bgr):
    _, buf = cv2.imencode('.jpg', arr_bgr)
    return base64.b64encode(buf).decode('utf-8')

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "Aucun fichier 'file' envoyé"}), 400
    f = request.files["file"]
    img_bytes = f.read()
    x = preprocess_image_file(img_bytes)
    prob = float(model.predict(x)[0][0])
    threshold = float(request.form.get('threshold', 0.696))
    label = "PNEUMONIA" if prob >= threshold else "NORMAL"
    return jsonify({"label": label, "probability": prob, "threshold": threshold})

@app.route('/predict_with_heatmap', methods=['POST'])
def predict_with_heatmap():
    if 'file' not in request.files:
        return jsonify({'error': "Aucun fichier 'file' envoyé"}), 400
    f = request.files['file']
    img_bytes = f.read()
    x = preprocess_image_file(img_bytes)
    prob = float(model.predict(x)[0][0])
    threshold = float(request.form.get('threshold', 0.696))
    label = 'PNEUMONIA' if prob >= threshold else 'NORMAL'

    # Grad-CAM (simple)
    heatmap_b64 = None
    try:
        import numpy as np
        from tensorflow.keras.models import Model
        img_pil = Image.open(io.BytesIO(img_bytes)).convert('L')
        img_arr = np.array(img_pil.resize((IMG_SIZE, IMG_SIZE))).astype('float32')/255.0
        input_tensor = img_arr.reshape(1, IMG_SIZE, IMG_SIZE, 1).astype('float32')

        # find the last conv layer
        last_conv = None
        for layer in reversed(model.layers):
            if hasattr(layer, 'output') and len(layer.output_shape) == 4:
                last_conv = layer.name
                break

        if last_conv:
            grad_model = Model([model.inputs], [model.get_layer(last_conv).output, model.output])
            with tf.GradientTape() as tape:
                conv_outputs, predictions = grad_model(input_tensor)
                loss = predictions[:, 0]
            grads = tape.gradient(loss, conv_outputs)
            pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))
            conv_outputs = conv_outputs[0]
            heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
            heatmap = tf.squeeze(heatmap)
            heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
            heatmap = cv2.resize(heatmap.numpy(), (IMG_SIZE, IMG_SIZE))
            heat = np.uint8(255 * heatmap)
            heat_color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
            img_bgr = cv2.cvtColor((img_arr*255).astype('uint8'), cv2.COLOR_GRAY2BGR)
            superimposed = cv2.addWeighted(img_bgr, 0.6, heat_color, 0.4, 0)
            heatmap_b64 = to_base64_img_bgr(superimposed)
    except Exception:
        heatmap_b64 = None

    return jsonify({'label': label, 'probability': prob, 'threshold': threshold, 'heatmap': heatmap_b64})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
