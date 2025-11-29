# src/streamlit_app.py
import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf
import os
import cv2

MODEL_PATH = os.path.join('models', 'best_model.keras')
IMG_SIZE = 150

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

st.title('Détection de Pneumonie — Démo')
uploaded = st.file_uploader('Chargez une radiographie (X-ray)', type=['jpg', 'jpeg', 'png'])

threshold = st.slider('Seuil de décision', 0.0, 1.0, 0.696, 0.01)

if uploaded:
    image = Image.open(uploaded).convert('L')
    st.image(image, caption='Image téléchargée', use_column_width=True)
    img = image.resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img).astype('float32') / 255.0
    arr = arr.reshape(1, IMG_SIZE, IMG_SIZE, 1)
    prob = float(model.predict(arr)[0][0])
    label = 'PNEUMONIA' if prob >= threshold else 'NORMAL'
    st.markdown(f'**Prédiction :** {label}')
    st.markdown(f'**Probabilité :** {prob:.4f}')
    st.markdown(f'**Seuil utilisé :** {threshold:.3f}')

    if st.button('Afficher Grad-CAM'):
        # simple Grad-CAM
        from tensorflow.keras.models import Model
        img_arr = np.array(image.resize((IMG_SIZE, IMG_SIZE))).astype('float32')/255.0
        tensor = img_arr.reshape(1, IMG_SIZE, IMG_SIZE, 1).astype('float32')
        last_conv = None
        for layer in reversed(model.layers):
            if hasattr(layer, 'output') and len(layer.output_shape) == 4:
                last_conv = layer.name
                break
        if last_conv is None:
            st.write('Pas de couche conv trouvée pour Grad-CAM')
        else:
            grad_model = Model([model.inputs], [model.get_layer(last_conv).output, model.output])
            with tf.GradientTape() as tape:
                conv_outputs, predictions = grad_model(tensor)
                loss = predictions[:, 0]
            grads = tape.gradient(loss, conv_outputs)
            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
            conv_outputs = conv_outputs[0]
            heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
            heatmap = tf.squeeze(heatmap)
            heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
            heatmap = cv2.resize(heatmap.numpy(), (IMG_SIZE, IMG_SIZE))
            heat = np.uint8(255 * heatmap)
            heat_color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
            img_bgr = cv2.cvtColor((img_arr*255).astype('uint8'), cv2.COLOR_GRAY2BGR)
            superimposed = cv2.addWeighted(img_bgr, 0.6, heat_color, 0.4, 0)
            st.image(superimposed, channels='BGR', caption='Grad-CAM', use_column_width=True)
