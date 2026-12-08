from pathlib import Path
import json
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models/VGG16_Transfer_Learning_Final.keras'
FILTER = ROOT / 'models/model1_xray_filterCNN.keras'
CONFIG = ROOT / 'config'
EVAL = ROOT / 'evaluation'
CLASSES = ['Avulsion fracture', 'Comminuted fracture', 'Fracture Dislocation',
           'Greenstick fracture', 'Hairline Fracture', 'Impacted fracture',
           'Longitudinal fracture', 'Normal', 'Oblique fracture',
           'Pathological fracture', 'Spiral Fracture']

@st.cache_resource
def load_model(path):
    import tensorflow as tf
    return tf.keras.models.load_model(str(path), compile=False)

def read_labels(path):
    labels = json.loads(path.read_text(encoding='utf-8'))
    if isinstance(labels, dict):
        labels = [labels[str(i)] for i in range(len(labels))]
    if not isinstance(labels, list) or not all(isinstance(x, str) for x in labels):
        raise ValueError('Format label harus berupa daftar nama kelas.')
    return labels

def preprocess_vgg16(image):
    import tensorflow as tf
    from tensorflow.keras.applications.vgg16 import preprocess_input
    rgb = np.asarray(image.convert('RGB'), dtype=np.float32)
    resized = tf.image.resize(rgb, (256, 256), method='bilinear').numpy()
    return np.expand_dims(preprocess_input(resized), axis=0)

def preprocess_filter(image):
    rgb = image.convert('RGB').resize((224, 224))
    return np.expand_dims(np.asarray(rgb, dtype=np.float32) / 255.0, axis=0)

def predict(model, batch, n):
    p = np.asarray(model(batch, training=False))[0]
    if p.shape != (n,) or not np.isfinite(p).all() or np.any(p < 0) or not np.isclose(p.sum(), 1, atol=1e-4):
        raise ValueError(f'Output model harus berupa {n} probabilitas Softmax.')
    return p


def analyze(image):
    filter_labels = read_labels(CONFIG / 'class_names_model1.json')
    if filter_labels != ['Non Xray', 'Xray']:
        raise ValueError('Urutan label CNN tidak sesuai konfigurasi.')
    labels = read_labels(CONFIG / 'class_names.json')
    if labels != CLASSES:
        raise ValueError('Urutan label VGG16 tidak sesuai konfigurasi.')
    fp = predict(load_model(FILTER), preprocess_filter(image), 2)
    idx = int(np.argmax(fp))
    result = {'accepted': idx == 1, 'filter_score': float(fp[1])}
    if result['accepted']:
        result['probs'] = predict(load_model(MODEL), preprocess_vgg16(image), len(labels))
    return result
