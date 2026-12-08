import numpy as np
import streamlit as st
from PIL import Image
from services.inference import MODEL, load_model, preprocess_vgg16


def backbone(model):
    import tensorflow as tf
    try:
        model.get_layer('block5_conv3')
        return model
    except ValueError:
        for layer in model.layers:
            if isinstance(layer, tf.keras.Model):
                try:
                    layer.get_layer('block5_conv3')
                    return layer
                except ValueError:
                    continue
    raise ValueError('Layer VGG16 block5_conv3 tidak ditemukan.')


@st.cache_resource
def gradcam_graph():
    import tensorflow as tf
    model = load_model(MODEL)
    base = backbone(model)
    dense = model.layers[-1]
    if not isinstance(dense, tf.keras.layers.Dense) or dense.units != 11:
        raise ValueError('Output Dense 11 tidak ditemukan.')
    if base is model:
        graph = tf.keras.Model(model.inputs, [model.get_layer('block5_conv3').output, dense.input])
        return graph, [], dense
    graph = tf.keras.Model(base.inputs, [base.get_layer('block5_conv3').output, base.output])
    tail = model.layers[model.layers.index(base)+1:-1]
    if not all(isinstance(l, (tf.keras.layers.GlobalAveragePooling2D, tf.keras.layers.Dense, tf.keras.layers.BatchNormalization, tf.keras.layers.Dropout)) for l in tail):
        raise ValueError('Classification head bertingkat tidak sesuai arsitektur yang didukung.')
    return graph, tail, dense


def gradcam(image, class_id, expected_probs):
    import tensorflow as tf
    graph, tail, dense = gradcam_graph()
    x = tf.convert_to_tensor(preprocess_vgg16(image))
    with tf.GradientTape() as tape:
        tape.watch(x)
        conv, features = graph(x, training=False)
        for layer in tail:
            features = layer(features, training=False)
        logits = tf.linalg.matmul(features, dense.kernel)
        if dense.use_bias:
            logits = logits + dense.bias
        score = logits[:, int(class_id)]
    probs = tf.nn.softmax(logits, axis=-1).numpy()[0]
    if not np.allclose(probs, expected_probs, atol=1e-5, rtol=1e-4):
        raise ValueError('Skor graph Grad-CAM tidak konsisten dengan prediksi model.')
    grads = tape.gradient(score, conv)
    if grads is None:
        raise ValueError('Gradient tidak terhubung dengan feature map.')
    weights = tf.reduce_mean(grads, axis=(1,2))
    heat = tf.nn.relu(tf.reduce_sum(conv * weights[:,None,None,:], axis=-1))[0].numpy()
    if not np.isfinite(heat).all():
        raise ValueError('Heatmap mengandung nilai tidak valid.')
    peak = float(heat.max())
    return heat / peak if peak > 0 else np.zeros_like(heat), peak > 0


def display_images(image, heat, alpha):
    # Same 256x256 coordinate system as model input.
    import tensorflow as tf
    rgb = tf.image.resize(np.asarray(image.convert('RGB'), dtype=np.float32), (256,256), method='bilinear').numpy()
    rgb = np.clip(rgb,0,255).astype(np.uint8)
    h = np.asarray(Image.fromarray(heat.astype(np.float32)).resize((256,256), Image.Resampling.BILINEAR)).clip(0,1)
    # Simple blue-green-yellow-red palette without extra packages.
    stops = np.array([[0,0,120],[0,130,255],[0,220,130],[255,230,0],[220,0,0]])
    color = np.stack([np.interp(h,np.linspace(0,1,5),stops[:,i]) for i in range(3)],axis=-1)
    mix = alpha*h[...,None]
    overlay = np.clip(rgb*(1-mix)+color*mix,0,255).astype(np.uint8)
    return rgb, color.astype(np.uint8), overlay


@st.cache_resource
def imagenet_base():
    from tensorflow.keras.applications import VGG16
    return VGG16(weights='imagenet', include_top=False, input_shape=(256,256,3))


def feature_pair(image, layer_name, channel):
    import tensorflow as tf
    final = backbone(load_model(MODEL))
    before = imagenet_base()
    x = preprocess_vgg16(image)
    maps = []
    for base in (before, final):
        graph = tf.keras.Model(base.inputs, base.get_layer(layer_name).output)
        activation = graph(x, training=False)[0,:,:,channel].numpy()
        if not np.isfinite(activation).all():
            raise ValueError('Aktivasi tidak finite.')
        maps.append(activation)
    lo = min(float(m.min()) for m in maps); hi = max(float(m.max()) for m in maps)
    previews = [np.clip((m-lo)/max(hi-lo,1e-12)*255,0,255).astype(np.uint8) for m in maps]
    return previews, float(np.max(np.abs(maps[0]-maps[1]))), maps[0].shape, lo, hi
