import io
import hashlib
from html import escape
import numpy as np
import streamlit as st
from PIL import Image
from services.inference import ROOT, MODEL, FILTER, CLASSES, analyze
from services.explainability import gradcam, display_images
from services.feature_explorer import render_explorer


def reset():
    st.session_state.pop('attempted_image', None)
    st.session_state.pop('analysis_error', None)
    st.session_state.pop('analysis_result',None)
    st.session_state.pop('analysis_image',None)
    st.session_state.pop('analysis_name',None)
    st.session_state.pop('analysis_key',None)
    for key in ('cam_key','cam_data','cam_target','cam_alpha','feature_key','feature_data'):
        st.session_state.pop(key,None)
    st.session_state.pop('selected_sample_class', None)
    st.session_state.pop('analysis_sample_class', None)
    st.session_state.upload_version=st.session_state.get('upload_version',0)+1


def open_image(raw):
    if len(raw)>10*1024*1024:
        raise ValueError('Ukuran file melebihi 10 MB.')
    with Image.open(io.BytesIO(raw)) as im:
        if im.format not in ('JPEG','PNG'):
            raise ValueError('Gunakan file JPG atau PNG.')
        if im.width*im.height>25_000_000:
            raise ValueError('Resolusi gambar terlalu besar (maksimum 25 megapiksel).')
        return im.convert('RGB')


SAMPLES_DIR = ROOT / 'assets' / 'samples'
ALLOWED_EXTENSIONS = {'.jpg', '.jpeg', '.png'}


def get_sample_map():
    samples = {}
    for name in CLASSES:
        folder = SAMPLES_DIR / name
        if folder.is_dir():
            files = sorted(p for p in folder.iterdir()
                           if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS)
            if files:
                samples[name] = files[0]
    return samples


def clear_analysis():
    st.session_state.pop('attempted_image', None)
    st.session_state.pop('analysis_error', None)
    for key in ('analysis_result', 'analysis_image', 'analysis_name',
                'analysis_key', 'analysis_sample_class', 'cam_key', 'cam_data',
                'cam_target', 'cam_alpha', 'feature_key', 'feature_data'):
        st.session_state.pop(key, None)


def select_sample(name):
    clear_analysis()
    st.session_state.selected_sample_class = name
    # Reset uploader by changing its widget key, not its value.
    st.session_state.upload_version = st.session_state.get('upload_version', 0) + 1


def upload_changed():
    clear_analysis()
    st.session_state.pop('selected_sample_class', None)


def render_sample_card(name, samples):
    path = samples.get(name)
    with st.container(border=True):
        thumb, details = st.columns([1, 2], vertical_alignment='center')
        with thumb:
            if path:
                try:
                    image = open_image(path.read_bytes())
                    image.thumbnail((96, 96), Image.Resampling.LANCZOS)
                    st.image(image, width='stretch')
                except Exception:
                    st.caption('Citra tidak terbaca')
            else:
                st.caption('Belum ada citra')
        with details:
            active = st.session_state.get('selected_sample_class') == name
            st.button(name, key=f'sample_{CLASSES.index(name)}',
                      type='primary' if active else 'secondary',
                      width='stretch', disabled=path is None,
                      on_click=select_sample, args=(name,))
            if path:
                st.caption('Terpilih' if active else path.name)


def render_sample_gallery(samples):
    st.markdown('**Contoh citra · 11 kelas**')
    st.caption(f'{len(samples)}/11 kelas tersedia · Pilih contoh untuk dianalisis.')
    if len(samples) < len(CLASSES):
        st.caption('Folder yang belum berisi JPG/PNG: ' + ', '.join(n for n in CLASSES if n not in samples))
    order = [n for n in CLASSES if n != 'Normal']
    for offset in range(0, len(order), 2):
        for col, name in zip(st.columns(2), order[offset:offset+2]):
            with col:
                render_sample_card(name, samples)
    render_sample_card('Normal', samples)
    st.caption('Contoh dataset untuk demonstrasi, bukan pengujian independen.')


@st.dialog("Silakan unggah gambar X-ray", width="small", dismissible=False)
def show_invalid_xray():
    st.html("""
    <div style="display:flex;justify-content:center;margin:8px 0 20px">
      <div style="width:64px;height:64px;border-radius:50%;background:#FCECEA;color:#B64238;display:grid;place-items:center">
        <svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <circle cx="12" cy="12" r="9"/><path d="M12 7v6m0 4h.01"/>
        </svg>
      </div>
    </div>
    """)
    st.write("Gambar tidak dikenali sebagai citra X-ray. Silakan unggah citra radiografi tulang untuk melanjutkan.")
    if st.button("Pilih gambar lain", type="primary", width="stretch", key="invalid_xray_retry"):
        reset()
        st.rerun()


def render():
    missing = [p.name for p in (MODEL, FILTER) if not p.is_file()]
    if missing:
        a, b = st.columns(2, gap='large')
        with a:
            st.markdown('<div class="eyebrow">STATUS INFERENSI · BELUM AKTIF</div>', unsafe_allow_html=True)
            st.title('Model belum aktif')
            st.warning('File belum tersedia: ' + ', '.join(missing))
        with b:
            st.markdown('<div class="dark-panel"><h3>Model tidak tersedia</h3><p>Inferensi tidak dapat dijalankan.</p></div>', unsafe_allow_html=True)
        return
    if st.session_state.get('analysis_result', {}).get('accepted'):
        render_result()
        return
    left, right = st.columns([0.85, 1.15], gap='large')
    with left:
        st.markdown('<div class="eyebrow">DEMO KLASIFIKASI VGG16</div>', unsafe_allow_html=True)
        st.title('Uji citra X-ray tulang')
        st.write('Unggah citra radiografi tulang berformat JPG atau PNG, atau pilih contoh dari dataset. Analisis berjalan otomatis.')
        st.divider()
        st.markdown('**Tahap pemeriksaan otomatis**')
        st.write('1. Validasi citra X-ray (CNN) → 2. Klasifikasi VGG16 → 3. Interpretasi Grad-CAM dan eksplorasi feature map.')
        st.caption('Gunakan hanya gambar tanpa identitas pasien. Hasil bukan diagnosis medis.')
    with right:
        with st.container(border=True):
            samples = get_sample_map()
            uploaded = st.file_uploader('Unggah citra X-ray tulang',
                type=['jpg', 'jpeg', 'png'],
                key=f"upload_{st.session_state.get('upload_version', 0)}",
                on_change=upload_changed)
            image = None
            raw = None
            filename = None
            sample_class = None
            try:
                if uploaded is not None:
                    raw = uploaded.getvalue()
                    filename = uploaded.name
                else:
                    sample_class = st.session_state.get('selected_sample_class')
                    path = samples.get(sample_class)
                    if path is not None:
                        raw = path.read_bytes()
                        filename = path.name
                    elif sample_class is not None:
                        st.warning('Contoh yang dipilih sudah tidak tersedia.')
                if raw is not None:
                    image = open_image(raw)
                    st.image(image, caption=f'{filename} · {image.width} × {image.height} px', width='stretch')
                    if sample_class is not None:
                        st.caption('Label dataset: ' + sample_class)
                    else:
                        st.caption('Sumber: unggahan pengguna')
            except Exception as e:
                st.error(f'Gambar tidak dapat dibaca: {e}')
            if image is not None:
                image_key = (hashlib.sha256(raw).hexdigest(), filename, sample_class)
                if st.session_state.get('attempted_image') != image_key:
                    clear_analysis()
                    st.session_state.attempted_image = image_key
                    try:
                        with st.spinner('Memvalidasi citra dan menjalankan klasifikasi...'):
                            result = analyze(image)
                        st.session_state.analysis_result = result
                        st.session_state.analysis_key = image_key[0]
                        st.session_state.analysis_image = image
                        st.session_state.analysis_name = filename
                        st.session_state.analysis_sample_class = sample_class
                    except Exception as e:
                        st.session_state.analysis_error = str(e)
                    else:
                        st.session_state.pop('analysis_error', None)
                        if result['accepted']:
                            st.rerun()
                result = st.session_state.get('analysis_result', {})
                if result and not result['accepted']:
                    show_invalid_xray()
                elif st.session_state.get('analysis_error'):
                    st.error('Inferensi gagal: ' + st.session_state.analysis_error)
                    st.button('Coba lagi', key='retry_inference', on_click=clear_analysis)
            st.divider()
            render_sample_gallery(samples)


def render_result():
    r=st.session_state.analysis_result
    p=r['probs']; idx=int(np.argmax(p))
    a,b=st.columns([3,1],vertical_alignment='bottom')
    with a:
        st.markdown('<div class="eyebrow">INFERENSI AKTUAL </div>',unsafe_allow_html=True)
        st.title('Hasil klasifikasi & Grad-CAM')
        st.caption(st.session_state.analysis_name)
        sample_class = st.session_state.get('analysis_sample_class')
        if sample_class is not None:
            st.caption(f'Contoh dataset · Label dataset: {sample_class}')
        else:
            st.caption('Sumber: unggahan pengguna')
    with b:
        st.button('Ganti gambar',on_click=reset,width='stretch')
    st.divider()
    left,right=st.columns([1.7,1],gap='large')
    with right:
        with st.container(border=True):
            st.caption('SKOR MODEL')
            st.markdown(f'<div class="eyebrow">Prediksi utama</div><div class="score-title">{escape(CLASSES[idx])}</div><div class="score">{p[idx]:.2%}</div>',unsafe_allow_html=True)
            st.divider()
            st.markdown('**Tiga skor teratas**')
            for i in np.argsort(-p,kind='stable')[:3]:
                st.write(f'{CLASSES[i]} — {p[i]:.2%}')
                st.progress(float(p[i]))
            with st.expander('Lihat semua kelas'):
                for i in np.argsort(-p,kind='stable'):
                    st.write(f'{CLASSES[i]} — {p[i]:.2%}')
            st.caption('Skor Softmax, bukan kepastian diagnosis.')
    with left:
        st.subheader('Area yang berkontribusi pada prediksi')
        target = st.selectbox('Kelas yang disorot', list(range(len(CLASSES))), index=idx,
                              format_func=lambda i: f'{CLASSES[i]} ({p[i]:.2%})', key='cam_target')
        alpha = st.slider('Intensitas maksimum overlay', 0, 100, 65, key='cam_alpha') / 100
        try:
            cache_key = (st.session_state.analysis_key, target)
            if st.session_state.get('cam_key') != cache_key:
                with st.spinner('Menghitung gradient Grad-CAM...'):
                    st.session_state.cam_data = gradcam(st.session_state.analysis_image, target, p)
                    st.session_state.cam_key = cache_key
            heat, positive = st.session_state.cam_data
            rgb, colors, overlay = display_images(st.session_state.analysis_image, heat, alpha)
            original, cam = st.columns(2)
            with original:
                st.markdown('<div class="panel-label">Input model · 256 × 256</div>', unsafe_allow_html=True)
                st.image(rgb, width='stretch')
            with cam:
                st.markdown('<div class="panel-label">Overlay Grad-CAM</div>', unsafe_allow_html=True)
                st.image(overlay, width='stretch')
            if positive:
                with st.expander('Lihat heatmap tanpa overlay'):
                    st.image(colors, width=256)
            else:
                st.warning('Tidak ditemukan kontribusi positif untuk kelas ini. Overlay tidak diberi warna.')
            st.caption(f'Target: {CLASSES[target]} · block5_conv3 · skor sebelum Softmax. Heatmap bukan penanda lokasi fraktur yang tervalidasi.')
        except Exception as e:
            st.image(st.session_state.analysis_image, caption='Citra asli', width='stretch')
            st.error(f'Grad-CAM belum dapat dihitung: {e}')
    st.divider()
    render_explorer(st.session_state.analysis_image, st.session_state.analysis_key)
