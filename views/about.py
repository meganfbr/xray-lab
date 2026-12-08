from pathlib import Path
from io import BytesIO

import base64
import streamlit as st
import streamlit.components.v1 as components

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]

HERO_DIR = ROOT / "assets" / "hero"

CLASS_NAMES = [
    "Avulsion fracture",
    "Comminuted fracture",
    "Fracture Dislocation",
    "Greenstick fracture",
    "Hairline Fracture",
    "Impacted fracture",
    "Longitudinal fracture",
    "Oblique fracture",
    "Pathological fracture",
    "Spiral Fracture",
    "Normal"
]


# IMAGE PREPARATION

def prepare_hero_image(path):

    with Image.open(path) as img:

        image = img.convert("RGB")

        image = ImageOps.pad(
            image,
            (512, 512),
            method=Image.Resampling.LANCZOS,
            color="#141819"
        )

    return image

# NAVIGATION


def open_testing():

    st.session_state["page"] = "Testing"


# INTERACTIVE IMAGE COMPARISON


def image_to_base64(path):

    image = prepare_hero_image(path)

    buffer = BytesIO()

    image.save(buffer, format="PNG")

    return base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")


def render_image_comparison(original_path, gradcam_path):

    original = image_to_base64(original_path)
    gradcam = image_to_base64(gradcam_path)

    html = """
    <!DOCTYPE html>
    <html>
    <head>

        <meta name="viewport"
              content="width=device-width, initial-scale=1">

        <style>

            * {
                box-sizing: border-box;
            }

            body {
                margin: 0;
                padding: 0;
                background: transparent;
            }

            .comparison {
                position: relative;
                width: 100%;
                height: 390px;
                overflow: hidden;
                border-radius: 14px;
                background: #141819;
                touch-action: pan-y;
            }

            .comparison img {
                position: absolute;
                width: 100%;
                height: 100%;
                inset: 0;
                object-fit: contain;
                pointer-events: none;
                user-select: none;
            }

            .gradcam {
                clip-path: inset(0 0 0 50%);
            }

            .divider {
                position: absolute;
                top: 0;
                bottom: 0;
                left: 50%;
                width: 2px;
                background: white;
                transform: translateX(-50%);
                pointer-events: none;
            }

            .handle {
                position: absolute;
                left: 50%;
                top: 50%;
                transform: translate(-50%, -50%);
                width: 38px;
                height: 38px;
                background: white;
                color: #141819;
                border-radius: 50%;
                display: flex;
                align-items: center;
                justify-content: center;
                box-shadow: 0 2px 10px rgba(0,0,0,.25);
                pointer-events: none;
            }

            .slider {
                position: absolute;
                inset: 0;
                width: 100%;
                height: 100%;
                margin: 0;
                opacity: 0;
                cursor: ew-resize;
                z-index: 5;
            }

            .comparison:focus-within .handle {
                outline: 3px solid #6CC6BC;
            }

            @media (max-width: 480px) {
                .comparison {
                    height: 290px;
                }
            }

        </style>

    </head>

    <body>

        <div class="comparison">

            <img
                src="data:image/png;base64,ORIGINAL_IMAGE"
                alt="Citra X-ray asli">

            <img
                class="gradcam"
                id="gradcam"
                src="data:image/png;base64,GRADCAM_IMAGE"
                alt="Overlay Grad-CAM">

            <div class="divider" id="divider"></div>

            <div class="handle" id="handle">

                <svg width="23" height="23"
                     viewBox="0 0 24 24"
                     fill="none"
                     stroke="currentColor"
                     stroke-width="1.8"
                     stroke-linecap="round"
                     stroke-linejoin="round">

                    <path d="M9 6L3 12L9 18"/>
                    <path d="M15 6L21 12L15 18"/>

                </svg>

            </div>

            <input
                type="range"
                min="0"
                max="100"
                value="50"
                class="slider"
                id="slider"
                aria-label="Bandingkan X-ray dan Grad-CAM">

        </div>

        <script>

            const slider = document.getElementById("slider");
            const gradcam = document.getElementById("gradcam");
            const divider = document.getElementById("divider");
            const handle = document.getElementById("handle");

            function updateComparison(value) {

                gradcam.style.clipPath =
                    `inset(0 0 0 ${value}%)`;

                divider.style.left = value + "%";
                handle.style.left = value + "%";

            }

            slider.addEventListener("input", function() {

                updateComparison(this.value);

            });

            updateComparison(slider.value);

        </script>

    </body>
    </html>
    """

    html = html.replace(
        "ORIGINAL_IMAGE",
        original
    ).replace(
        "GRADCAM_IMAGE",
        gradcam
    )

    components.html(
        html,
        height=395,
        scrolling=False
    )


# ABOUT PAGE

def render():

    hero_xray = HERO_DIR / "xray_input.jpg"

    # Mendukung nama file sebelumnya
    if not hero_xray.is_file():
        hero_xray = HERO_DIR / "sampleheroGradCam.jpg"

    hero_gradcam = HERO_DIR / "gradcam_overlay.jpg"

    # CSS

    st.markdown(
        """
        <style>

        .about-eyebrow {
            color: #005B57;
            font-family: monospace;
            font-size: 12px;
            font-weight: 600;
            letter-spacing: 1.2px;
            margin-bottom: 18px;
        }

        .about-title {
            font-size: clamp(30px, 3.3vw, 48px);
            line-height: 1.12;
            font-weight: 750;
            letter-spacing: -1.5px;
            color: #191C1B;
            margin-bottom: 22px;
        }

        .about-desc {
            font-size: 16px;
            line-height: 1.8;
            color: #555B57;
            margin-bottom: 24px;
        }

        .about-image-label {
            background: #141819;
            color: #FFFFFF;
            font-size: 12px;
            padding: 13px 14px;
            border-radius: 8px;
            margin-bottom: 4px;
        }

        .about-image-note {
            font-size: 12px;
            line-height: 1.6;
            color: #727873;
            margin-top: 12px;
        }

        .about-step {
            background: #FFFFFF;
            border: 1px solid #D4D4CE;
            border-radius: 12px;
            padding: 24px;
            min-height: 190px;
            box-sizing: border-box;
        }

        .about-step-number {
            color: #005B57;
            font-size: 12px;
            font-family: monospace;
            margin-bottom: 15px;
        }

        .about-step h3 {
            font-size: 20px;
            font-weight: 700;
            color: #191C1B;
            margin-bottom: 12px;
        }

        .about-step p {
            font-size: 14px;
            line-height: 1.7;
            color: #555B57;
        }

        .about-source {
            background: #F1F0EB;
            border: 1px solid #D4D4CE;
            border-radius: 10px;
            padding: 20px;
            margin-bottom: 12px;
        }

        .about-source h4 {
            color: #191C1B;
            font-size: 16px;
            margin: 0 0 8px;
        }

        .about-source p {
            color: #555B57;
            font-size: 14px;
            line-height: 1.6;
            margin: 0;
        }

        .about-class {
            background: #FFFFFF;
            border: 1px solid #D4D4CE;
            border-radius: 7px;
            padding: 13px 15px;
            font-size: 14px;
            color: #191C1B;
            margin-bottom: 8px;
        }

        .about-class-normal {
            background: #D1E8E3;
            border: 1px solid #005B57;
            border-radius: 7px;
            padding: 13px 15px;
            color: #005B57;
            font-size: 14px;
            margin-bottom: 8px;
        }

        @media (max-width: 640px) {

            .about-title {
                font-size: 30px;
                letter-spacing: -0.8px;
            }

            .about-desc {
                font-size: 15px;
            }

            .about-step {
                min-height: auto;
                padding: 18px;
            }

        }

        </style>
        """,
        unsafe_allow_html=True
    )

    # SECTION 1 — HERO

    left, right = st.columns(
        [1.05, 1],
        gap="large"
    )

    with left:

        st.markdown(
            """
            <div class="about-eyebrow">
                TUGAS AKHIR · KLASIFIKASI CITRA MEDIS
            </div>

            <div class="about-title">
                Klasifikasi fraktur tulang X-ray
                dengan VGG16 &amp; Grad-CAM
            </div>

            <div class="about-desc">
                Penelitian ini mengembangkan sistem
                klasifikasi citra radiografi X-ray tulang
                berbasis transfer learning VGG16 untuk
                membedakan 10 jenis fraktur dan kondisi
                tulang normal.
                <br><br>
                Interpretasi visual melalui Grad-CAM dan
                eksplorasi feature map digunakan untuk
                membantu memahami wilayah citra yang
                mendukung prediksi serta representasi
                fitur internal model.
            </div>
            """,
            unsafe_allow_html=True
        )

        st.button(
            "Buka Testing",
            key="btn_about_to_testing",
            type="primary",
            on_click=open_testing
        )

    with right:
        if hero_xray.is_file() and hero_gradcam.is_file():

            render_image_comparison(
                hero_xray,
                hero_gradcam
            )

            st.caption(
                "Geser garis untuk membandingkan citra "
                "X-ray asli dengan visualisasi Grad-CAM."
            )

        else:

            st.info(
                "Gambar visualisasi belum tersedia."
            )

            # Grad-CAM
            with img_right:

                st.markdown(
                    """
                    <div class="about-image-label">
                        Overlay Grad-CAM
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                if hero_gradcam.is_file():

                    st.image(
                        prepare_hero_image(hero_gradcam),
                        width="stretch"
                    )

                else:

                    st.info(
                        "Gambar Grad-CAM belum tersedia."
                    )

            st.markdown(
                """
                <div class="about-image-note">
                    Contoh citra masukan dan visualisasi
                    Grad-CAM. Warna hangat menunjukkan
                    kontribusi positif yang relatif tinggi
                    terhadap skor kelas target.
                    Heatmap bukan penanda lokasi fraktur
                    yang tervalidasi.
                </div>
                """,
                unsafe_allow_html=True
            )

    st.divider()


    # SECTION 2 — PROCESSING FLOW


    st.header("Alur pemrosesan citra")

    st.write(
        "Setiap citra melewati validasi masukan, "
        "klasifikasi, dan interpretasi visual model."
    )

    steps = [

        (
            "Tahap 1",
            "CNN Validator",
            "Menyaring gambar yang diprediksi sebagai "
            "Non-X-ray sebelum diteruskan ke model "
            "klasifikasi."
        ),

        (
            "Tahap 2",
            "VGG16 Transfer Learning",
            "Mengekstraksi fitur menggunakan bobot "
            "pretrained ImageNet dengan Block 1–4 "
            "frozen dan Block 5 fine-tuned."
        ),

        (
            "Tahap 3",
            "Prediksi dan Grad-CAM",
            "Menghasilkan probabilitas 11 kelas, "
            "heatmap Grad-CAM, serta eksplorasi "
            "feature map Block 1–5."
        )
    ]

    columns = st.columns(3)

    for col, (number, title, desc) in zip(
        columns,
        steps
    ):

        with col:

            st.markdown(
                f"""
                <div class="about-step">
                    <div class="about-step-number">
                        {number}
                    </div>
                    <h3>{title}</h3>
                    <p>{desc}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.divider()


    # SECTION 3 — DATASET AND CLASSES


    source_col, class_col = st.columns(
        [0.85, 1.15],
        gap="large"
    )

    with source_col:

        st.header("Sumber dataset")

        st.write(
            "Dataset penelitian menggunakan dua "
            "sumber data publik."
        )

        st.markdown(
            """
            <div class="about-source">
                <h4>Bone Break Classification (Kaggle)</h4>
                <p>
                    Menyediakan 10 kelas jenis fraktur
                    tulang pada citra radiografi.
                </p>
            </div>

            <div class="about-source">
                <h4>Citra Normal (Roboflow)</h4>
                <p>
                    Melengkapi dataset dengan satu
                    kelas Normal atau tanpa fraktur.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with class_col:

        st.header("10 kelas fraktur + 1 kelas Normal")

        class_left, class_right = st.columns(2)

        for i, class_name in enumerate(
            CLASS_NAMES[:-1]
        ):

            target_col = (
                class_left if i % 2 == 0
                else class_right
            )

            with target_col:

                st.markdown(
                    f"""
                    <div class="about-class">
                        {i + 1}. {class_name}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        st.markdown(
            """
            <div class="about-class-normal">
                11. Normal (Tanpa fraktur)
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()

    # SECTION 4 — RESEARCH INFORMATION

    st.header("Konfigurasi penelitian")

    m1, m2, m3, m4 = st.columns(4)

    m1.metric("Arsitektur", "VGG16")
    m2.metric("Input model", "256 × 256")
    m3.metric("Jumlah kelas", "11")
    m4.metric("Fine-tuning", "Block 5")

    st.subheader("Ruang lingkup dan keterbatasan")

    st.write(
        "Aplikasi ini merupakan prototipe penelitian "
        "untuk demonstrasi klasifikasi citra X-ray "
        "dan interpretasi model deep learning. "
        "Evaluasi independen model masih diperlukan "
        "sebelum penerapan klinis."
    )

    st.caption(
        "X-ray Lab · Prototipe penelitian · "
        "Bukan alat diagnosis klinis"
    )
