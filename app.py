from pathlib import Path
from io import BytesIO

import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas


MODEL_PATH = Path(__file__).with_name("digit_model.joblib")

st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --ink: #17213d;
        --muted: #71809c;
        --blue: #4778f5;
        --purple: #8458ed;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 9% 1%, rgba(119, 161, 255, .16), transparent 34%),
            radial-gradient(ellipse at 93% 8%, rgba(180, 139, 255, .14), transparent 30%),
            #f7f9ff;
        color: var(--ink);
        font-family: 'DM Sans', sans-serif;
    }
    .block-container { max-width: 1160px; padding-top: 2rem; padding-bottom: 3rem; }
    h1, h2, h3, p, label { font-family: 'DM Sans', sans-serif; }
    .hero { text-align: center; padding: 1.1rem 0 1.7rem; }
    .eyebrow {
        display: inline-block; padding: .42rem .85rem; border-radius: 999px;
        color: #5e56bc; background: rgba(130, 113, 255, .10);
        font-size: .76rem; font-weight: 700; letter-spacing: .11em; text-transform: uppercase;
    }
    .hero h1 {
        margin: .85rem 0 .45rem; font-family: 'Manrope', sans-serif;
        font-size: clamp(2.1rem, 5vw, 3.55rem); line-height: 1.12; font-weight: 800;
        letter-spacing: -.055em; color: #273558;
        background: linear-gradient(100deg, #4078ef 10%, #7658eb 56%, #aa62de 90%);
        -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent;
        background-size: 180% auto; animation: title-shift 5s ease-in-out infinite alternate;
    }
    .hero p { color: var(--muted); font-size: 1.02rem; margin: 0; }
    @keyframes title-shift { from { background-position: 0% center; } to { background-position: 100% center; } }
    .panel {
        background: rgba(255,255,255,.92); border: 1px solid #e8ecf7;
        border-radius: 20px; padding: 1.25rem 1.35rem;
        box-shadow: 0 12px 35px rgba(55, 75, 130, .07);
        transition: transform .22s ease, box-shadow .22s ease;
    }
    .panel:hover { transform: translateY(-2px); box-shadow: 0 16px 38px rgba(55,75,130,.11); }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: #e8ecf7; border-radius: 20px;
        box-shadow: 0 12px 35px rgba(55, 75, 130, .07);
        background: rgba(255,255,255,.92);
        transition: transform .22s ease, box-shadow .22s ease;
    }
    [data-testid="stVerticalBlockBorderWrapper"]:hover {
        transform: translateY(-2px); box-shadow: 0 16px 38px rgba(55,75,130,.11);
    }
    .panel-title { color: #263553; font-size: 1.08rem; font-weight: 700; margin: 0 0 .25rem; }
    .panel-help { color: var(--muted); font-size: .88rem; margin: 0 0 1rem; }
    .result-card {
        display: flex; flex-direction: column; align-items: center; justify-content: center;
        min-height: 255px; margin: .65rem 0 1rem; border-radius: 17px;
        border: 1px dashed #d8def0; background: linear-gradient(145deg, #f8faff, #f5f2ff);
        color: #8792aa; text-align: center;
    }
    .result-card.ready { border: 1px solid #e8e7ff; animation: pop-in .42s ease both; }
    .digit {
        font-family: 'Manrope', sans-serif; font-size: 6rem; line-height: 1;
        font-weight: 800; letter-spacing: -.07em;
        background: linear-gradient(140deg, #4479f1, #8b5bea);
        -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent;
    }
    .result-label { color: #687694; font-size: .9rem; margin-top: .5rem; }
    @keyframes pop-in { from { opacity: 0; transform: scale(.94) translateY(8px); } to { opacity: 1; transform: scale(1) translateY(0); } }
    .stButton > button {
        border-radius: 11px; min-height: 2.8rem; font-weight: 700;
        transition: transform .18s ease, box-shadow .18s ease, background .18s ease;
    }
    .stButton > button:hover { transform: translateY(-2px); box-shadow: 0 7px 17px rgba(79,106,210,.16); }
    .stButton > button[kind="primary"] {
        color: white; border: 0;
        background: linear-gradient(105deg, #4779f2, #8058e9);
    }
    .stButton > button[kind="primary"]:hover { background: linear-gradient(105deg, #386be8, #7048db); }
    [data-testid="stFileUploader"] { padding: .65rem; border-radius: 12px; background: #fafbff; }
    .tip {
        color: #73809b; font-size: .82rem; padding: .75rem .9rem;
        border-radius: 10px; background: #f5f7fd; margin-top: .65rem;
    }
    .footer { color: #8a94aa; text-align: center; font-size: .8rem; padding: 1.4rem 0 .25rem; }
    [data-testid="stProgressBar"] > div > div { background: linear-gradient(90deg, #4779f2, #8858e8); }
    @media (max-width: 700px) {
        .block-container { padding: 1.2rem 1rem 2rem; }
        .hero { padding: .45rem 0 1.2rem; }
        .panel { padding: 1rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model():
    import joblib

    return joblib.load(MODEL_PATH)


def prepare_image(image: Image.Image) -> np.ndarray:
    """Convert a drawing or uploaded image into a centered MNIST-style 28x28 input."""
    grayscale = ImageOps.grayscale(image)
    grayscale.thumbnail((280, 280))
    pixels = np.asarray(grayscale, dtype=np.uint8)

    if float(pixels.mean()) > 127:
        pixels = 255 - pixels

    mask = pixels > 24
    if not mask.any():
        return np.zeros((1, 28 * 28), dtype=np.float32)

    ys, xs = np.where(mask)
    cropped = Image.fromarray(pixels[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    cropped.thumbnail((20, 20), Image.Resampling.LANCZOS)

    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(cropped, ((28 - cropped.width) // 2, (28 - cropped.height) // 2))
    normalized = np.asarray(canvas, dtype=np.float32) / 255.0
    return normalized.reshape(1, 28 * 28)


def predict(image: Image.Image) -> tuple[int, float]:
    model = get_model()
    probabilities = model.predict_proba(prepare_image(image))[0]
    best_index = int(np.argmax(probabilities))
    digit = int(model.classes_[best_index])
    return digit, float(probabilities[best_index])


st.markdown(
    """
    <div class="hero">
      <span class="eyebrow">Deep Learning · MNIST</span>
      <h1>Handwritten Digit Recognition</h1>
      <p>Draw a digit or upload an image and let a small CNN take its best guess.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not MODEL_PATH.exists():
    st.info("Your interface is ready. Train the MNIST model once to enable predictions.")
    st.code("python train_model.py", language="powershell")

draw_column, result_column = st.columns([1.12, 0.88], gap="large")

with draw_column, st.container(border=True):
    st.markdown(
        '<div class="panel-title">01 &nbsp; Draw your digit</div>'
        '<p class="panel-help">Use your mouse, trackpad, or finger to draw a single digit.</p>',
        unsafe_allow_html=True,
    )
    if "canvas_version" not in st.session_state:
        st.session_state.canvas_version = 0
    drawing = st_canvas(
        fill_color="rgba(255, 255, 255, 0)",
        stroke_width=16,
        stroke_color="#ffffff",
        background_color="#000000",
        height=300,
        width=320,
        drawing_mode="freedraw",
        key=f"digit_canvas_{st.session_state.canvas_version}",
        display_toolbar=False,
    )
    st.markdown(
        '<div class="tip">Tip: Make the digit large and centered. Drawing works best with one clear stroke shape.</div>',
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:.9rem'></div>", unsafe_allow_html=True)
    st.markdown('<div class="panel-title">02 &nbsp; Or upload an image</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Choose a handwritten digit image",
        type=["png", "jpg", "jpeg", "bmp"],
        help="For best results, upload a clear image containing one digit.",
        label_visibility="collapsed",
    )
    if uploaded_file is not None:
        st.image(uploaded_file, caption="Image ready to recognize", width=180)

with result_column, st.container(border=True):
    st.markdown(
        '<div class="panel-title">03 &nbsp; Recognition</div>'
        '<p class="panel-help">Your prediction and model confidence will appear here.</p>',
        unsafe_allow_html=True,
    )
    result = st.session_state.get("prediction_result")
    if result:
        st.markdown(
            f'<div class="result-card ready"><div class="digit">{result[0]}</div>'
            f'<div class="result-label">Recognized digit</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(f"**Confidence** · {result[1] * 100:.1f}%")
        st.progress(result[1])
        st.success(f"Digit {result[0]} recognized!")
    else:
        st.markdown(
            '<div class="result-card"><div style="font-size:2.2rem">✦</div>'
            '<div style="font-weight:600;margin-top:.7rem">Your result will appear here</div>'
            '<div class="result-label">Ready when you are</div></div>',
            unsafe_allow_html=True,
        )
    predict_button = st.button("✨  Predict Digit", type="primary", use_container_width=True)
    clear_button = st.button("Clear Canvas", use_container_width=True)

if clear_button:
    st.session_state.canvas_version += 1
    st.session_state.pop("prediction_result", None)
    st.rerun()

if predict_button:
    if not MODEL_PATH.exists():
        st.error("Model file not found. Train it first with `python train_model.py`.")
    elif uploaded_file is not None:
        try:
            image_bytes = BytesIO(uploaded_file.getvalue())
            image = Image.open(image_bytes).convert("RGB")
        except (OSError, ValueError) as error:
            st.error(f"Could not read that image: {error}")
        else:
            with st.spinner("Analyzing your image..."):
                try:
                    st.session_state.prediction_result = predict(image)
                except (ImportError, OSError, ValueError) as error:
                    st.error(f"Could not load or run the prediction model: {error}")
                else:
                    st.rerun()
    elif drawing.image_data is not None and np.any(drawing.image_data[:, :, :3] > 200):
        with st.spinner("Analyzing your drawing..."):
            try:
                st.session_state.prediction_result = predict(
                    Image.fromarray(drawing.image_data.astype("uint8"))
                )
            except (ImportError, OSError, ValueError) as error:
                st.error(f"Could not load or run the prediction model: {error}")
            else:
                st.rerun()
    else:
        st.warning("Draw a digit or upload an image before predicting.")

st.markdown(
    '<div class="footer">A simple CNN trained on the classic MNIST handwritten digit dataset.</div>',
    unsafe_allow_html=True,
)
