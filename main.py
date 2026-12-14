"""AquaVision - Streamlit Web App

รัน:  streamlit run main.py
"""
import hashlib

import cv2
import pandas as pd
import streamlit as st
from PIL import Image

from descriptions import (CLAHE_INFO, COLOR_INFO, COLOR_LABELS, COLOR_STRENGTH_INFO, DENOISE_INFO,
                          GAMMA_INFO, SHARPEN_INFO, explain_pipeline)
from auto_tune import TuneParams, load_params, recommend
from evaluation import evaluate_all
from image_processing import (METHODS, PipelineConfig, bgr2rgb, encode_png,
                              load_image_bytes, run_battle, run_pipeline)
from visualization import plot_rgb_histogram

try:
    from streamlit_image_comparison import image_comparison

    HAS_COMPARE = True
except ImportError:  # ยังไม่ได้ติดตั้งไลบรารีเสริม จะใช้การแสดงภาพ 2 คอลัมน์แทน
    HAS_COMPARE = False

st.set_page_config(page_title="AquaVision", page_icon="🌊", layout="wide")

# ---------- สไตล์ ----------
# โทนสี: น้ำลึก #0B2A33 (ตัวอักษร) / ทีล #0E7C86 (หลัก) / ผิวน้ำ #F4F8F8 (พื้น) / เส้นขอบ #D5E4E4
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Thai:wght@400;500;600&display=swap');
.stApp, h1, h2, h3, h4, h5, h6 { font-family: 'IBM Plex Sans Thai', 'Noto Sans Thai', system-ui, sans-serif; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 2.2rem; max-width: 1280px; }

.av-hero { margin-bottom: 1.2rem; padding-bottom: 1rem; border-bottom: 1px solid #D5E4E4; }
.av-hero .mark { font-size: 2.1rem; font-weight: 600; letter-spacing: -0.01em; color: #0B2A33; line-height: 1.15; }
.av-hero .mark::after { content: ""; display: block; width: 44px; height: 4px; margin-top: .45rem;
                        border-radius: 2px; background: #0E7C86; }
.av-hero .sub { margin-top: .6rem; color: #4A6A70; font-size: 1rem; }

[data-testid="stSidebar"] { border-right: 1px solid #D5E4E4; }
[data-testid="stSidebar"] .brand { font-size: 1.25rem; font-weight: 600; color: #0B2A33; margin-bottom: .1rem; }
[data-testid="stSidebar"] h3 { font-size: .95rem; font-weight: 600; margin: 1.2rem 0 .2rem 0; color: #0B2A33; }

[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #D5E4E4; border-left: 4px solid #0E7C86;
                           border-radius: 8px; padding: .7rem 1rem; }
[data-testid="stMetricLabel"] p { color: #4A6A70; font-size: .85rem; }

.stTabs [data-baseweb="tab-list"] { gap: .4rem; border-bottom: 1px solid #D5E4E4; }
.stTabs [data-baseweb="tab"] { font-weight: 500; padding: .55rem 1rem; }

[data-testid="stImage"] img { border-radius: 8px; }
[data-testid="stCaptionContainer"] { color: #4A6A70; }

.av-empty { background: #FFFFFF; border: 1px dashed #9CBFC3; border-radius: 12px; padding: 1.6rem 1.8rem; max-width: 640px; }
.av-empty h3 { margin: 0 0 .4rem 0; color: #0B2A33; }
.av-empty p, .av-empty li { color: #3B5A60; line-height: 1.7; }
.av-chip { display: inline-block; padding: .25rem .75rem; border-radius: 999px; font-size: .85rem;
           font-weight: 500; margin-bottom: .6rem; }
.av-chip.auto { background: #D9EFEF; color: #075A62; }
.av-chip.manual { background: #F1E9D6; color: #6B5214; }
.av-step { padding: .55rem .9rem; margin-bottom: .45rem; border-radius: 8px; background: #FFFFFF; border: 1px solid #D5E4E4; }
.av-step.off { background: transparent; border-style: dashed; color: #7C9499; }
.av-step b { color: #0B2A33; }
.av-step.off b { color: #7C9499; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------- ตัวช่วยแสดงผล (รองรับ Streamlit หลายเวอร์ชัน) ----------
def put_image(target, img, caption=None):
    try:
        target.image(bgr2rgb(img), caption=caption, width="stretch")
    except Exception:
        target.image(bgr2rgb(img), caption=caption, use_container_width=True)


def put_table(df):
    try:
        st.dataframe(df, width="stretch")
    except Exception:
        st.dataframe(df, use_container_width=True)


def show_before_after(before, after):
    if HAS_COMPARE:
        try:
            image_comparison(
                img1=Image.fromarray(bgr2rgb(before)),
                img2=Image.fromarray(bgr2rgb(after)),
                label1="Before", label2="After",
                make_responsive=True, in_memory=True,
            )
            return
        except Exception:
            pass
    c1, c2 = st.columns(2)
    put_image(c1, before, "Before")
    put_image(c2, after, "After")


# ---------- Cache: Streamlit รันโค้ดใหม่ทุกครั้งที่ขยับ Slider จึงต้อง cache งานหนัก ----------
@st.cache_data(show_spinner=False)
def cached_decode(data: bytes, max_side: int):
    return load_image_bytes(data, max_side)


@st.cache_data(show_spinner=False)
def cached_pipeline(img, params: dict):
    return run_pipeline(img, PipelineConfig(**params))


@st.cache_data(show_spinner="กำลังรันทุกวิธี...")
def cached_battle(img, names: tuple):
    return run_battle(img, list(names))


@st.cache_data(show_spinner=False)
def cached_recommend(img, include_color: bool, params: dict | None = None):
    return recommend(img, include_color, TuneParams.from_dict(params) if params else None)


@st.cache_data(show_spinner=False)
def cached_metrics(img, ref):
    return evaluate_all(img, ref)


# ---------- Sidebar ----------
DEFAULTS = {
    "color_method": "none", "color_strength": 1.0, "denoise_method": "bilateral", "denoise_strength": 1,
    "clahe_clip": 2.0, "clahe_tile": 8, "gamma": 0.9,
    "sharpen_amount": 0.8, "sharpen_sigma": 1.5, "max_side": 1024, "auto_color": False, "use_tuned": True,
}
for _k, _v in DEFAULTS.items():  # ตั้งค่าเริ่มต้นผ่าน session_state (วิดเจ็ตด้านล่างจึงไม่ต้องระบุ value)
    st.session_state.setdefault(_k, _v)

PARAM_KEYS = ["color_method", "color_strength", "denoise_method", "denoise_strength", "clahe_clip", "clahe_tile",
              "gamma", "sharpen_amount", "sharpen_sigma"]
AUTO_NAME = "★ Auto (ค่าแนะนำ)"


def reset_defaults():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


def apply_reco_cb():
    d = st.session_state.get("_reco_cfg")
    if d:
        for k in PARAM_KEYS:
            st.session_state[k] = d[k]


def flag_reapply():
    """ติ๊กเปลี่ยนตัวเลือกของค่าแนะนำ -> ใช้ค่าแนะนำใหม่ทันทีหลังคำนวณเสร็จ"""
    st.session_state["_reapply"] = True


sb = st.sidebar
sb.markdown('<div class="brand">AquaVision</div>', unsafe_allow_html=True)
sb.caption("ปรับปรุงและวิเคราะห์คุณภาพภาพถ่ายใต้น้ำ")

uploaded = sb.file_uploader("ภาพใต้น้ำ", type=["jpg", "jpeg", "png"])
ref_file = sb.file_uploader("ภาพอ้างอิง (ไม่บังคับ)", type=["jpg", "jpeg", "png"],
                            help="ใช้คำนวณ PSNR/SSIM ควรเป็นภาพฉากเดียวกัน")
max_side = sb.slider("ด้านยาวสุดของภาพ (px)", 480, 2000, step=64, key="max_side",
                     help="ย่อภาพก่อนประมวลผลเพื่อให้ตอบสนองเร็ว")

sb.markdown("### ค่าแนะนำสำหรับภาพนี้")
sb.caption("ระบบวิเคราะห์ความสว่าง Contrast Noise ความคม และโทนสีของภาพ แล้วเลือกค่าให้อัตโนมัติ")
include_color = sb.checkbox("รวมการแก้สีในค่าแนะนำ", key="auto_color", on_change=flag_reapply,
                            help="ปิดไว้ = คงสีเดิมเสมอ เปิด = ถ้าภาพติดโทนเขียว/ฟ้าจัด ระบบจะเลือกวิธีปรับสมดุลสีให้")
tuned_params = load_params()  # ค่าที่จูนจาก Dataset (results/best_params.json) ถ้ามี
use_tuned = False
if tuned_params is not None:
    use_tuned = sb.checkbox("ใช้พารามิเตอร์ที่จูนจาก Dataset", key="use_tuned", on_change=flag_reapply,
                            help="ปิด = ใช้กฎตั้งต้นที่เขียนเอง เปิด = ใช้ตัวเลขที่ calibrate.py จูนจากภาพที่มีภาพอ้างอิง")
try:
    sb.button("ใช้ค่าแนะนำสำหรับภาพนี้", type="primary", on_click=apply_reco_cb,
              disabled=uploaded is None, width="stretch")
except Exception:  # Streamlit รุ่นเก่าไม่รองรับ width="stretch"
    sb.button("ใช้ค่าแนะนำสำหรับภาพนี้", type="primary", on_click=apply_reco_cb,
              disabled=uploaded is None, use_container_width=True)

# ---- ถอดรหัสภาพ + วิเคราะห์ (ต้องทำก่อนสร้างวิดเจ็ตปรับค่า เพื่อใส่ค่าแนะนำให้ภาพใหม่ตั้งแต่ครั้งแรก) ----
img, decode_error, reco = None, None, None
if uploaded is not None:
    try:
        raw_bytes = uploaded.getvalue()
        img = cached_decode(raw_bytes, max_side)
        reco = cached_recommend(img, include_color, tuned_params.to_dict() if use_tuned else None)
        img_id = getattr(uploaded, "file_id", None) or hashlib.md5(raw_bytes).hexdigest()
        st.session_state["_reco_cfg"] = reco.cfg.as_dict()
        if st.session_state.get("_img_id") != img_id:  # ภาพใหม่ -> ใช้ค่าแนะนำทันที
            st.session_state["_img_id"] = img_id
            apply_reco_cb()
        elif st.session_state.pop("_reapply", False):  # เพิ่งติ๊กเปลี่ยนตัวเลือกค่าแนะนำ
            apply_reco_cb()
    except ValueError as e:
        decode_error = str(e)

sb.markdown("### 1. ปรับสมดุลสี")
color_method = sb.selectbox("วิธี", list(COLOR_LABELS), format_func=COLOR_LABELS.get, key="color_method",
                            label_visibility="collapsed")
sb.caption(COLOR_INFO[color_method])
color_strength = sb.slider("ความแรงของการแก้สี", 0.0, 1.0, step=0.1, key="color_strength",
                           disabled=color_method == "none", help=COLOR_STRENGTH_INFO)

sb.markdown("### 2. ลด Noise")
denoise_method = sb.selectbox("วิธี", list(DENOISE_INFO), key="denoise_method", label_visibility="collapsed")
sb.caption(DENOISE_INFO[denoise_method])
denoise_strength = sb.slider("ความแรง", 1, 3, key="denoise_strength", disabled=denoise_method == "none")

sb.markdown("### 3. เพิ่ม Contrast (CLAHE)")
clahe_clip = sb.slider("clip limit (0 = ปิด)", 0.0, 6.0, step=0.5, key="clahe_clip")
clahe_tile = sb.slider("tile size", 4, 16, step=2, key="clahe_tile",
                       help="ขนาดบริเวณย่อย ค่าน้อย = ปรับเฉพาะที่มากขึ้น")
sb.caption(CLAHE_INFO)

sb.markdown("### 4. ปรับความสว่าง (Gamma)")
gamma = sb.slider("gamma", 0.4, 2.0, step=0.05, key="gamma")
sb.caption(GAMMA_INFO)

sb.markdown("### 5. เพิ่มความคม (Sharpen)")
sharpen_amount = sb.slider("amount (0 = ปิด)", 0.0, 2.0, step=0.1, key="sharpen_amount")
sharpen_sigma = sb.slider("sigma", 0.5, 4.0, step=0.5, key="sharpen_sigma",
                          help="ขนาดรายละเอียดที่จะเน้น ค่าน้อย = เน้นรายละเอียดเล็ก")
sb.caption(SHARPEN_INFO)

sb.button("รีเซ็ตเป็นค่าเริ่มต้น", on_click=reset_defaults)

cfg = PipelineConfig(
    color_method=color_method, color_strength=color_strength, denoise_method=denoise_method, denoise_strength=denoise_strength,
    clahe_clip=clahe_clip, clahe_tile=clahe_tile, gamma=gamma,
    sharpen_amount=sharpen_amount, sharpen_sigma=sharpen_sigma,
)

# ---------- หัวหน้า ----------
st.markdown(
    '<div class="av-hero"><div class="mark">AquaVision</div>'
    '<div class="sub">ทำให้ภาพใต้น้ำชัดขึ้น พร้อมตัวเลขยืนยันว่าดีขึ้นจริง</div></div>',
    unsafe_allow_html=True,
)

if decode_error:
    st.error(decode_error)
    st.stop()

if uploaded is None:
    st.markdown(
        """
<div class="av-empty">
<h3>เริ่มจากอัปโหลดภาพ</h3>
<p>ใช้แถบด้านซ้ายเพื่อเลือกไฟล์ JPG หรือ PNG ระบบจะวิเคราะห์ภาพแล้วปรับให้ดีที่สุดโดยคงสีเดิมไว้</p>
<ol>
<li>อัปโหลดภาพใต้น้ำ</li>
<li>ดูผล Before / After และตัวเลขคุณภาพ</li>
<li>ปรับค่าเองต่อได้ หรือกด “ใช้ค่าแนะนำสำหรับภาพนี้” เพื่อกลับมาที่ค่าที่ระบบเลือก</li>
</ol>
</div>
""",
        unsafe_allow_html=True,
    )
    st.stop()

ref = None
if ref_file is not None:
    try:
        ref = cv2.resize(cached_decode(ref_file.getvalue(), 4000), (img.shape[1], img.shape[0]),
                         interpolation=cv2.INTER_AREA)
    except ValueError as e:
        st.warning(f"ภาพอ้างอิงใช้ไม่ได้: {e}")

steps = cached_pipeline(img, cfg.as_dict())
final = steps[-1][1]
info = explain_pipeline(cfg)

tab_enh, tab_battle, tab_dash, tab_steps = st.tabs(
    ["Enhance", "Battle mode", "Quality dashboard", "Step by step"]
)

# ---------- Enhance ----------
with tab_enh:
    m0, m1 = cached_metrics(img, ref), cached_metrics(final, ref)
    cols = st.columns(4)
    for col, (label, key, fmt) in zip(cols, [("Brightness", "Brightness", "{:.1f}"), ("Contrast", "Contrast", "{:.1f}"),
                                             ("Sharpness", "Sharpness", "{:.0f}"), ("Entropy", "Entropy", "{:.2f}")]):
        col.metric(label, fmt.format(m1[key]), fmt.format(m1[key] - m0[key]))
    st.write("")
    using_auto = cfg == reco.cfg
    if using_auto:
        st.markdown('<span class="av-chip auto">ใช้ค่าแนะนำสำหรับภาพนี้</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="av-chip manual">ปรับค่าเอง · กด “ใช้ค่าแนะนำสำหรับภาพนี้” ที่แถบซ้ายเพื่อกลับไปใช้ค่าที่ระบบเลือก</span>',
                    unsafe_allow_html=True)
    show_before_after(img, final)
    st.download_button("ดาวน์โหลดภาพผลลัพธ์ (PNG)", encode_png(final),
                       file_name="aquavision_enhanced.png", mime="image/png")

    with st.expander("ระบบวิเคราะห์ภาพนี้ได้อะไร", expanded=True):
        for line in reco.reasons:
            st.markdown(f"- {line}")
        if reco.color_hint:
            st.info(reco.color_hint)
        if use_tuned:
            st.caption("ค่านี้ใช้พารามิเตอร์ที่จูนจาก Dataset (results/best_params.json)")
        st.caption("ค่าแนะนำเป็นการประเมินจากสถิติของภาพ เป็นจุดเริ่มต้นที่ดี แต่ความสวยเป็นเรื่องของรสนิยม ปรับต่อได้เสมอ")

    with st.expander("ปรับอะไรไปบ้างในภาพนี้ (ตามค่าที่ตั้งอยู่ตอนนี้)", expanded=False):
        for item in info[1:]:
            cls = "" if item["active"] else " off"
            st.markdown(f'<div class="av-step{cls}"><b>{item["title"]}</b> &nbsp;{item["text"]}</div>',
                        unsafe_allow_html=True)

# ---------- Battle mode ----------
with tab_battle:
    chosen = st.multiselect("เลือกวิธีที่จะเปรียบเทียบ", list(METHODS) + [AUTO_NAME],
                            default=list(METHODS) + [AUTO_NAME])
    if not chosen:
        st.info("เลือกอย่างน้อย 1 วิธี")
    else:
        results = dict(cached_battle(img, tuple(n for n in chosen if n in METHODS)))
        if AUTO_NAME in chosen:
            results[AUTO_NAME] = cached_pipeline(img, reco.cfg.as_dict())[-1][1]
        grid = st.columns(3)
        put_image(grid[0], img, "Original")
        for i, (name, out) in enumerate(results.items(), start=1):
            put_image(grid[i % 3], out, name)

        rows = {"Original": cached_metrics(img, ref)}
        rows.update({n: cached_metrics(o, ref) for n, o in results.items()})
        df = pd.DataFrame(rows).T.round(3)
        st.subheader("ตัวชี้วัดของแต่ละวิธี")
        put_table(df)
        st.caption("ค่าสูงกว่าไม่ได้แปลว่าดีกว่าเสมอไป ควรดูภาพประกอบด้วย "
                   "(UCIQE/UIQM ในโปรเจกต์นี้เป็นสูตรประมาณ ใช้เทียบระหว่างวิธีเท่านั้น)")
        st.download_button("ดาวน์โหลดตัวชี้วัด (CSV)", df.to_csv().encode("utf-8"),
                           file_name="aquavision_metrics.csv", mime="text/csv")

# ---------- Quality dashboard ----------
with tab_dash:
    m_before, m_after = cached_metrics(img, ref), cached_metrics(final, ref)
    df = pd.DataFrame({"Original": m_before, "Enhanced": m_after})
    df["Change"] = df["Enhanced"] - df["Original"]
    put_table(df.round(3))
    h1, h2 = st.columns(2)
    h1.pyplot(plot_rgb_histogram(img, "Original"))
    h2.pyplot(plot_rgb_histogram(final, "Enhanced"))
    st.caption("ฮิสโตแกรมที่กองอยู่ฝั่งซ้ายแปลว่าภาพมืด ถ้าเส้นแดงอยู่ซ้ายกว่าเขียว/น้ำเงินมาก แปลว่าภาพติดโทนเขียว-ฟ้า")

# ---------- Step by step ----------
with tab_steps:
    for start in range(0, len(steps), 3):
        cols = st.columns(3)
        for col, (name, im), it in zip(cols, steps[start:start + 3], info[start:start + 3]):
            put_image(col, im, f'{it["title"]}')
            col.caption(it["text"])
