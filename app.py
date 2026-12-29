from pathlib import Path

import streamlit as st

from core.config import DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR, DEFAULT_SEED
from core.data_loader import is_valid, validate_dataset
from ui import views
from ui.state import Context, get_dataset, get_features, get_prepared
from ui.theme import apply_theme

st.set_page_config(page_title="Hydraulic Condition Monitor", page_icon="⚙️", layout="wide")
apply_theme()

with st.sidebar:
    st.markdown('<div class="brand">پایش وضعیت سامانه هیدرولیک<small>Hydraulic Condition Monitor</small></div>', unsafe_allow_html=True)
    data_dir = st.text_input("پوشه دیتاست", value=DEFAULT_DATA_DIR)
    seed = int(st.number_input("بذر تصادفی تقسیم داده", min_value=0, value=DEFAULT_SEED, step=1))
    page_keys = list(views.PAGES)

try:
    dataset = get_dataset(data_dir)
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.info("فایل‌های دیتاست (PS1.txt تا SE.txt و profile.txt) را داخل پوشه data بگذارید یا مسیر پوشه را در سایدبار وارد کنید.")
    st.stop()
    raise SystemExit(str(error))  # unreachable under Streamlit; st.stop() halts first

dataset_ok = is_valid(validate_dataset(dataset))
if not dataset_ok:
    page_keys = ["stage1"]

with st.sidebar:
    page = st.radio("مراحل پروژه", page_keys, format_func=lambda key: views.PAGES[key][0])

if not dataset_ok:
    st.error("دیتاست معتبر نیست. گزارش مرحله ۱ را بررسی کنید؛ مراحل بعدی تا رفع مشکل غیرفعال‌اند.")
    prepared = None
else:
    get_features(data_dir)
    prepared = get_prepared(data_dir, seed)

context = Context(dataset=dataset, X=None if prepared is None else prepared.X, prepared=prepared, data_dir=data_dir, seed=seed, out_dir=Path(DEFAULT_OUTPUT_DIR))
views.PAGES[page][1](context)