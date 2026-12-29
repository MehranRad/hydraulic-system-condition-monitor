from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from core import cycle_changes, linear_dependence
from core.config import FEATURE_NAMES
from core.data_loader import Dataset, load_dataset
from core.features import build_feature_matrix
from core.pipeline import Prepared, prepare


@dataclass(frozen=True)
class Context:
    dataset: Dataset
    X: object
    prepared: Prepared
    data_dir: str
    seed: int
    out_dir: Path


@st.cache_resource(show_spinner="در حال خواندن فایل‌های دیتاست (بار اول کمی طول می‌کشد)...")
def get_dataset(data_dir):
    return load_dataset(data_dir)


@st.cache_resource(show_spinner="در حال استخراج ویژگی‌ها...")
def get_features(data_dir):
    return build_feature_matrix(get_dataset(data_dir).signals)


@st.cache_resource(show_spinner=False)
def get_prepared(data_dir, seed):
    return prepare(get_features(data_dir), get_dataset(data_dir).profile, seed)


@st.cache_resource(show_spinner="در حال محاسبه رتبه و انتخاب ستون‌های مستقل...")
def get_rank_report(data_dir, seed):
    p = get_prepared(data_dir, seed)
    return linear_dependence.analyze_rank(p.X[p.train_idx], p.Z_train, p.scaler, FEATURE_NAMES)


@st.cache_resource(show_spinner=False)
def get_top_changes(data_dir, seed):
    p = get_prepared(data_dir, seed)
    return cycle_changes.top_changes(p.Z_all, p.profile, FEATURE_NAMES)
