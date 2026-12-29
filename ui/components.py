from pathlib import Path

import pandas as pd
import streamlit as st

from core.config import OPTIMAL_STATE, PROFILE_COLUMNS
from core.utils import csv_text, write_csv

EQUIPMENT_FA = {
    "cooler": "خنک‌کننده",
    "valve": "شیر هیدرولیک",
    "pump": "نشتی پمپ",
    "accumulator": "آکومولاتور",
    "stable": "پایداری آزمایش",
}


def page_header(step, title, subtitle):
    st.markdown(
        f'<div class="page-header"><span class="step-chip">{step}</span><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def section(title):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


def pill(text, kind="ok"):
    return f'<span class="pill pill-{kind}">{text}</span>'


def metric_cards(items):
    columns = st.columns(len(items))
    for column, item in zip(columns, items):
        label, value = item[0], item[1]
        help_text = item[2] if len(item) > 2 else None
        column.metric(label, value, help=help_text)


def concept(title, body, latex=None):
    with st.expander(f"مفهوم: {title}"):
        st.markdown(body)
        if latex:
            st.latex(latex)


def answer(title, body):
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.markdown(body)


def table(frame, height=None):
    options = {"width": "stretch", "hide_index": True}
    if height:
        options["height"] = height
    st.dataframe(frame, **options)


def state_cards(state):
    columns = st.columns(len(state))
    for column, (key, value) in zip(columns, state.items()):
        optimal = int(OPTIMAL_STATE[PROFILE_COLUMNS.index(key)])
        kind = "ok" if value == optimal else "bad"
        column.markdown(
            f'<div class="state-card {kind}"><div class="state-label">{EQUIPMENT_FA[key]}</div>'
            f'<div class="state-value">{value}</div><div class="state-foot">مقدار مطلوب: {optimal}</div></div>',
            unsafe_allow_html=True,
        )


def export_buttons(ctx, filename, header, rows, key):
    left, right = st.columns(2)
    if left.button(f"ذخیره {filename} در پوشه outputs", key=f"save_{key}"):
        path = write_csv(Path(ctx.out_dir) / filename, header, rows)
        st.success(f"ذخیره شد: {path}")
    right.download_button("دانلود فایل", csv_text(header, rows), filename, "text/csv", key=f"download_{key}")


def fmt(value, digits=4):
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def pct(value):
    if value is None:
        return "—"
    return f"{value * 100:.1f}٪"


def frame(rows, columns):
    return pd.DataFrame(rows, columns=columns)
