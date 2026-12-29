import streamlit as st

COLORS = {
    "bg": "#0A101C",
    "surface": "#111A2B",
    "surface2": "#16223A",
    "border": "#22314D",
    "text": "#E6EDF7",
    "muted": "#8FA1BD",
    "accent": "#22D3EE",
    "ok": "#34D399",
    "warn": "#FBBF24",
    "danger": "#F87171",
    "violet": "#A78BFA",
}

LEVEL_COLORS = (COLORS["ok"], COLORS["warn"], COLORS["danger"])

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@300;400;500;600;700&display=swap');

html, body, .stApp, .stMarkdown, .stMarkdown *, h1, h2, h3, h4, label, p,
[data-testid="stMetricLabel"], [data-testid="stMetricValue"], .stButton button,
.stDownloadButton button, .stTabs [data-baseweb="tab"], .stRadio label {
    font-family: 'Vazirmatn', 'Segoe UI', Tahoma, sans-serif !important;
}
.stMarkdown code, .stMarkdown pre { font-family: Consolas, 'JetBrains Mono', monospace !important; }

.stApp {
    background: radial-gradient(1100px 480px at 85% -8%, rgba(34, 211, 238, 0.09), transparent 60%), #0A101C;
}
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1280px; }
section[data-testid="stSidebar"] { background: #0D1526; border-left: 1px solid #22314D; }

[data-testid="stMarkdownContainer"] { direction: rtl; text-align: right; line-height: 1.9; }
[data-testid="stMarkdownContainer"] code, [data-testid="stMarkdownContainer"] pre { direction: ltr; text-align: left; }
.katex-display { direction: ltr; }
[data-testid="stSlider"], [data-testid="stNumberInput"] input, [data-testid="stDataFrame"] { direction: ltr; }

[data-testid="stMetric"] {
    background: linear-gradient(180deg, #131E33 0%, #101929 100%);
    border: 1px solid #22314D;
    border-radius: 14px;
    padding: 14px 18px;
}
[data-testid="stMetricLabel"] { color: #8FA1BD; direction: rtl; justify-content: flex-end; }
[data-testid="stMetricValue"] { font-weight: 700; font-size: 1.7rem; }

[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 14px; }
[data-testid="stExpander"] { border: 1px solid #22314D; border-radius: 12px; background: #0F1828; }

.stButton button, .stDownloadButton button {
    border-radius: 10px; border: 1px solid #2A3C5E; background: #14203A; color: #E6EDF7; font-weight: 500;
}
.stButton button:hover, .stDownloadButton button:hover { border-color: #22D3EE; color: #22D3EE; }

.page-header { margin-bottom: 1.4rem; padding-bottom: 1rem; border-bottom: 1px solid #22314D; }
.page-header h1 { font-size: 1.85rem; font-weight: 700; margin: 0.45rem 0 0.25rem 0; padding: 0; }
.page-header p { color: #8FA1BD; margin: 0; font-size: 0.98rem; }
.step-chip {
    display: inline-block; padding: 3px 12px; border-radius: 999px; font-size: 0.78rem; font-weight: 600;
    color: #22D3EE; background: rgba(34, 211, 238, 0.10); border: 1px solid rgba(34, 211, 238, 0.35);
}
.section-title { font-size: 1.12rem; font-weight: 600; margin: 1.6rem 0 0.7rem 0; padding-right: 10px; border-right: 3px solid #22D3EE; }

.pill { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }
.pill-ok { color: #34D399; background: rgba(52, 211, 153, 0.12); border: 1px solid rgba(52, 211, 153, 0.35); }
.pill-warn { color: #FBBF24; background: rgba(251, 191, 36, 0.12); border: 1px solid rgba(251, 191, 36, 0.35); }
.pill-bad { color: #F87171; background: rgba(248, 113, 113, 0.12); border: 1px solid rgba(248, 113, 113, 0.35); }

.state-card { border-radius: 14px; padding: 14px 16px; border: 1px solid #22314D; background: #111A2B; text-align: right; }
.state-card.ok { border-color: rgba(52, 211, 153, 0.45); }
.state-card.bad { border-color: rgba(248, 113, 113, 0.55); background: rgba(248, 113, 113, 0.06); }
.state-label { color: #8FA1BD; font-size: 0.85rem; }
.state-value { font-size: 1.7rem; font-weight: 700; direction: ltr; }
.state-foot { color: #8FA1BD; font-size: 0.78rem; }

.brand { font-size: 1.1rem; font-weight: 700; line-height: 1.5; }
.brand small { display: block; color: #8FA1BD; font-weight: 400; font-size: 0.78rem; }
"""


def apply_theme():
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def style_figure(fig, height=380):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Vazirmatn, Segoe UI, Tahoma, sans-serif", color=COLORS["text"], size=13),
        margin=dict(l=10, r=10, t=44, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        colorway=[COLORS["accent"], COLORS["warn"], COLORS["ok"], COLORS["violet"], COLORS["danger"]],
    )
    fig.update_xaxes(gridcolor="#1C2A44", zerolinecolor="#1C2A44")
    fig.update_yaxes(gridcolor="#1C2A44", zerolinecolor="#1C2A44")
    return fig
