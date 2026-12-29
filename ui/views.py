import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core import (
    alerts,
    cycle_changes,
    evaluation,
    features,
    healthy_reference,
    linear_dependence,
    preprocessing,
    similarity,
)
from core.config import (
    ALERT_LEVELS,
    CHANNELS,
    FEATURE_KINDS,
    FEATURE_NAMES,
    N_CYCLES,
    N_EQUIPMENT,
    OPTIMAL_STATE,
    PROFILE_COLUMNS,
    SAMPLES_PER_CYCLE,
)
from core.data_loader import get_cycle, validate_dataset
from core.pipeline import export_all, run_alerts, subset_labels
from core.utils import channel_group
from . import components as ui
from .state import get_rank_report, get_top_changes
from .theme import COLORS, LEVEL_COLORS, style_figure

GROUP_FA = {"PS": "فشار", "EPS": "توان موتور", "FS": "دبی", "TS": "دما", "VS": "ارتعاش", "PERF": "شاخص عملکرد"}
LEVEL_FA = {"normal": "عادی", "suspicious": "مشکوک", "needs_inspection": "نیازمند بررسی"}
OUTCOME_FA = {"TP": "تشخیص درست عیب", "FN": "عیب شناسایی‌نشده", "FP": "هشدار اشتباه", "TN": "عادی درست"}


def _alert_params():
    return st.session_state.get("p_low", 95.0), st.session_state.get("p_high", 99.0)


def _feature_rows(diffs):
    return pd.DataFrame(
        [{"ویژگی": name, "مقدار": a, "مرجع": b, "اختلاف": delta} for name, a, b, delta in diffs]
    )


def overview(ctx):
    p = ctx.prepared
    ui.page_header("نمای کلی", "پایش وضعیت تجهیزات هیدرولیک صنعتی", "تحلیل ۱۷ کانال حسگر در ۲۲۰۵ چرخه ۶۰ ثانیه‌ای با جبر خطی و NumPy")
    ui.metric_cards(
        [
            ("چرخه‌ها", f"{len(p.X):,}"),
            ("کانال‌های حسگر", len(CHANNELS)),
            ("ویژگی‌ها", p.X.shape[1]),
            ("آموزش / آزمون", f"{len(p.train_idx)} / {len(p.test_idx)}"),
        ]
    )
    ui.section("مسیر پروژه")
    steps = [
        ("۱", "خواندن و اعتبارسنجی داده"),
        ("۲", "استخراج ۸۵ ویژگی از سیگنال‌ها"),
        ("۳", "تقسیم و استانداردسازی"),
        ("۴", "چرخه‌های مشابه (فاصله و کسینوس)"),
        ("۵", "وابستگی خطی و Rank"),
        ("۶", "تغییرات شدید بین چرخه‌ها"),
        ("۷", "الگوی عملکرد سالم"),
        ("۸", "سیستم هشدار"),
        ("۹", "ارزیابی سیستم هشدار"),
    ]
    columns = st.columns(3)
    for i, (number, title) in enumerate(steps):
        with columns[i % 3]:
            with st.container(border=True):
                st.markdown(f"**مرحله {number}**  \n{title}")
    ui.section("خروجی‌ها")
    st.markdown("با دکمه زیر همه فایل‌های خروجی پروژه (CSV و NPZ) با آستانه‌ها و تنظیمات فعلی در پوشه `outputs` ساخته می‌شوند.")
    if st.button("ساخت همه فایل‌های خروجی"):
        p_low, p_high = _alert_params()
        with st.spinner("در حال محاسبه..."):
            paths = export_all(p, ctx.out_dir, 5, p_low, p_high)
        st.success("فایل‌های زیر ساخته شدند:")
        st.code("\n".join(str(path) for path in paths), language="text")


def stage1(ctx):
    ui.page_header("مرحله ۱", "خواندن و سازمان‌دهی داده‌ها", "اعتبارسنجی ۱۸ فایل، ابعاد آرایه‌ها و وضعیت هر چرخه")
    report = validate_dataset(ctx.dataset)
    total_bad = sum(r["nan"] + r["inf"] for r in report)
    ui.metric_cards(
        [
            ("تعداد فایل‌ها", len(report)),
            ("فایل‌های معتبر", sum(r["valid"] for r in report)),
            ("چرخه در هر فایل", f"{report[0]['rows']:,}"),
            ("مقادیر NaN / Inf", total_bad),
        ]
    )
    ui.section("گزارش اعتبارسنجی فایل‌ها")
    table = pd.DataFrame(
        [
            {
                "فایل": r["file"],
                "نوع": GROUP_FA.get(channel_group(r["name"]), "وضعیت تجهیزات") if r["name"] != "profile" else "وضعیت تجهیزات",
                "تعداد سطر": r["rows"],
                "تعداد ستون (نمونه در چرخه)": r["cols"],
                "ستون مورد انتظار": r["expected_cols"],
                "NaN": r["nan"],
                "Inf": r["inf"],
                "مقدار نامعتبر": r["invalid_values"],
                "وضعیت": "✓" if r["valid"] else "✗",
            }
            for r in report
        ]
    )
    ui.table(table, height=400)
    ui.concept(
        "ساختار داده",
        "هر سطر یک چرخه ۶۰ ثانیه‌ای است. ستون‌ها نمونه‌های زمانی همان چرخه‌اند. "
        "شماره سطر در همه فایل‌ها یکسان است، پس سطر k هر حسگر با سطر k فایل `profile.txt` به یک چرخه تعلق دارد. "
        "شماره چرخه در برنامه از ۱ شروع می‌شود ولی اندیس پایتون از ۰ است (اندیس = شماره − ۱).",
    )
    ui.section("مشاهده یک چرخه")
    cycle_id = st.number_input("شماره چرخه", min_value=1, max_value=N_CYCLES, value=100, step=1)
    first_values, state = get_cycle(ctx.dataset, int(cycle_id))
    ui.section("وضعیت واقعی تجهیزات")
    ui.state_cards(state)
    ui.section("پنج مقدار اول هر کانال")
    rows = []
    for channel in CHANNELS:
        row = {"کانال": channel, "نوع": GROUP_FA[channel_group(channel)], "نمونه در چرخه": SAMPLES_PER_CYCLE[channel]}
        row.update({f"مقدار {i + 1}": float(v) for i, v in enumerate(first_values[channel])})
        rows.append(row)
    ui.table(pd.DataFrame(rows), height=420)


def stage2(ctx):
    p = ctx.prepared
    ui.page_header("مرحله ۲", "استخراج ویژگی از سیگنال‌ها", "پنج ویژگی آماری برای هر یک از ۱۷ کانال و ساخت ماتریس ۲۲۰۵ × ۸۵")
    cycle_tmax, value_tmax = features.extreme_cycle(p.X, "TS1_mean")
    cycle_vmax, value_vmax = features.extreme_cycle(p.X, "VS1_rms")
    ui.metric_cards(
        [
            ("ابعاد ماتریس ویژگی", f"{p.X.shape[0]} × {p.X.shape[1]}"),
            ("بیشترین میانگین TS1", f"چرخه {cycle_tmax}", f"مقدار: {value_tmax:.4f}"),
            ("بیشترین RMS ارتعاش VS1", f"چرخه {cycle_vmax}", f"مقدار: {value_vmax:.4f}"),
        ]
    )
    ui.concept(
        "ویژگی‌های آماری",
        "به‌جای ۶۰۰۰ نمونه خام، هر سیگنال با ۵ عدد خلاصه می‌شود: میانگین، کمینه، بیشینه، انحراف معیار و RMS. "
        "۱۷ کانال × ۵ ویژگی = ۸۵ ویژگی برای هر چرخه. محاسبه با `axis=1` انجام می‌شود تا هر سطر (چرخه) جداگانه خلاصه شود.",
        r"\mathrm{RMS}=\sqrt{\frac{x_1^2+x_2^2+\cdots+x_n^2}{n}}",
    )
    ui.section("بررسی یک سیگنال و محاسبه دستی")
    left, right = st.columns(2)
    channel = left.selectbox("کانال", CHANNELS, index=CHANNELS.index("TS1"))
    cycle_id = right.number_input("شماره چرخه", min_value=1, max_value=N_CYCLES, value=1, step=1, key="s2_cycle")
    signal = ctx.dataset.signals[channel][int(cycle_id) - 1]
    values = dict(zip(FEATURE_KINDS, features.extract_features(signal).tolist()))
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=signal, mode="lines", line=dict(color=COLORS["accent"], width=1.6), name="سیگنال"))
    fig.add_hrect(y0=values["mean"] - values["std"], y1=values["mean"] + values["std"], fillcolor=COLORS["accent"], opacity=0.10, line_width=0)
    for kind, color in (("mean", COLORS["ok"]), ("min", COLORS["warn"]), ("max", COLORS["danger"]), ("rms", COLORS["violet"])):
        fig.add_hline(y=values[kind], line=dict(color=color, dash="dot", width=1.2), annotation_text=kind, annotation_position="top left")
    fig.update_layout(title=f"{channel} — چرخه {int(cycle_id)} (ناحیه سایه‌دار: میانگین ± انحراف معیار)", xaxis_title="شماره نمونه")
    st.plotly_chart(style_figure(fig, 380), width="stretch")
    comparison = features.compare_with_numpy(signal)
    ui.table(
        pd.DataFrame(
            [{"ویژگی": kind, "محاسبه دستی (پایتون خالص)": manual, "NumPy": vectorized, "اختلاف مطلق": diff} for kind, manual, vectorized, diff in comparison]
        )
    )
    ui.section("ماتریس ویژگی‌ها")
    matrix = pd.DataFrame(p.X, columns=FEATURE_NAMES)
    matrix.insert(0, "cycle_id", np.arange(1, len(p.X) + 1))
    ui.table(matrix, height=360)
    header, rows = features.features_table(p.X)
    ui.export_buttons(ctx, "features.csv", header, rows, "features")


def stage3(ctx):
    p = ctx.prepared
    ui.page_header("مرحله ۳", "تقسیم و مقیاس‌بندی داده‌ها", "تقسیم تصادفی قابل تکرار ۸۰/۲۰ و استانداردسازی فقط با پارامترهای آموزش")
    check = preprocessing.verify_standardization(p.Z_train, p.scaler)
    ui.metric_cards(
        [
            ("چرخه‌های آموزش", len(p.train_idx)),
            ("چرخه‌های آزمون", len(p.test_idx)),
            ("بیشترین |میانگین|", f"{check['max_abs_mean']:.1e}"),
            ("بیشترین |انحراف معیار − ۱|", f"{check['max_std_error']:.1e}"),
            ("ویژگی ثابت (σ = 0)", check["constant_features"]),
        ]
    )
    if check["ok"]:
        st.markdown(ui.pill("میانگین ≈ ۰ و انحراف معیار ≈ ۱ برای همه ویژگی‌های غیرثابت تأیید شد", "ok"), unsafe_allow_html=True)
    else:
        st.markdown(ui.pill("استانداردسازی تأیید نشد", "bad"), unsafe_allow_html=True)
    ui.concept(
        "چرا استانداردسازی؟",
        f"ویژگی‌هایی مثل توان موتور (هزاران وات) و دما (دهها درجه) مقیاس‌های بسیار متفاوتی دارند و در محاسبه فاصله، ویژگی بزرگ‌مقیاس غالب می‌شود. "
        f"میانگین و انحراف معیار فقط از داده آموزش محاسبه می‌شوند و همان پارامترها روی آزمون اعمال می‌شوند، "
        f"وگرنه اطلاعات آزمون به مدل نشت می‌کند (data leakage). ویژگی ثابت (σ=0) پس از استانداردسازی صفر می‌شود تا تقسیم بر صفر رخ ندهد. "
        f"بذر تصادفی فعلی: **{ctx.seed}**",
        r"z_{ij}=\frac{x_{ij}-\mu_j}{\sigma_j}",
    )
    ui.section("نمونه ویژگی‌ها قبل و بعد از استانداردسازی")
    default = [n for n in ("PS1_mean", "TS1_std", "VS1_rms") if n in FEATURE_NAMES]
    chosen = st.multiselect("ویژگی‌ها", FEATURE_NAMES, default=default)
    if chosen:
        idx = [FEATURE_NAMES.index(n) for n in chosen]
        n_rows = 5
        before = pd.DataFrame(p.X[p.train_idx][:n_rows][:, idx], columns=[f"{n} (قبل)" for n in chosen])
        after = pd.DataFrame(p.Z_train[:n_rows][:, idx], columns=[f"{n} (بعد)" for n in chosen])
        sample = pd.concat([pd.Series(p.train_ids[:n_rows], name="cycle_id"), before, after], axis=1)
        ui.table(sample)
        feature = chosen[0]
        j = FEATURE_NAMES.index(feature)
        fig = make_subplots(rows=1, cols=2, subplot_titles=(f"{feature} — قبل", f"{feature} — بعد"))
        fig.add_trace(go.Histogram(x=p.X[p.train_idx][:, j], marker_color=COLORS["warn"], nbinsx=40, name="قبل"), row=1, col=1)
        fig.add_trace(go.Histogram(x=p.Z_train[:, j], marker_color=COLORS["accent"], nbinsx=40, name="بعد"), row=1, col=2)
        fig.update_layout(showlegend=False)
        st.plotly_chart(style_figure(fig, 320), width="stretch")
    ui.section("پارامترهای استانداردسازی")
    params = pd.DataFrame({"ویژگی": FEATURE_NAMES, "μ آموزش": p.scaler.mean, "σ آموزش": p.scaler.std, "ثابت": p.scaler.constant})
    ui.table(params, height=300)
    if st.button("ذخیره ماتریس‌ها و پارامترها (preprocessed.npz)"):
        path = preprocessing.save_preprocessed(
            f"{ctx.out_dir}/preprocessed.npz",
            Z_train=p.Z_train,
            Z_test=p.Z_test,
            train_ids=p.train_ids,
            test_ids=p.test_ids,
            mean=p.scaler.mean,
            std=p.scaler.std,
            constant=p.scaler.constant,
        )
        st.success(f"ذخیره شد: {path}")


def stage4(ctx):
    p = ctx.prepared
    ui.page_header("مرحله ۴", "شناسایی چرخه‌های دارای رفتار مشابه", "فاصله اقلیدسی و شباهت کسینوسی در فضای ۸۵بعدی استاندارد")
    left, right = st.columns(2)
    query_id = left.number_input("شماره چرخه آزمون", min_value=1, max_value=N_CYCLES, value=int(p.test_ids[0]), step=1)
    k = right.slider("تعداد چرخه‌های مشابه", 1, 15, 5)
    position = np.flatnonzero(p.test_ids == int(query_id))
    if len(position) == 0:
        st.error(f"چرخه {int(query_id)} در مجموعه آزمون نیست. نمونه‌هایی از شماره‌های آزمون: {', '.join(map(str, p.test_ids[:12]))} ...")
        return
    query = p.Z_test[position[0]]
    result = similarity.find_neighbors(query, p.Z_train, p.train_ids, k)
    ui.section("نزدیک‌ترین چرخه‌های آموزش")
    table = pd.DataFrame(
        {
            "رتبه اقلیدسی": result.euclidean_rank,
            "چرخه آموزش": result.ids,
            "فاصله اقلیدسی": result.euclidean,
            "شباهت کسینوسی": result.cosine,
            "رتبه کسینوسی (از ۱۷۶۴)": result.cosine_rank,
        }
    )
    ui.table(table)
    fig = go.Figure(go.Bar(x=[f"#{i}" for i in result.ids], y=result.euclidean, marker_color=COLORS["accent"]))
    fig.update_layout(title="فاصله اقلیدسی تا نزدیک‌ترین چرخه‌ها", yaxis_title="فاصله")
    st.plotly_chart(style_figure(fig, 300), width="stretch")
    ui.section("پنج ویژگی با بیشترین اختلاف نسبت به نزدیک‌ترین چرخه")
    diffs = similarity.top_feature_differences(query, p.Z_train[result.positions[0]], FEATURE_NAMES, 5)
    st.caption(f"مقایسه چرخه {int(query_id)} با چرخه {int(result.ids[0])} (مقادیر استاندارد‌شده)")
    ui.table(_feature_rows(diffs))
    ui.section("محاسبه شباهت کسینوسی با ضرب داخلی")
    other = st.selectbox("چرخه آموزش برای مقایسه", list(result.ids))
    other_vec = p.Z_train[np.flatnonzero(p.train_ids == other)[0]]
    dot = float(np.dot(query, other_vec))
    na, nb = float(np.linalg.norm(query)), float(np.linalg.norm(other_vec))
    ui.metric_cards([("ضرب داخلی a·b", f"{dot:.4f}"), ("‖a‖", f"{na:.4f}"), ("‖b‖", f"{nb:.4f}"), ("cos θ", f"{similarity.cosine_similarity(query, other_vec):.4f}")])
    st.latex(r"\cos\theta=\frac{a\cdot b}{\|a\|\,\|b\|}")
    ui.section("مقایسه رتبه‌بندی اقلیدسی و کسینوسی")
    top_cos = pd.DataFrame({"رتبه": np.arange(1, len(result.cosine_top_ids) + 1), "چرخه (به ترتیب کسینوس)": result.cosine_top_ids, "شباهت کسینوسی": result.cosine_top_values})
    ui.table(top_cos)
    ui.answer(
        "پاسخ تحلیلی: چرا فاصله اقلیدسی و شباهت کسینوسی رتبه‌های متفاوت می‌دهند؟",
        "فاصله اقلیدسی هم **اندازه** بردار و هم جهت آن را حساب می‌کند، اما شباهت کسینوسی فقط **زاویه (جهت)** را می‌سنجد و به طول بردار حساسیت ندارد. "
        "پس دو چرخه ممکن است نقطه‌های نزدیکی باشند ولی چون یکی از آن‌ها نزدیک مبدأ (یعنی نزدیک میانگین آموزش) است، زاویه‌اش با دیگری زیاد باشد. "
        "برعکس، دو بردار با طول‌های متفاوت ولی هم‌جهت، کسینوس بالا و فاصله اقلیدسی زیاد دارند.",
    )
    ui.section("خروجی")
    header, rows = similarity.similar_cycles_table(p.Z_test, p.test_ids, p.Z_train, p.train_ids, FEATURE_NAMES, k)
    ui.export_buttons(ctx, "similar_cycles.csv", header, rows, "similar")


def stage5(ctx):
    p = ctx.prepared
    ui.page_header("مرحله ۵", "بررسی وابستگی خطی ویژگی‌ها", "رتبه ماتریس آموزش و انتخاب مجموعه‌ای از ستون‌های مستقل")
    report = get_rank_report(ctx.data_dir, ctx.seed)
    ui.metric_cards(
        [
            ("ابعاد ماتریس آموزش", f"{report.n_rows} × {report.n_cols}"),
            ("Rank ماتریس استاندارد", report.rank_standardized),
            ("Rank ماتریس خام", report.rank_raw),
            ("ستون‌های ثابت", len(report.constant_columns)),
            ("ستون‌های مستقل منتخب", len(report.selected)),
        ]
    )
    deficient = report.rank_standardized < report.n_cols
    if deficient:
        st.markdown(ui.pill(f"Rank از تعداد ستون‌ها کمتر است ({report.rank_standardized} < {report.n_cols}) → وابستگی خطی وجود دارد", "warn"), unsafe_allow_html=True)
    else:
        st.markdown(ui.pill("Rank کامل ستونی است", "ok"), unsafe_allow_html=True)
    ui.concept(
        "Rank و وابستگی خطی",
        "Rank یعنی بیشترین تعداد ستون‌های مستقل خطی ماتریس. اگر Rank کمتر از تعداد ستون‌ها باشد، بعضی ستون‌ها ترکیب خطی بقیه‌اند و اطلاعات جدیدی اضافه نمی‌کنند. "
        "ستون ثابت پس از استانداردسازی صفر می‌شود و Rank را زیاد نمی‌کند. "
        "Rank ماتریس خام با ماتریس استاندارد ممکن است کمی فرق کند، چون `matrix_rank` از یک تلورانس عددی وابسته به بزرگ‌ترین مقدار تکین استفاده می‌کند و مقیاس ستون‌ها روی آن اثر دارد. "
        "برای همین Rank اصلی روی ماتریس استاندارد گزارش می‌شود.",
    )
    ui.section("مقادیر تکین ماتریس آموزش")
    sv = report.singular_values
    fig = go.Figure(go.Bar(x=np.arange(1, len(sv) + 1), y=np.maximum(sv, 1e-16), marker_color=COLORS["accent"]))
    fig.update_layout(title="مقادیر تکین (مقیاس لگاریتمی)؛ افت شدید یعنی کاهش Rank", xaxis_title="شماره", yaxis_title="مقدار تکین", yaxis_type="log")
    st.plotly_chart(style_figure(fig, 320), width="stretch")
    ui.section("ستون‌های ثابت در داده آموزش")
    if report.constant_columns:
        st.code(", ".join(report.constant_columns), language="text")
    else:
        st.write("ستون ثابتی وجود ندارد.")
    ui.section("ستون‌های وابسته حذف‌شده")
    if report.dropped_names:
        ui.table(pd.DataFrame({"ویژگی": list(report.residuals), "باقیمانده نسبی (۰ = ترکیب خطی دقیق)": list(report.residuals.values())}))
    else:
        st.write("ستون وابسته‌ای (غیر از ستون‌های ثابت) پیدا نشد.")
    ui.section("ستون‌های مستقل منتخب")
    st.metric("Rank ماتریس منتخب", report.rank_selected)
    st.code(", ".join(report.selected_names), language="text")
    ui.section("مقایسه فاصله با ماتریس کامل و ماتریس منتخب")
    pairs = linear_dependence.pair_distance_comparison(p.Z_train, report.selected)
    ui.table(pd.DataFrame(pairs, columns=["چرخه A", "چرخه B", "فاصله (۸۵ ستون)", "فاصله (ستون‌های منتخب)"]))
    ui.answer(
        "پاسخ تحلیلی: آیا Rank کامل یعنی همه ویژگی‌ها برای بررسی سلامت مفیدند؟",
        "خیر. Rank کامل فقط می‌گوید هیچ ستونی ترکیب خطی **دقیق** بقیه نیست. اما هیچ چیزی درباره مفید بودن ویژگی برای تشخیص عیب نمی‌گوید: "
        "یک ویژگی ممکن است فقط نویز باشد یا هیچ ارتباطی با وضعیت تجهیزات نداشته باشد و باز هم مستقل خطی باشد. "
        "ویژگی‌های تقریباً وابسته هم ممکن است از نظر عددی مستقل حساب شوند.",
    )


def stage6(ctx):
    p = ctx.prepared
    ui.page_header("مرحله ۶", "تحلیل تغییرات شدید بین چرخه‌ها", "فاصله هر چرخه با چرخه بعدی در ترتیب اصلی ثبت داده‌ها")
    results = get_top_changes(ctx.data_dir, ctx.seed)
    summary = cycle_changes.change_summary(p.Z_all, p.profile, results)
    ui.metric_cards(
        [
            ("جفت‌های متوالی", summary["n_pairs"]),
            ("جفت‌های دارای تغییر تجهیز", summary["n_equipment_changes"]),
            ("ده تغییر بزرگ همراه با تغییر وضعیت", f"{summary['top_with_change']} از {summary['top_count']}"),
        ]
    )
    ui.concept(
        "ترتیب اصلی چرخه‌ها",
        "تقسیم آموزش/آزمون ترتیب را به‌هم می‌زند، پس ابتدا ماتریس استاندارد همه چرخه‌ها طبق شناسه در ترتیب اصلی بازسازی می‌شود. "
        "سپس `np.diff` اختلاف دو سطر متوالی و `np.linalg.norm` طول آن اختلاف را می‌دهد. تغییر شدید لزوماً خرابی نیست و ممکن است شرایط آزمایش عوض شده باشد.",
        r"d_i=\|x_{i+1}-x_i\|_2",
    )
    _, distances = cycle_changes.consecutive_distances(p.Z_all)
    fig = go.Figure(go.Scatter(x=np.arange(1, len(distances) + 1), y=distances, mode="lines", line=dict(color=COLORS["accent"], width=1.2), name="فاصله"))
    fig.add_trace(go.Scatter(x=[r["from_id"] for r in results], y=[r["distance"] for r in results], mode="markers", marker=dict(color=COLORS["danger"], size=9), name="ده تغییر بزرگ"))
    fig.update_layout(title="فاصله هر چرخه با چرخه بعدی", xaxis_title="شماره چرخه (جفت i و i+1)", yaxis_title="فاصله")
    st.plotly_chart(style_figure(fig, 340), width="stretch")
    ui.section("ده جفت چرخه با بیشترین تغییر")
    table = pd.DataFrame(
        [
            {
                "رتبه": rank,
                "از چرخه": r["from_id"],
                "به چرخه": r["to_id"],
                "فاصله": r["distance"],
                "وضعیت قبل": "/".join(map(str, r["state_before"])),
                "وضعیت بعد": "/".join(map(str, r["state_after"])),
                "تغییر تجهیز": "بله" if r["equipment_changed"] else "خیر",
            }
            for rank, r in enumerate(results, start=1)
        ]
    )
    ui.table(table)
    st.caption("ترتیب وضعیت: خنک‌کننده / شیر / پمپ / آکومولاتور / پایداری")
    ui.section("ویژگی‌های مؤثر در هر جفت")
    chosen = st.selectbox("جفت چرخه", range(len(results)), format_func=lambda i: f"{results[i]['from_id']} → {results[i]['to_id']}")
    r = results[chosen]
    detail = pd.DataFrame(
        [{"ویژگی": name, "کانال": channel, "نوع کانال": GROUP_FA[channel_group(channel)], "تغییر": delta} for name, channel, delta in r["features"]]
    )
    ui.table(detail)
    if r["changed"]:
        st.markdown("ستون‌های تغییرکرده در `profile.txt`: " + "، ".join(ui.EQUIPMENT_FA[c] for c in r["changed"]))
    else:
        st.markdown("وضعیت ثبت‌شده تجهیزات بین این دو چرخه **تغییر نکرده** است.")
    if summary["mean_distance_changed"] is not None and summary["mean_distance_unchanged"] is not None:
        st.markdown(
            f"میانگین فاصله جفت‌هایی که وضعیت تجهیز عوض شده: **{summary['mean_distance_changed']:.3f}** — "
            f"جفت‌هایی که عوض نشده: **{summary['mean_distance_unchanged']:.3f}**"
        )
    header, rows = cycle_changes.changes_table(results)
    ui.export_buttons(ctx, "cycle_changes.csv", header, rows, "changes")


def stage7(ctx):
    p = ctx.prepared
    ui.page_header("مرحله ۷", "ساخت الگوی عملکرد سالم", "میانگین چرخه‌های سالم و پایدار آموزش به‌عنوان بردار مرجع")
    try:
        run = run_alerts(p, *_alert_params())
    except ValueError as error:
        st.error(str(error))
        return
    reference = run.reference
    ui.metric_cards(
        [
            ("چرخه‌های سالم و پایدار (آموزش)", len(reference.cycle_ids)),
            ("کل چرخه‌های آموزش", len(p.train_idx)),
            ("سهم چرخه‌های سالم", ui.pct(len(reference.cycle_ids) / len(p.train_idx))),
        ]
    )
    ui.concept(
        "بردار مرجع",
        "چرخه‌ای سالم است که هر چهار تجهیز در حالت مطلوب باشند (خنک‌کننده ۱۰۰، شیر ۱۰۰، پمپ ۰، آکومولاتور ۱۳۰) و پایداری آزمایش ۰ باشد. "
        "میانگین بردارهای استاندارد این چرخه‌ها بردار مرجع است. فاصله زیاد از مرجع یعنی رفتار متفاوت، ولی لزوماً خرابی قطعی نیست.",
        r"r=\frac{1}{m}\sum_{i\in\text{healthy}} z_i,\qquad D_i=\|z_i-r\|_2",
    )
    ui.section("توزیع فاصله از الگوی سالم")
    all_distances = healthy_reference.distance_to_reference(p.Z_all, reference.vector)
    healthy_all = healthy_reference.healthy_mask(p.profile)
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=all_distances[~healthy_all], name="سایر چرخه‌ها", marker_color=COLORS["warn"], nbinsx=60, opacity=0.8))
    fig.add_trace(go.Histogram(x=all_distances[healthy_all], name="چرخه‌های سالم و پایدار", marker_color=COLORS["ok"], nbinsx=60, opacity=0.85))
    fig.update_layout(barmode="overlay", xaxis_title="فاصله از مرجع", yaxis_title="تعداد چرخه")
    st.plotly_chart(style_figure(fig, 340), width="stretch")
    ui.section("بردار مرجع (۸۵بعدی)")
    vector = pd.DataFrame({"ویژگی": FEATURE_NAMES, "مقدار مرجع": reference.vector})
    ui.table(vector, height=300)
    ui.section("ده چرخه با بیشترین فاصله از مرجع")
    subset = st.radio("محدوده چرخه‌ها", ["همه", "آموزش", "آزمون"], horizontal=True)
    if subset == "آموزش":
        Z, ids = p.Z_train, p.train_ids
    elif subset == "آزمون":
        Z, ids = p.Z_test, p.test_ids
    else:
        Z, ids = p.Z_all, np.arange(1, len(p.X) + 1)
    farthest = healthy_reference.farthest_cycles(Z, ids, reference.vector, FEATURE_NAMES)
    ui.table(pd.DataFrame([{"رتبه": i + 1, "چرخه": r["cycle_id"], "فاصله": r["distance"]} for i, r in enumerate(farthest)]))
    for r in farthest:
        with st.expander(f"چرخه {r['cycle_id']} — فاصله {r['distance']:.3f}"):
            ui.table(_feature_rows(r["features"]))
    header, rows = healthy_reference.distances_table(p.Z_all, np.arange(1, len(p.X) + 1), subset_labels(p), reference.vector, p.profile, FEATURE_NAMES)
    ui.export_buttons(ctx, "healthy_distances.csv", header, rows, "distances")


def stage8(ctx):
    p = ctx.prepared
    ui.page_header("مرحله ۸", "طراحی سیستم هشدار", "سه سطح عادی، مشکوک و نیازمند بررسی بر پایه صدک‌های فاصله چرخه‌های سالم آموزش")
    p_low0, p_high0 = _alert_params()
    left, right = st.columns(2)
    p_low = left.slider("صدک آستانه «مشکوک»", 50.0, 99.0, float(p_low0), 0.5)
    p_high = right.slider("صدک آستانه «نیازمند بررسی»", 90.0, 100.0, float(p_high0), 0.5)
    if p_low >= p_high:
        st.error("صدک آستانه اول باید کوچکتر از صدک آستانه دوم باشد.")
        return
    st.session_state["p_low"], st.session_state["p_high"] = p_low, p_high
    try:
        run = run_alerts(p, p_low, p_high)
    except ValueError as error:
        st.error(str(error))
        return
    counts = alerts.count_levels(run.levels)
    ui.metric_cards(
        [
            ("آستانه مشکوک", f"{run.t_low:.4f}"),
            ("آستانه نیازمند بررسی", f"{run.t_high:.4f}"),
            ("آزمون: عادی", counts[0]),
            ("آزمون: مشکوک", counts[1]),
            ("آزمون: نیازمند بررسی", counts[2]),
        ]
    )
    ui.concept(
        "قاعده هشدار",
        "فاصله هر چرخه از الگوی سالم محاسبه می‌شود. اگر از آستانه اول کمتر باشد «عادی» است، بین دو آستانه «مشکوک» و بالاتر از آستانه دوم «نیازمند بررسی». "
        "آستانه‌ها صدک‌های توزیع فاصله **چرخه‌های سالم آموزش** هستند (پیش‌فرض: ۹۵ و ۹۹).",
    )
    fig = go.Figure(go.Histogram(x=run.healthy_distances, marker_color=COLORS["ok"], nbinsx=25, name="سالم آموزش"))
    fig.add_vline(x=run.t_low, line=dict(color=COLORS["warn"], dash="dash"), annotation_text="مشکوک")
    fig.add_vline(x=run.t_high, line=dict(color=COLORS["danger"], dash="dash"), annotation_text="نیازمند بررسی")
    fig.update_layout(title="توزیع فاصله چرخه‌های سالم آموزش و آستانه‌ها", xaxis_title="فاصله از مرجع")
    st.plotly_chart(style_figure(fig, 300), width="stretch")
    fig2 = go.Figure()
    for level, name in enumerate(ALERT_LEVELS):
        mask = run.levels == level
        fig2.add_trace(go.Scatter(x=p.test_ids[mask], y=run.test_distances[mask], mode="markers", name=LEVEL_FA[name], marker=dict(color=LEVEL_COLORS[level], size=6)))
    fig2.add_hline(y=run.t_low, line=dict(color=COLORS["warn"], dash="dot"))
    fig2.add_hline(y=run.t_high, line=dict(color=COLORS["danger"], dash="dot"))
    fig2.update_layout(title="وضعیت هشدار چرخه‌های آزمون", xaxis_title="شماره چرخه", yaxis_title="فاصله از مرجع")
    st.plotly_chart(style_figure(fig2, 340), width="stretch")
    ui.section("وضعیت هشدار هر چرخه آزمون")
    selected = st.multiselect("فیلتر سطح هشدار", ALERT_LEVELS, default=list(ALERT_LEVELS), format_func=lambda n: LEVEL_FA[n])
    keep = np.isin(run.levels, [ALERT_LEVELS.index(n) for n in selected])
    ui.table(
        pd.DataFrame(
            {
                "چرخه": p.test_ids[keep],
                "فاصله": run.test_distances[keep],
                "وضعیت هشدار": [LEVEL_FA[ALERT_LEVELS[v]] for v in run.levels[keep]],
            }
        ),
        height=320,
    )
    ui.section("اثر کاهش آستانه")
    sweep = alerts.sweep_low_percentile(run.healthy_distances, run.test_distances, p_high, [80, 85, 90, 95, 97])
    if sweep:
        fig3 = go.Figure(go.Bar(x=[f"P{int(s[0])}" for s in sweep], y=[s[2] for s in sweep], marker_color=COLORS["violet"]))
        fig3.update_layout(title="تعداد هشدارهای آزمون (مشکوک + نیازمند بررسی) بر حسب صدک آستانه اول", yaxis_title="تعداد هشدار")
        st.plotly_chart(style_figure(fig3, 300), width="stretch")
    ui.answer(
        "پاسخ تحلیلی: اگر آستانه هشدار را کاهش دهیم چه می‌شود؟",
        "با کاهش آستانه، شرط «فاصله > آستانه» برای چرخه‌های بیشتری برقرار می‌شود و **تعداد هشدارها افزایش می‌یابد**. "
        "این یعنی عیب‌های بیشتری شناسایی می‌شود (نرخ تشخیص بالاتر)، اما چرخه‌های سالم بیشتری هم هشدار اشتباه می‌گیرند. انتخاب آستانه یک مبادله (trade-off) است.",
    )
    header, rows = alerts.alerts_table(p.test_ids, run.test_distances, run.levels, run.t_low, run.t_high)
    ui.export_buttons(ctx, "alerts.csv", header, rows, "alerts")


def stage9(ctx):
    p = ctx.prepared
    ui.page_header("مرحله ۹", "ارزیابی عملکرد سیستم هشدار", "مقایسه هشدارها با وضعیت واقعی ثبت‌شده تجهیزات در داده آزمون")
    p_low, p_high = _alert_params()
    try:
        run = run_alerts(p, p_low, p_high)
    except ValueError as error:
        st.error(str(error))
        return
    m = run.metrics
    st.caption(f"آستانه‌ها: صدک {p_low:g} و {p_high:g} (قابل تغییر در مرحله ۸). چرخه دارای عیب = حداقل یکی از چهار تجهیز در وضعیت نامطلوب؛ پایداری آزمایش عیب محسوب نمی‌شود.")
    ui.metric_cards(
        [
            ("درصد تشخیص عیب", ui.pct(m["detection_rate"]), "TP / (TP + FN)"),
            ("درصد هشدار اشتباه", ui.pct(m["false_alarm_rate"]), "FP / (FP + TN)"),
            ("چرخه‌های معیوب آزمون", m["n_faulty"]),
            ("چرخه‌های سالم آزمون", m["n_healthy"]),
        ]
    )
    if m["n_healthy"] < 20:
        st.warning(f"فقط {m['n_healthy']} چرخه سالم در مجموعه آزمون هست، پس درصد هشدار اشتباه از روی نمونه کوچکی محاسبه شده و ناپایدار است.")
    matrix = [[m["tp"], m["fn"]], [m["fp"], m["tn"]]]
    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=["هشدار داده شد", "هشدار داده نشد"],
            y=["معیوب", "سالم"],
            text=[[f"TP = {m['tp']}", f"FN = {m['fn']}"], [f"FP = {m['fp']}", f"TN = {m['tn']}"]],
            texttemplate="%{text}",
            textfont=dict(size=18),
            colorscale=[[0, "#111A2B"], [1, COLORS["accent"]]],
            showscale=False,
        )
    )
    fig.update_layout(title="ماتریس درهم‌ریختگی")
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(style_figure(fig, 340), width="stretch")
    ui.section("بررسی جداگانه پایداری آزمایش")
    stability = evaluation.stability_breakdown(run.levels, p.profile_test)
    ui.table(
        pd.DataFrame(
            [{"شرایط آزمایش": "پایدار" if label == "stable" else "ناپایدار", "تعداد چرخه": n, "تعداد هشدار": a, "نرخ هشدار": ui.pct(r)} for label, n, a, r in stability]
        )
    )
    ui.section("نمونه‌های بررسی‌شده")
    cases = evaluation.select_cases(run.levels, run.test_distances, p.profile_test, 5)
    outcomes = evaluation.outcome_labels(run.levels, p.profile_test)
    tabs = st.tabs(["تشخیص‌های درست", "تشخیص‌های اشتباه"])
    for tab, key in zip(tabs, ("correct", "wrong")):
        with tab:
            if len(cases[key]) == 0:
                st.write("نمونه‌ای وجود ندارد.")
            for i in cases[key]:
                state = " / ".join(f"{ui.EQUIPMENT_FA[c]}: {int(v)}" for c, v in zip(PROFILE_COLUMNS, p.profile_test[i]))
                title = f"چرخه {int(p.test_ids[i])} — {OUTCOME_FA[str(outcomes[i])]} — فاصله {run.test_distances[i]:.3f}"
                with st.expander(title):
                    st.markdown(f"وضعیت: {LEVEL_FA[ALERT_LEVELS[run.levels[i]]]}  \n{state}")
                    ui.table(_feature_rows(similarity.top_feature_differences(p.Z_test[i], run.reference.vector, FEATURE_NAMES, 5)))
    ui.answer(
        "پاسخ تحلیلی: چرا چرخه معیوب ممکن است فاصله کمی از الگوی سالم داشته باشد و چرا چرخه سالم ممکن است هشدار بگیرد؟",
        "عیب خفیف فقط چند ویژگی را کمی تغییر می‌دهد و در فاصله اقلیدسی ۸۵بعدی (که همه ویژگی‌ها را هم‌وزن می‌گیرد) میان بقیه ویژگی‌های بدون تغییر گم می‌شود. "
        "از طرف دیگر، آستانه‌ها از تعداد کمی چرخه سالم ساخته شده‌اند و صدک ۹۹ تقریباً برابر بیشینه آن‌هاست. "
        "تغییرات طبیعی، نویز حسگرها یا شرایط ناپایدار آزمایش می‌تواند فاصله یک چرخه سالم را از آستانه بالاتر ببرد.",
    )
    header, rows = evaluation.evaluation_table(p.test_ids, run.test_distances, run.levels, p.profile_test)
    ui.export_buttons(ctx, "evaluation.csv", header, rows, "evaluation")
    header, rows = evaluation.summary_table(m)
    ui.export_buttons(ctx, "evaluation_summary.csv", header, rows, "evaluation_summary")


PAGES = {
    "overview": ("نمای کلی", overview),
    "stage1": ("۱ · خواندن و سازمان‌دهی داده", stage1),
    "stage2": ("۲ · استخراج ویژگی", stage2),
    "stage3": ("۳ · تقسیم و مقیاس‌بندی", stage3),
    "stage4": ("۴ · چرخه‌های مشابه", stage4),
    "stage5": ("۵ · وابستگی خطی و Rank", stage5),
    "stage6": ("۶ · تغییرات شدید بین چرخه‌ها", stage6),
    "stage7": ("۷ · الگوی عملکرد سالم", stage7),
    "stage8": ("۸ · سیستم هشدار", stage8),
    "stage9": ("۹ · ارزیابی سیستم", stage9),
}
