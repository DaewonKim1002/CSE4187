"""통합 대시보드(Streamlit). 화면 코드만 두고, 데이터 받기·읽기·집계는 src/dashboard_data.py에 있다.

    python src/dashboard_data.py           # 데이터를 받는다(처음 한 번, 또는 Release가 바뀌었을 때)
    streamlit run dashboard/app.py --server.port 8501

디자인은 dashboard/DESIGN.md(흰 캔버스, 잉크, emerald는 강조 한 곳)를 따르고 스타일은 dashboard/theme.css에 있다.
데이터는 캐시하고, 화면의 새로고침 버튼을 누를 때만 파일을 다시 읽는다.
"""
from __future__ import annotations

import html
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import dashboard_data as D  # noqa: E402

INK, MUTE, FAINT, HAIR, HAIR_3, CANVAS = "#171717", "#707070", "#b2b2b2", "#ededed", "#d4d4d4", "#ffffff"
GREEN = "#3ecf8e"
FONT = "Pretendard Variable, Pretendard, 'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif"
DASH = "—"
TABS = ("개요", "이탈 위험", "Uplift 4분면", "CLV", "예산 · ROI", "A/B 테스트", "대상 고객", "세그먼트 · Priority")

st.set_page_config(page_title="리텐션 쿠폰 대시보드", page_icon="●", layout="wide")


# --- 형식 ---

def num(value, digits=0):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return DASH
    return f"{float(value):,.{digits}f}"


def pct(value, digits=1):
    if value is None or pd.isna(value):
        return DASH
    text = f"{float(value) * 100:.{digits}f}%"
    return text[1:] if text.startswith("-") and float(text[1:-1]) == 0 else text   # -0.0% 대신 0.0%


def pp(value, digits=2):
    if value is None or pd.isna(value):
        return DASH
    return f"{float(value) * 100:+.{digits}f}%p"


def esc(text) -> str:
    return html.escape(str(text))


# --- 마크업 조각 ---

def css():
    st.html(f"<style>{(HERE / 'theme.css').read_text(encoding='utf-8')}</style>")


def section(title: str, sub: str):
    st.html(f'<div class="section-head"><h2>{esc(title)}</h2><p>{esc(sub)}</p></div>')


def tiles(items):
    """items: (라벨, 값, 설명[, 'dark'])"""
    cells = []
    for item in items:
        label, value, note = item[:3]
        dark = " dark" if len(item) > 3 and item[3] == "dark" else ""
        cells.append(f'<div class="tile{dark}"><div class="tile-label">{esc(label)}</div>'
                     f'<div class="tile-value">{esc(value)}</div><div class="tile-note">{esc(note)}</div></div>')
    st.html(f'<div class="tiles">{"".join(cells)}</div>')


def card_head(title: str, sub: str = ""):
    st.html(f'<p class="card-title">{esc(title)}</p>' + (f'<p class="card-sub">{esc(sub)}</p>' if sub else ""))


def card(key: str):
    return st.container(key=f"card-{key}")


def notice(text_html: str):
    st.html(f'<div class="notice">{text_html}</div>')


def table(columns, rows, highlight=()):
    """columns: (제목, 숫자열 여부). rows: 셀 문자열 목록. highlight: 강조할 행 번호."""
    head = "".join(f'<th class="{"num" if numeric else ""}">{esc(title)}</th>' for title, numeric in columns)
    body = []
    for index, row in enumerate(rows):
        cells = "".join(f'<td class="{"num" if columns[i][1] else ""}">{cell}</td>' for i, cell in enumerate(row))
        body.append(f'<tr class="{"hl" if index in highlight else ""}">{cells}</tr>')
    st.html(f'<div class="dtable-wrap"><table class="dtable"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


# --- 차트 ---

def style(chart, height=260):
    # SVG로 그려야 차트 글자에도 웹폰트(Pretendard 부분 집합)가 적용된다. canvas는 글자 모양을 내려받지 않는다.
    return (chart.properties(height=height, background=CANVAS, usermeta={"embedOptions": {"renderer": "svg"}})
            .configure(font=FONT)
            .configure_view(stroke=None)
            .configure_axis(labelColor=MUTE, titleColor=MUTE, labelFontSize=12, titleFontSize=12, titleFontWeight=400,
                            gridColor=HAIR, domainColor=HAIR_3, tickColor=HAIR_3, labelPadding=6, titlePadding=10)
            .configure_legend(labelColor=INK, titleColor=MUTE, labelFontSize=12, titleFontSize=12, titleFontWeight=400,
                              orient="top", symbolType="square")
            .configure_text(font=FONT))


def show(chart, height=260):
    st.altair_chart(style(chart, height), width="stretch", theme=None)


def ranked_bars(frame, label, value, value_title, fmt, highlight=(), height=None, sort=None):
    """가로 막대. highlight에 든 라벨만 emerald, 나머지는 회색. 값은 막대 끝에 직접 적는다."""
    frame = frame.assign(_tone=frame[label].isin(highlight).map({True: "hl", False: "base"}))
    # 레이어 차트에서는 "-x" 정렬이 무시되므로 순서를 목록으로 넘긴다
    sort = sort or list(frame.sort_values(value, ascending=False)[label])
    y = alt.Y(f"{label}:N", sort=sort, title=None, axis=alt.Axis(labelLimit=320, ticks=False, domain=False))
    base = alt.Chart(frame).encode(y=y)
    bars = base.mark_bar(cornerRadiusEnd=4, height={"band": 0.62}).encode(
        x=alt.X(f"{value}:Q", title=None, axis=None, scale=alt.Scale(nice=False, padding=48)),
        color=alt.Color("_tone:N", scale=alt.Scale(domain=["hl", "base"], range=[GREEN, HAIR_3]), legend=None),
        tooltip=[alt.Tooltip(f"{label}:N", title="항목"), alt.Tooltip(f"{value}:Q", title=value_title, format=fmt)])
    text = base.mark_text(align="left", dx=6, color=INK, fontSize=12).encode(
        x=alt.X(f"{value}:Q"), text=alt.Text(f"{value}:Q", format=fmt))
    show(bars + text, height or max(36 * len(frame), 120))


def column_bars(frame, label, value, value_title, fmt, highlight=(), height=240, order=None, ink=False):
    """세로 막대. 직접 라벨을 위에 적는다."""
    rest = INK if ink else HAIR_3
    frame = frame.assign(_tone=frame[label].isin(highlight).map({True: "hl", False: "base"}))
    base = alt.Chart(frame).encode(x=alt.X(f"{label}:N", sort=order, title=None, axis=alt.Axis(labelAngle=0, ticks=False)))
    bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, width={"band": 0.56}).encode(
        y=alt.Y(f"{value}:Q", title=None, axis=None, scale=alt.Scale(padding=24)),
        color=alt.Color("_tone:N", scale=alt.Scale(domain=["hl", "base"], range=[GREEN, rest]), legend=None),
        tooltip=[alt.Tooltip(f"{label}:N", title="항목"), alt.Tooltip(f"{value}:Q", title=value_title, format=fmt)])
    text = base.mark_text(dy=-8, color=INK, fontSize=12).encode(y=f"{value}:Q", text=alt.Text(f"{value}:Q", format=fmt))
    show(bars + text, height)


# --- 데이터 ---

@st.cache_data(show_spinner="데이터를 읽는 중")
def load_data(data_dir: str):
    return D.load(Path(data_dir))


SEOUL = ZoneInfo("Asia/Seoul")   # 컨테이너는 UTC라서 표시 시각을 서울로 고정한다


SETTINGS = dict(D.DEFAULTS)   # main()이 config/config.yaml의 dashboard 섹션으로 바꾼다


def per_arm(customers) -> str:
    """군별 고객 수. 모든 군이 같으면 한 값, 다르면 범위로 적는다."""
    counts = customers.groupby("arm_id").size()
    return f"군별 {num(counts.iloc[0])}명" if counts.nunique() == 1 else f"군별 {num(counts.min())}~{num(counts.max())}명"


def display_path(path) -> str:
    try:
        return str(Path(path).resolve().relative_to(D.ROOT))
    except ValueError:
        return str(path)


def arm_name(arm: str) -> str:
    return f"{arm} · {D.ARM_LABELS.get(arm, arm)}"


# --- 화면 ---

def topbar(data, data_dir):
    shown = display_path(data_dir)
    with st.container(key="topbar", horizontal=True, vertical_alignment="center"):
        meta = (f"데이터 {esc(data.loaded_at.astimezone(SEOUL).strftime('%Y-%m-%d %H:%M'))} KST · {esc(shown)}"
                if data else f"데이터 없음 · {esc(shown)}")
        st.html(f'<div class="topbar"><span class="brand"><span class="brand-dot"></span><span class="brand-logo">KIT!</span>'
                f'<span class="brand-sub">Keep IN Touch</span></span>'
                f'<span class="topbar-meta">{meta}</span></div>', width="stretch")
        if st.button("새로고침", type="primary", help="파일을 다시 읽습니다"):
            st.cache_data.clear()
            st.rerun()


def hero(data):
    pills = ['<span class="pill green">최종 평가 실험</span>']
    if data:
        c = data.customers
        pills += [f'<span class="pill">고객 {num(len(c))}명</span>',
                  f'<span class="pill">{c.block_id.nunique()}개 블록 × {c.arm_id.nunique()}개 군</span>',
                  '<span class="pill">관측 28일 · CLV 52주</span>',
                  f'<span class="pill">금액 단위 {esc(data.unit)}{" (0.01)" if data.unit == "minor" else ""}</span>']
    st.html(f'<div class="hero"><div class="pill-row">{"".join(pills)}</div></div>')


def empty_state(data_dir, error):
    notice(f"<b>데이터가 없습니다.</b> 저장소 루트에서 <code>python src/dashboard_data.py</code>를 실행해 "
           f"<code>{esc(display_path(data_dir))}</code>에 받은 뒤 새로고침을 누르세요.<br><span class='muted'>{esc(error)}</span>")


def tab_overview(data):
    c, arms = data.customers, data.arms.set_index("arm_id")
    q = D.quadrant_summary(c).set_index("quadrant")
    tiles([
        ("평가 고객", num(len(c)), f"{c.block_id.nunique()}개 블록 · {per_arm(c)}"),
        ("평균 이탈 확률", pct(c.churn_prob.mean()), "향후 4주 미방문 예측"),
        ("Persuadables", pct(q.loc["Persuadables", "share"]), "쿠폰을 주면 사는 고객"),
        ("D2 비용당 증분 결제액", num(arms.loc["D2", "incremental_paid_per_cost"], 2),
         f"무작위 {num(arms.loc['B', 'incremental_paid_per_cost'], 2)} · Uplift {num(arms.loc['C', 'incremental_paid_per_cost'], 2)}", "dark"),
    ])
    left, right = st.columns(2, gap="large")
    with left, card("ov-efficiency"):
        card_head("전략별 비용당 증분 결제액", "미발송(A) 대비 늘어난 결제액 ÷ 실제 마케팅 비용")
        frame = data.arms[data.arms.arm_id.ne("A")].assign(name=lambda f: f.arm_id.map(arm_name))
        ranked_bars(frame, "name", "incremental_paid_per_cost", "배", ",.2f",
                    highlight=[arm_name("D1"), arm_name("D2")], sort=[arm_name(a) for a in D.ARMS[1:]])
    with right, card("ov-quadrant"):
        card_head("쿠폰 반응 4분면", f"기준선: 미발송군 실제 28일 구매율 {pct(data.quadrant_threshold, 2)}")
        frame = D.quadrant_summary(c)
        frame["quadrant"] = frame.quadrant.astype(str)
        ranked_bars(frame, "quadrant", "share", "고객 비율", ".1%", highlight=["Persuadables"], sort=list(D.QUADRANTS))
    notice("<b>데이터</b> Final Strategy 최종 평가 실험(Release <code>final-strategy-datasets-v1</code>)의 FINAL-EVAL "
           "B01~B05 합성 고객입니다. 예측값은 공식 동결 모델(Retention·Uplift·CLV)의 결과이고 CLV 탭의 실제값은 같은 고객의 "
           "쿠폰 미발송 Baseline 52주 매출입니다. 실제 기업 실적이 아닙니다.")


def tab_churn(data):
    c = data.customers
    control = c[c.arm_id.eq("A")]
    high = float(data.reporting["churn_threshold"])   # 세그먼트를 나눈 이탈 기준과 같은 값
    width = SETTINGS["churn_bin_width"]
    tiles([
        ("평균 이탈 확률", pct(c.churn_prob.mean()), f"{num(len(c))}명 전원 채점"),
        ("중앙값", pct(c.churn_prob.median()), "향후 4주 미방문 확률"),
        (f"고위험 ({high:g} 이상)", pct(c.churn_prob.ge(high).mean()), f"{num(c.churn_prob.ge(high).sum())}명"),
        ("실제 28일 무세션", pct((~control.session_occurred).mean()), "미발송군(A) 관측값", "dark"),
    ])
    with card("churn-hist"):
        card_head("전체 고객의 이탈 확률 분포", f"{width:g} 간격 구간별 고객 수. 세로선은 고위험 기준 {high:g}")
        frame = D.histogram(c.churn_prob, np.round(np.arange(0, 1 + width / 2, width), 6))
        frame["range"] = frame.start.map(lambda v: f"{v:.2f}") + "–" + frame.end.map(lambda v: f"{v:.2f}")
        # 구간형 막대에 모서리 둥글림을 주면 Vega-Lite가 막대를 그리지 않는다
        bars = alt.Chart(frame).mark_bar(color=INK, binSpacing=2).encode(
            x=alt.X("start:Q", bin="binned", title="이탈 확률", axis=alt.Axis(format=".1f", tickCount=10)),
            x2="end:Q", y=alt.Y("customers:Q", title="고객 수", axis=alt.Axis(format=",d", tickCount=4)),
            tooltip=[alt.Tooltip("range:N", title="구간"), alt.Tooltip("customers:Q", title="고객 수", format=","),
                     alt.Tooltip("share:Q", title="비율", format=".1%")])
        rule = alt.Chart(pd.DataFrame({"x": [high]})).mark_rule(color=GREEN, strokeWidth=2).encode(x="x:Q")
        show(bars + rule, 280)
    with card("churn-calib"):
        card_head("예측과 실제: 미발송군의 10분위별 비교",
                  f"예측 이탈 확률이 높은 순으로 10등분. 실제값은 28일 무세션 비율(쿠폰을 받지 않은 A군 {num(len(control))}명)")
        frame = D.churn_calibration(c).melt(id_vars=["decile", "customers"], value_vars=["predicted", "actual"],
                                            var_name="kind", value_name="rate")
        frame["kind"] = frame.kind.map({"predicted": "예측 평균", "actual": "실제 무세션"})
        chart = alt.Chart(frame).mark_line(point=alt.OverlayMarkDef(size=64, filled=True), strokeWidth=2).encode(
            x=alt.X("decile:O", title="예측 이탈 확률 10분위 (1 = 가장 낮음)", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("rate:Q", title=None, axis=alt.Axis(format=".0%", tickCount=5)),
            color=alt.Color("kind:N", title=None, scale=alt.Scale(domain=["예측 평균", "실제 무세션"], range=[FAINT, INK])),
            tooltip=[alt.Tooltip("decile:O", title="10분위"), alt.Tooltip("kind:N", title="값"),
                     alt.Tooltip("rate:Q", title="비율", format=".1%")])
        show(chart, 260)


def tab_uplift(data):
    c, t = data.customers, data.quadrant_threshold
    notice(f"<b>두 축</b> 가로는 쿠폰이 없을 때 28일 구매 확률(p0), 세로는 쿠폰을 받을 때 구매 확률(p1)입니다. "
           f"기준선은 미발송군의 실제 28일 구매율 <b>{pct(t, 2)}</b>입니다. 대각선(p1 = p0) 아래는 쿠폰이 구매를 줄이는 "
           "Sleeping Dogs입니다.")
    summary = D.quadrant_summary(c)
    left, right = st.columns([3, 2], gap="large")
    with left, card("uplift-density"):
        step, limit = SETTINGS["quadrant_grid_step"], SETTINGS["quadrant_grid_limit"]
        card_head("p0 × p1 고객 분포", f"{step:g} 간격 칸별 고객 수. {limit:g}를 넘는 값은 가장자리 칸에 포함")
        grid = D.density(c, step=step, limit=limit)
        cells = alt.Chart(grid).mark_rect().encode(
            x=alt.X("p0_start:Q", bin="binned", title="쿠폰 없을 때 구매 확률 (p0)",
                    scale=alt.Scale(domain=[0, 0.4]), axis=alt.Axis(format=".0%", tickCount=5)),
            x2="p0_end:Q",
            y=alt.Y("p1_start:Q", bin="binned", title="쿠폰 받을 때 구매 확률 (p1)",
                    scale=alt.Scale(domain=[0, 0.4]), axis=alt.Axis(format=".0%", tickCount=5)),
            y2="p1_end:Q",
            color=alt.Color("customers:Q", title="고객 수", scale=alt.Scale(type="log", range=["#ededed", INK]),
                            legend=alt.Legend(orient="right", gradientLength=160, format=",d")),
            tooltip=[alt.Tooltip("p0_start:Q", title="p0 from", format=".2f"),
                     alt.Tooltip("p1_start:Q", title="p1 from", format=".2f"),
                     alt.Tooltip("customers:Q", title="고객 수", format=",")])
        lines = pd.DataFrame({"x": [0, t, t], "y": [t, 0, t], "x2": [t, t, 0.4], "y2": [t, 0.4, t]})
        guide = alt.Chart(lines).mark_rule(color=GREEN, strokeWidth=1.5).encode(x="x:Q", y="y:Q", x2="x2:Q", y2="y2:Q")
        diagonal = alt.Chart(pd.DataFrame({"x": [0], "y": [0], "x2": [0.4], "y2": [0.4]})).mark_rule(
            color=MUTE, strokeDash=[4, 4]).encode(x="x:Q", y="y:Q", x2="x2:Q", y2="y2:Q")
        # 각 라벨은 자기 분면 안에 둔다. 흰 외곽선을 먼저 그려 어두운 칸 위에서도 읽히게 한다.
        names = pd.DataFrame({"x": [0.004, 0.395, 0.004, 0.395], "y": [0.385, 0.385, t - 0.012, 0.2],
                              "label": ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"],
                              "align": ["left", "right", "left", "right"]})
        text = [alt.Chart(names[names["align"].eq(side)]).mark_text(
                    fontSize=12, fontWeight=500, baseline="middle", align=side, **paint).encode(
                    x="x:Q", y="y:Q", text="label:N")
                for side in ("left", "right")
                for paint in ({"color": CANVAS, "stroke": CANVAS, "strokeWidth": 4}, {"color": INK})]
        show(alt.layer(cells, diagonal, guide, *text), 400)
    with right, card("uplift-share"):
        card_head("4분면 고객 수", "강조: 쿠폰을 보낼 대상(Persuadables)")
        frame = summary.assign(quadrant=summary.quadrant.astype(str))
        ranked_bars(frame, "quadrant", "customers", "고객 수", ",d", highlight=["Persuadables"], sort=list(D.QUADRANTS),
                    height=200)
        rows = [[f"<b>{esc(r.quadrant)}</b><span class='sub'>{esc(r.meaning)}</span>", pct(r.share),
                 pct(r.mean_p0), pct(r.mean_p1)] for r in summary.itertuples()]
        table([("분면", False), ("비율", True), ("평균 p0", True), ("평균 p1", True)], rows, highlight=[0])
    with card("uplift-table"):
        card_head("4분면별 특성", "Uplift = p1 − p0. 실제 CLV는 Baseline 52주 매출. 발송 수는 네 발송군(B·C·D1·D2) 합계")
        rows = [[esc(r.quadrant), num(r.customers), pct(r.share), pp(r.mean_uplift), num(r.mean_actual_clv),
                 num(r.selected)] for r in summary.itertuples()]
        table([("분면", False), ("고객 수", True), ("비율", True), ("평균 Uplift", True), ("평균 실제 CLV", True),
               ("발송 수", True)], rows, highlight=[0])


def tab_clv(data):
    c = data.customers
    s = D.clv_summary(c, top_fraction=SETTINGS["clv_top_fraction"])
    tiles([
        ("52주 구매 고객", pct(s["buyer_share"]), f"{num(s['buyers'])}명 / {num(s['customers'])}명"),
        ("구매 고객 평균 매출", num(s["mean_buyers"]), f"전체 평균 {num(s['mean'])}"),
        (f"상위 {int(s['top_fraction'] * 100)}% 매출 비중", pct(s["top_revenue_share"]),
         f"기준 {num(s['top_threshold'])} 이상"),
        ("최대 고객 매출", num(s["max"]), "실제 52주 결제액", "dark"),
    ])
    left, right = st.columns(2, gap="large")
    with left, card("clv-hist"):
        card_head("실제 52주 매출 분포 (구매 고객)", f"구매 고객 {num(s['buyers'])}명. 가로축은 로그 간격, 0인 고객은 제외")
        frame = D.clv_buyer_histogram(c)
        frame = frame[frame.customers.gt(0) | frame.start.ge(1000)]
        bars = alt.Chart(frame).mark_bar(color=INK, binSpacing=2).encode(
            x=alt.X("start:Q", bin="binned", title=f"실제 52주 매출 ({data.unit})",
                    scale=alt.Scale(type="log"), axis=alt.Axis(format="~s", values=[10, 100, 1000, 10000, 100000, 1000000])),
            x2="end:Q", y=alt.Y("customers:Q", title="고객 수", axis=alt.Axis(format=",d", tickCount=4)),
            tooltip=[alt.Tooltip("start:Q", title="from", format=",.0f"), alt.Tooltip("end:Q", title="to", format=",.0f"),
                     alt.Tooltip("customers:Q", title="고객 수", format=",")])
        show(bars, 280)
    with right, card("clv-decile"):
        card_head("예측 CLV 10분위별 평균", "예측 CLV가 높은 순으로 10등분(1 = 가장 높음). 예측과 실제 52주 매출 비교")
        frame = D.clv_by_predicted_decile(c).melt(id_vars="decile", var_name="kind", value_name="value")
        frame["kind"] = frame.kind.map({"predicted": "예측 CLV", "actual": "실제 매출"})
        chart = alt.Chart(frame).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
            x=alt.X("decile:O", title="예측 CLV 10분위", axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("kind:N", sort=["예측 CLV", "실제 매출"]),
            y=alt.Y("value:Q", title=f"평균 ({data.unit})", axis=alt.Axis(format="~s", tickCount=4)),
            color=alt.Color("kind:N", title=None, sort=["예측 CLV", "실제 매출"], scale=alt.Scale(range=[FAINT, INK])),
            tooltip=[alt.Tooltip("decile:O", title="10분위"), alt.Tooltip("kind:N", title="값"),
                     alt.Tooltip("value:Q", title="평균", format=",.0f")])
        show(chart, 280)
    with card("clv-top"):
        head, control = st.columns([4, 1], vertical_alignment="bottom")
        with head:
            card_head("실제 CLV 상위 고객", "실제 52주 매출 내림차순")
        with control:
            top_n = st.selectbox("표시 수", (20, 50, 100, 500), index=0, key="clv-top-n")
        frame = c.nlargest(top_n, "actual_clv_52w").reset_index(drop=True)
        frame[["actual_clv_52w", "predicted_clv_12m"]] = frame[["actual_clv_52w", "predicted_clv_12m"]].round(0)
        frame.insert(0, "rank", range(1, len(frame) + 1))
        frame["quadrant"] = frame.quadrant.astype(str)
        st.dataframe(frame[["rank", "customer_id", "actual_clv_52w", "predicted_clv_12m", "churn_prob", "quadrant",
                            "segment_label", "arm_id"]], hide_index=True, height=min(38 + 35 * top_n, 460),
                     column_config={
                         "rank": st.column_config.NumberColumn("순위", width="small"),
                         "customer_id": st.column_config.TextColumn("고객 ID"),
                         "actual_clv_52w": st.column_config.NumberColumn("실제 52주 매출", format="localized"),
                         "predicted_clv_12m": st.column_config.NumberColumn("예측 CLV", format="localized"),
                         "churn_prob": st.column_config.NumberColumn("이탈 확률", format="percent"),
                         "quadrant": st.column_config.TextColumn("4분면"),
                         "segment_label": st.column_config.TextColumn("세그먼트"),
                         "arm_id": st.column_config.TextColumn("배정군", width="small")})


def tab_budget(data):
    sending = [a for a in D.ARMS if a != "A"]
    arm = st.segmented_control("전략", sending, default="D2", format_func=arm_name, key="budget-arm",
                               required=True) or "D2"
    arms = data.arms.set_index("arm_id")
    w = data.what_if[data.what_if.arm.eq(arm)].sort_values("budget_ratio")
    base = w[w.budget_ratio.eq(100)].iloc[0]
    per_cell = data.budget_cells.loc[data.budget_cells.arm.eq(arm), "official_budget"]
    cell_budget = (f"발송군·블록당 {num(per_cell.iloc[0], 2)}" if per_cell.nunique() == 1
                   else f"발송군·블록당 {num(per_cell.min(), 2)}~{num(per_cell.max(), 2)}")
    tiles([
        (f"공식 예산 ({data.budget_cells.block.nunique()}개 블록)", num(arms.loc[arm, "official_budget"]), cell_budget),
        ("계획 한도", num(base.planning_limit), f"예비비 {pct(data.reserve_ratio, 0)} 적용"),
        ("실현 비용", num(arms.loc[arm, "realized_spend"]), f"공식 예산의 {pct(arms.loc[arm, 'budget_utilization'])}"),
        ("예상 ROI (100%)", f"{num(base.expected_revenue_roi_proxy, 2)}배", "예상 순가치 ÷ 예상 비용", "dark"),
    ])
    left, right = st.columns(2, gap="large")
    scenario = w.assign(name=w.budget_ratio.map(lambda r: f"예산 {r}%"))
    order = [f"예산 {r}%" for r in (50, 100, 200)]
    with left, card("budget-net"):
        card_head("What-if: 예상 순가치", f"{arm_name(arm)} · 계획상 예상값(4주)")
        column_bars(scenario, "name", "expected_net_value", "예상 순가치", ",.0f", highlight=["예산 100%"], order=order)
    with right, card("budget-roi"):
        card_head("What-if: 예상 ROI", "예산을 늘리면 순가치는 커지고 효율은 낮아집니다")
        column_bars(scenario, "name", "expected_revenue_roi_proxy", "배", ",.2f", highlight=["예산 100%"], order=order)
    with card("budget-whatif"):
        card_head("예산 시나리오 표", f"금액은 {esc(data.unit)}. 한계 효율 = 추가 예상 비용 1단위당 늘어난 예상 순가치")
        rows = [[f"예산 {int(r.budget_ratio)}%", num(r.official_budget), num(r.planning_limit), num(r.selected),
                 num(r.expected_cost), num(r.expected_incremental_revenue), num(r.expected_net_value),
                 num(r.expected_revenue_roi_proxy, 2), num(r.marginal_net_value_per_additional_expected_cost, 2)]
                for r in w.itertuples()]
        table([("시나리오", False), ("공식 예산", True), ("계획 한도", True), ("선정 고객", True), ("예상 비용", True),
               ("예상 증분 매출", True), ("예상 순가치", True), ("예상 ROI", True), ("한계 효율", True)],
              rows, highlight=[1])
    with card("budget-segment"):
        card_head("세그먼트별 예산 배분", f"{arm_name(arm)} · 선정 고객의 계획 비용 합계(5개 블록)")
        alloc = D.segment_allocation(data.customers, arm)
        shown = alloc[alloc.planned_cost.gt(0)]
        ranked_bars(shown, "segment_label", "planned_cost", "계획 비용", ",.0f", highlight=[shown.segment_label.iloc[0]])
        rows = [[esc(r.segment_label), num(r.customers), num(r.selected), num(r.planned_cost), pct(r.cost_share),
                 num(r.expected_net_value)] for r in alloc.itertuples()]
        table([("세그먼트", False), ("고객 수", True), ("발송", True), ("계획 비용", True), ("비용 비중", True),
               ("예상 순가치", True)], rows)
    with card("budget-realized"):
        card_head("실현 예산 사용률", "20개 블록·발송군의 실제 비용 ÷ 공식 예산. 100%를 넘으면 예산 초과")
        frame = data.arms[data.arms.arm_id.ne("A")].assign(name=lambda f: f.arm_id.map(arm_name))
        ranked_bars(frame, "name", "budget_utilization", "공식 예산 대비", ".1%", highlight=[arm_name(arm)],
                    sort=[arm_name(a) for a in sending])
        within = int(data.budget_cells.verified_within.sum())
        st.html(f'<p class="card-sub">공식 예산 이내: {within} / {len(data.budget_cells)} 칸</p>')


def tab_ab(data):
    a, arms = data.aggregate, data.arms
    comp = D.comparisons(a)
    primary = comp[comp.kind.eq("주 비교")]
    worst_p = primary.adjusted_p.max() if len(primary) else None
    within = int(data.budget_cells.verified_within.sum())
    tiles([
        ("ITT 표본", num(a.get("n_itt")), f"{per_arm(data.customers)} · {data.customers.block_id.nunique()}개 블록"),
        ("주 지표", "28일 구매율", "블록 가중 위험 차이 · Neyman 분산"),
        ("주 비교 Holm p", num(worst_p, 3), "p < 0.05 아님 → 유의하지 않음" if worst_p and worst_p >= 0.05 else "유의"),
        ("예산 준수", f"{within} / {len(data.budget_cells)}", "블록 × 발송군", "dark"),
    ])
    frame = arms.assign(name=arms.arm_id)
    left, right = st.columns(2, gap="large")
    with left, card("ab-purchase"):
        card_head("28일 구매율 (ITT)", "배정 고객 전원이 분모. 미발송(A)이 기준")
        column_bars(frame, "name", "purchase_rate", "구매율", ".2%", highlight=["D1", "D2"], order=list(D.ARMS))
    with right, card("ab-efficiency"):
        card_head("비용당 증분 결제액", "A 대비 늘어난 결제액 ÷ 실제 마케팅 비용(발송비 + 할인액)")
        column_bars(frame[frame.arm_id.ne("A")], "name", "incremental_paid_per_cost", "배", ",.2f",
                    highlight=["D1", "D2"], order=list(D.ARMS[1:]))
    with card("ab-forest"):
        card_head("군 간 28일 구매율 차이와 95% 신뢰구간", "주 비교 2건은 Holm 보정. D2 − D1은 탐색 비교")
        comp = comp.assign(label=comp.kind + " · " + comp.pair)
        base = alt.Chart(comp).encode(y=alt.Y("label:N", title=None, sort=list(comp.label),
                                              axis=alt.Axis(ticks=False, domain=False, labelLimit=240)))
        ci = base.mark_rule(color=INK, strokeWidth=2).encode(
            x=alt.X("ci_low:Q", title="구매율 차이", axis=alt.Axis(format="+.1%", tickCount=6)), x2="ci_high:Q")
        dot = base.mark_point(filled=True, size=120, opacity=1).encode(
            x="difference:Q",
            color=alt.Color("kind:N", scale=alt.Scale(domain=["주 비교", "탐색"], range=[GREEN, INK]), legend=None),
            tooltip=[alt.Tooltip("pair:N", title="비교"), alt.Tooltip("difference:Q", title="차이", format="+.2%"),
                     alt.Tooltip("ci_low:Q", title="CI 하한", format="+.2%"),
                     alt.Tooltip("ci_high:Q", title="CI 상한", format="+.2%"),
                     alt.Tooltip("raw_p:Q", title="원 p", format=".3f"),
                     alt.Tooltip("adjusted_p:Q", title="Holm p", format=".3f")])
        zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=HAIR_3).encode(x="x:Q")
        show(zero + ci + dot, 150)
        rows = [[esc(r.label), pp(r.difference), f"[{pp(r.ci_low)}, {pp(r.ci_high)}]", num(r.raw_p, 3),
                 num(r.adjusted_p, 3), "유의하지 않음" if (r.adjusted_p if pd.notna(r.adjusted_p) else r.raw_p) >= 0.05
                 else "유의"] for r in comp.itertuples()]
        table([("비교", False), ("차이", True), ("95% 신뢰구간", True), ("원 p", True), ("Holm p", True),
               ("판정 (p < 0.05)", False)], rows)
    with card("ab-arms"):
        card_head("군별 결과", f"금액은 {esc(data.unit)}. 고객당 결제액·구매율·무세션율의 분모는 {per_arm(data.customers)}")
        rows = [[f"<b>{esc(r.arm_id)}</b><span class='sub'>{esc(r.label)}</span>", num(r.sent), pct(r.purchase_rate, 2),
                 pct(r.no_session_rate, 2), num(r.paid_per_customer_minor, 1), num(r.actual_marketing_cost_minor),
                 num(r.incremental_paid_per_cost, 2), pct(r.budget_utilization)] for r in arms.itertuples()]
        table([("군", False), ("발송", True), ("구매율", True), ("무세션율", True), ("고객당 결제액", True),
               ("마케팅 비용", True), ("비용당 증분 결제액", True), ("예산 사용률", True)], rows,
              highlight=[list(arms.arm_id).index("D2")])
    with card("ab-power"):
        design = a.get("power_design") or {}
        card_head("표본수와 검정력", f"전체 α = {design.get('family_alpha', DASH)}(비교당 {design.get('planning_comparison_alpha', DASH)}), "
                                  f"목표 검정력 {design.get('target_power_per_comparison', DASH)} 기준의 근사 검정력. 검출 차이는 비교마다 표에 적었다")
        power = D.power_reference(a)
        rows = [[esc(r.pair), pct(r.baseline_rate, 2), pp(r.mde_absolute), pct(r.censoring_fraction, 0),
                 num(r.analyzed_per_arm), num(r.approximate_power, 3)] for r in power.itertuples()]
        table([("비교", False), ("기준 구매율", True), ("검출 차이", True), ("검열 비율", True), ("군별 분석 고객", True),
               ("검정력", True)], rows)


def tab_targets(data):
    c = data.customers
    f1, f2, f3, f4 = st.columns([1.2, 1.4, 2, 1.2])
    with f1:
        sort_by = st.selectbox("정렬 기준", list(D.SORT_KEYS), format_func=D.SORT_KEYS.get, key="target-sort")
    with f2:
        arms = st.multiselect("배정군", list(D.ARMS), default=["D2"], format_func=arm_name, placeholder="전체",
                              key="target-arms")
    with f3:
        segments = st.multiselect("세그먼트", sorted(c.segment_label.unique()), placeholder="전체", key="target-segments")
    with f4:
        quadrants = st.multiselect("4분면", list(D.QUADRANTS), placeholder="전체", key="target-quadrants")
    g1, g2 = st.columns([3, 1], vertical_alignment="bottom")
    with g1:
        query = st.text_input("고객 ID 검색", placeholder="예: FINAL-EVAL-B01-0000123", key="target-query")
    with g2:
        selected_only = st.toggle("발송 대상만", value=True, key="target-selected")
    frame = D.targets(c, sort_by, arms=arms, quadrants=quadrants, segments=segments,
                      selected_only=selected_only, query=query)
    frame["quadrant"] = frame.quadrant.astype(str)
    frame["predicted_clv_12m"] = frame.predicted_clv_12m.round(0)
    st.html(f'<p class="card-sub">{num(len(frame))}명 · {esc(D.SORT_KEYS[sort_by])} 내림차순 · '
            f'예상 순가치 = 구매 Uplift × 구매 시 4주 예상 총구매액 − 예상 비용, Priority = Uplift × 예측 CLV</p>')
    columns = ["rank", "customer_id", "arm_id", "expected_net_value", "priority_score", "churn_prob", "p0", "p1",
               "uplift_score", "predicted_clv_12m", "expected_cost", "quadrant", "segment_label", "selected"]
    st.dataframe(frame[columns], hide_index=True, height=560, column_config={
        "rank": st.column_config.NumberColumn("순위", width="small"),
        "customer_id": st.column_config.TextColumn("고객 ID"),
        "arm_id": st.column_config.TextColumn("배정군", width="small"),
        "expected_net_value": st.column_config.NumberColumn("예상 순가치", format="%.1f"),
        "priority_score": st.column_config.NumberColumn("Priority", format="%.1f"),
        "churn_prob": st.column_config.ProgressColumn("이탈 확률", format="percent", min_value=0, max_value=1),
        "p0": st.column_config.NumberColumn("p0", format="percent"),
        "p1": st.column_config.NumberColumn("p1", format="percent"),
        "uplift_score": st.column_config.NumberColumn("Uplift", format="percent"),
        "predicted_clv_12m": st.column_config.NumberColumn("예측 CLV", format="localized"),
        "expected_cost": st.column_config.NumberColumn("예상 비용", format="%.1f"),
        "quadrant": st.column_config.TextColumn("4분면"),
        "segment_label": st.column_config.TextColumn("세그먼트"),
        "selected": st.column_config.CheckboxColumn("발송", width="small")})
    st.download_button("CSV 내려받기", frame[columns].to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"targets_{sort_by}.csv", mime="text/csv")


def tab_segments(data):
    c = data.customers
    seg = D.priority_by_segment(c)
    positive = seg[seg.priority_sum.gt(0)]
    top = seg.iloc[0]
    tiles([
        ("고객이 있는 세그먼트", f"{len(seg)} / {len(data.policy_segments)}", "이탈 위험 × Uplift × CLV 조합"),
        ("Priority 합계", num(c.priority_score.sum()), "Uplift × 예측 CLV의 전체 합"),
        ("음수 Priority 고객", num(c.priority_score.lt(0).sum()), "쿠폰이 손해인 고객"),
        ("가장 큰 세그먼트", pct(top.priority_share), str(top.segment_label), "dark"),
    ])
    with card("seg-priority"):
        card_head("세그먼트별 Priority 합계", "Priority = Uplift × 예측 CLV. 합계가 클수록 쿠폰 예산을 먼저 쓸 곳")
        tone = seg.priority_sum.gt(0).map({True: "양수", False: "음수"}).where(seg.index != seg.index[0], "최대")
        # 음수 막대는 0 왼쪽으로 짧게 뻗으므로 값 라벨은 0 오른쪽에 둔다
        frame = seg.assign(_tone=tone, _label_x=seg.priority_sum.clip(lower=0))
        y = alt.Y("segment_label:N", sort=list(seg.segment_label), title=None,
                  axis=alt.Axis(labelLimit=320, ticks=False, domain=False))
        bars = alt.Chart(frame).mark_bar(cornerRadiusEnd=4, height={"band": 0.62}).encode(
            y=y, x=alt.X("priority_sum:Q", title="Priority 합계", axis=alt.Axis(format="~s", tickCount=5)),
            color=alt.Color("_tone:N", scale=alt.Scale(domain=["최대", "양수", "음수"], range=[GREEN, INK, FAINT]),
                            legend=None),
            tooltip=[alt.Tooltip("segment_label:N", title="세그먼트"), alt.Tooltip("customers:Q", title="고객 수", format=","),
                     alt.Tooltip("priority_sum:Q", title="합계", format=",.0f"),
                     alt.Tooltip("priority_mean:Q", title="평균", format=",.1f")])
        text = alt.Chart(frame).mark_text(align="left", dx=6, color=INK, fontSize=12).encode(
            y=y, x=alt.X("_label_x:Q"), text=alt.Text("priority_sum:Q", format=",.0f"))
        zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=HAIR_3).encode(x="x:Q")
        show(zero + bars + text, 36 * len(frame))
        rows = [[esc(r.segment_label), num(r.customers), pct(r.share), pct(r.churn_mean), pp(r.uplift_mean),
                 num(r.clv_mean), num(r.priority_mean, 1), num(r.priority_sum), pct(r.priority_share),
                 num(r.selected)] for r in seg.itertuples()]
        table([("세그먼트", False), ("고객 수", True), ("비율", True), ("평균 이탈", True), ("평균 Uplift", True),
               ("평균 CLV", True), ("평균 Priority", True), ("Priority 합계", True), ("합계 비중", True),
               ("발송 수", True)], rows, highlight=[0])
    rule = data.reporting
    with card("seg-business"):
        card_head(f"업무 세그먼트 {len(data.business_segments)}종",
                  f"업무 기준(이탈 {rule['churn_threshold']:g}, CLV {rule['high_value_threshold']:g}, "
                  f"Uplift 허용 폭 {rule['uplift_tolerance']:g})으로 나눈 결과. 빈 분류는 0명")
        b = data.business_segments
        rows = [[esc(r.label), num(r.customer_count), pct(r.customer_ratio), num(r.selected_count),
                 pct(r.mean_churn_prob), pp(r.mean_uplift_score), num(r.mean_predicted_clv_12m),
                 num(r.mean_priority_score, 1)] for r in b.itertuples()]
        table([("세그먼트", False), ("고객 수", True), ("비율", True), ("발송", True), ("평균 이탈", True),
               ("평균 Uplift", True), ("평균 CLV", True), ("평균 Priority", True)], rows)


def footer(data_dir):
    st.html('<div class="footer"><p>데이터: Release <code>final-strategy-datasets-v1</code> · '
            f'<code>python src/dashboard_data.py</code>로 <code>{esc(display_path(data_dir))}</code>에 받습니다.</p>'
            '<p>화면 오른쪽 위의 새로고침을 눌러야 파일을 다시 읽습니다. 발송 기능과 연결되어 있지 않습니다.</p></div>')


def main():
    css()
    settings = D.read_settings()
    SETTINGS.update(settings)
    data_dir = settings["data_dir"]
    try:
        data = load_data(str(data_dir))
        error = None
    except (FileNotFoundError, ValueError) as exc:
        data, error = None, str(exc)
    topbar(data, data_dir)
    hero(data)
    if data is None:
        empty_state(data_dir, error)
        footer(data_dir)
        return
    requested = st.query_params.get("tab")   # ?tab=3 처럼 번호로 특정 탭을 바로 연다
    default = TABS[int(requested)] if requested and requested.isdigit() and int(requested) < len(TABS) else None
    for tab, render in zip(st.tabs(list(TABS), default=default), (tab_overview, tab_churn, tab_uplift, tab_clv, tab_budget, tab_ab,
                                                 tab_targets, tab_segments)):
        with tab:
            render(data)
    footer(data_dir)


main()
