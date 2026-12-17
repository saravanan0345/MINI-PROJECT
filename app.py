"""NGO Donation Insight & Thank-You Writer — Streamlit analytics and AI communications app."""
import html
import io
import json
import os
import re
import zipfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

try:
    from groq import Groq
except Exception:
    Groq = None

load_dotenv()

REQUIRED_COLUMNS = {
    "donation_id", "donor_ref", "campaign", "donation_date",
    "amount", "donor_type", "first_time",
}
ALLOWED_DONOR_TYPES = {"individual", "corporate"}
FIRST_TIME_TRUE = {"true", "1", "yes"}
FIRST_TIME_FALSE = {"false", "0", "no"}

BRAND_PRIMARY = "#0F766E"
BRAND_PRIMARY_DARK = "#0B4F4A"
BRAND_ACCENT = "#D97706"
BRAND_SOFT = "#CCFBF1"
PALETTE = ["#0F766E", "#0D9488", "#14B8A6", "#D97706", "#334155", "#0284C7"]
FALLBACK_BODY = "We are grateful for your support and the positive impact it helps create."


def normalize_input_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Accept PDF-style 'donated_on' header when 'donation_date' is absent."""
    if df is not None and "donated_on" in df.columns and "donation_date" not in df.columns:
        return df.rename(columns={"donated_on": "donation_date"})
    return df


def validate_csv(df: pd.DataFrame) -> None:
    if df is None or df.empty:
        raise ValueError("The uploaded CSV is empty.")
    actual = set(df.columns)
    missing = sorted(REQUIRED_COLUMNS - actual)
    extra = sorted(actual - REQUIRED_COLUMNS)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    if extra:
        raise ValueError("Unexpected columns: " + ", ".join(extra) + ". Required columns must be exact.")


def clean_donation_data(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_input_columns(df)
    validate_csv(df)
    cleaned = df.copy()

    missing_mask = cleaned[list(REQUIRED_COLUMNS)].isna().any(axis=1)
    missing_mask |= cleaned[list(REQUIRED_COLUMNS)].apply(
        lambda row: row.astype(str).str.strip().eq("").any(), axis=1
    )
    if missing_mask.any():
        rows = (missing_mask[missing_mask].index + 2).tolist()[:10]
        raise ValueError("Missing values found in required cells at CSV rows: " + ", ".join(map(str, rows)) + ".")

    if cleaned["campaign"].astype(str).str.strip().eq("").any():
        raise ValueError("Campaign cannot be blank.")

    cleaned["campaign"] = cleaned["campaign"].astype(str).str.strip()
    cleaned["donor_ref"] = cleaned["donor_ref"].astype(str).str.strip()
    cleaned["donation_id"] = cleaned["donation_id"].astype(str).str.strip()

    numeric_amount = pd.to_numeric(cleaned["amount"], errors="coerce")
    if (
        numeric_amount.isna().any()
        or (numeric_amount <= 0).any()
        or (~numeric_amount.map(lambda x: pd.notna(x) and abs(float(x)) != float("inf"))).any()
    ):
        raise ValueError("All amount values must be valid positive numbers.")
    cleaned["amount"] = numeric_amount.astype(float)

    cleaned["donation_date"] = pd.to_datetime(cleaned["donation_date"], errors="coerce")
    if cleaned["donation_date"].isna().any():
        raise ValueError("Invalid donation date found. Use an ISO date such as YYYY-MM-DD.")

    cleaned["donor_type"] = cleaned["donor_type"].astype(str).str.strip().str.lower()
    invalid_types = sorted(set(cleaned["donor_type"]) - ALLOWED_DONOR_TYPES)
    if invalid_types:
        raise ValueError("Invalid donor_type value(s): " + ", ".join(invalid_types) + ". Use individual or corporate.")

    first_raw = cleaned["first_time"].astype(str).str.strip().str.lower()
    invalid_first = sorted(set(first_raw) - (FIRST_TIME_TRUE | FIRST_TIME_FALSE))
    if invalid_first:
        raise ValueError("Invalid first_time value(s): " + ", ".join(invalid_first) + ". Use true/false or 1/0 or yes/no.")
    cleaned["first_time"] = first_raw.isin(FIRST_TIME_TRUE)

    if cleaned["donation_id"].duplicated().any():
        raise ValueError("donation_id values must be unique.")
    return cleaned


def calculate_analytics(df: pd.DataFrame) -> dict:
    first_count = int(df["first_time"].sum())
    repeat_count = int(len(df) - first_count)
    total_amount = float(df["amount"].sum())
    corp_mask = df["donor_type"] == "corporate"
    corporate_amount = float(df.loc[corp_mask, "amount"].sum())

    campaign_summary = (
        df.groupby("campaign", as_index=False)
        .agg(
            donations=("donation_id", "count"),
            amount=("amount", "sum"),
            average=("amount", "mean"),
            repeat_donors=("first_time", lambda s: int((~s).sum())),
        )
        .sort_values("amount", ascending=False)
    )
    campaign_summary["share_pct"] = (
        (campaign_summary["amount"] / total_amount * 100.0) if total_amount else 0.0
    )

    monthly_totals = (
        df.assign(month=df["donation_date"].dt.to_period("M").astype(str))
        .groupby("month", as_index=False)
        .agg(amount=("amount", "sum"), donations=("donation_id", "count"))
        .sort_values("month")
    )

    return {
        "total_count": int(len(df)),
        "total_amount": total_amount,
        "average_amount": float(df["amount"].mean()),
        "median_amount": float(df["amount"].median()),
        "campaign_totals": campaign_summary[["campaign", "amount"]],
        "campaign_summary": campaign_summary,
        "monthly_totals": monthly_totals,
        "first_count": first_count,
        "repeat_count": repeat_count,
        "first_rate": float(first_count / len(df)) if len(df) else 0.0,
        "repeat_rate": float(repeat_count / len(df)) if len(df) else 0.0,
        "individual_count": int((df["donor_type"] == "individual").sum()),
        "corporate_count": int(corp_mask.sum()),
        "corporate_amount": corporate_amount,
        "corporate_share": float(corporate_amount / total_amount) if total_amount else 0.0,
    }


def mask_donor_ref(donor_ref: str) -> str:
    value = str(donor_ref).strip()
    match = re.match(r"^([A-Za-z]+)-(.+)$", value)
    return f"{match.group(1)}-****" if match else "DONOR-****"


def validate_ai_letter_text(text: str) -> bool:
    """AI letter body must contain no digits or numeric-looking sequences."""
    return not bool(re.search(r"\d", text or ""))


def format_currency(amount: float) -> str:
    return f"₹{amount:,.2f}"


def build_thank_you_letter(row: pd.Series, ai_body: str) -> str:
    body = ai_body.strip() if ai_body else FALLBACK_BODY
    if not validate_ai_letter_text(body):
        body = FALLBACK_BODY
    status = "first-time" if bool(row["first_time"]) else "repeat"
    return (
        f"Dear {mask_donor_ref(row['donor_ref'])},\n\n"
        f"Thank you for your {status} donation.\n\n"
        f"Donation details:\nAmount: {format_currency(float(row['amount']))}\nCampaign: {row['campaign']}\n\n"
        f"{body}\n\n"
        "With sincere gratitude,\nThe NGO Team"
    )


def _clean_api_key(raw: object) -> str:
    val = str(raw or "").strip().strip('"').strip("'").strip()
    if val.upper().startswith("GROQ_API_KEY="):
        val = val.split("=", 1)[1].strip().strip('"').strip("'").strip()
    if val.lower().startswith("bearer "):
        val = val[7:].strip()
    return val


def get_groq_key() -> str:
    try:
        for candidate in ("GROQ_API_KEY", "groq_api_key"):
            if candidate in st.secrets:
                val = _clean_api_key(st.secrets[candidate])
                if val:
                    return val
        for section in st.secrets.values():
            if hasattr(section, "get"):
                val = _clean_api_key(section.get("GROQ_API_KEY", "") or section.get("groq_api_key", ""))
                if val:
                    return val
    except Exception:
        pass

    env_key = _clean_api_key(os.getenv("GROQ_API_KEY", ""))
    if env_key:
        return env_key

    local_secrets = Path(__file__).parent / ".streamlit" / "secrets.toml"
    if local_secrets.is_file():
        try:
            import tomllib
            data = tomllib.loads(local_secrets.read_text(encoding="utf-8"))
            val = _clean_api_key(data.get("GROQ_API_KEY", "") or data.get("groq_api_key", ""))
            if val:
                return val
        except Exception:
            pass
    return ""


def call_groq_chat(system_prompt: str, user_prompt: str, api_key: str) -> str:
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing. Add it to .streamlit/secrets.toml or your .env file.")
    if Groq is None:
        raise ImportError("The groq SDK is not installed. Install requirements.txt.")
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=700,
    )
    return (response.choices[0].message.content or "").strip()


def groq_error_message(exc: Exception) -> str:
    name = exc.__class__.__name__.lower()
    message = str(exc)
    if "GROQ_API_KEY" in message:
        return "Groq API key is missing. Add it to Streamlit Secrets or your environment variables."
    if "rate" in name or "429" in message:
        return "Groq rate limit reached. Please wait and try again."
    if "auth" in name:
        return (
            "Groq authentication failed (401). Your configured GROQ_API_KEY was rejected by Groq — "
            "create a fresh active key in Groq Console, set GROQ_API_KEY = \"gsk_...\" in Streamlit Cloud "
            "Settings → Secrets, save, and reboot the app. The key has not been displayed or logged."
        )
    if "api" in name:
        return "Groq API request failed. Verify your connection and try again."
    return f"Groq request could not be completed: {exc.__class__.__name__}."


def monthly_report_markdown(stats: dict, month: str) -> str:
    month_rows = stats["monthly_totals"]
    month_row = month_rows[month_rows["month"] == month]
    month_amount = float(month_row["amount"].iloc[0]) if not month_row.empty else 0.0
    month_count = int(stats.get("month_count", stats["total_count"]))
    top_campaigns = [
        {"campaign": str(r.campaign), "amount": round(float(r.amount), 2)}
        for r in stats["campaign_totals"].head(5).itertuples(index=False)
    ]
    block = {
        "month": month,
        "donation_count": month_count,
        "total_amount": round(month_amount, 2),
        "average_amount": round(month_amount / month_count, 2) if month_count else 0,
        "repeat_rate_percent": round(stats["repeat_rate"] * 100, 1),
        "campaigns": top_campaigns,
    }
    return json.dumps(block, ensure_ascii=False)


def style_plotly(fig: go.Figure, height: int = 340) -> go.Figure:
    """Apply consistent NGO visual styling to Plotly charts."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, Inter, Segoe UI, sans-serif", color="#1E293B", size=12),
        title_font=dict(size=15, color="#0F172A"),
        margin=dict(l=16, r=16, t=46, b=16),
        hoverlabel=dict(bgcolor="#0F172A", font_color="#FFFFFF", bordercolor="#0F172A"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False, linecolor="#E2E8F0", tickfont=dict(color="#475569"))
    fig.update_yaxes(gridcolor="#EEF2F6", zeroline=False, tickfont=dict(color="#475569"))
    return fig


def load_css() -> None:
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }
    h1, h2, h3, .ngo-hero-title {
        font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif !important;
        letter-spacing: -0.02em;
    }
    .block-container {
        max-width: 1240px;
        padding-top: 1.4rem;
        padding-bottom: 3rem;
    }
    /* Hero Banner */
    .ngo-hero {
        background: linear-gradient(135deg, #0B4F4A 0%, #0F766E 55%, #115E59 100%);
        border-radius: 16px;
        padding: 1.5rem 1.75rem;
        color: #FFFFFF;
        margin-bottom: 1.15rem;
        box-shadow: 0 10px 28px rgba(15, 118, 110, 0.16);
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
    }
    .ngo-hero-badge {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.25);
        padding: 0.24rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.5rem;
        color: #CCFBF1;
    }
    .ngo-hero-title {
        font-size: 1.7rem;
        font-weight: 800;
        margin: 0;
        line-height: 1.2;
        color: #FFFFFF;
    }
    .ngo-hero-sub {
        font-size: 0.94rem;
        margin: 0.35rem 0 0 0;
        color: #E2F8F5;
    }
    .ngo-hero-pill {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.24);
        border-radius: 12px;
        padding: 0.65rem 1rem;
        text-align: right;
        backdrop-filter: blur(6px);
    }
    .ngo-hero-pill-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #CCFBF1;
        font-weight: 600;
    }
    .ngo-hero-pill-val {
        font-size: 1.05rem;
        font-weight: 700;
        color: #FFFFFF;
        margin-top: 0.15rem;
    }

    /* KPI Cards */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #0F766E;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        height: 100%;
    }
    .kpi-card.accent {
        border-top-color: #D97706;
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif;
        font-size: 1.65rem;
        font-weight: 800;
        color: #0F172A;
        font-variant-numeric: tabular-nums;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.82rem;
        color: #475569;
        margin-top: 0.35rem;
    }

    /* Filter / Info strip */
    .context-strip {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.6rem 1rem;
        font-size: 0.86rem;
        color: #334155;
        margin-bottom: 1rem;
    }

    /* Letter Stationery Card */
    .letter-card {
        background: #FFFFFF;
        border: 1px solid #DCE5E2;
        border-radius: 14px;
        padding: 1.35rem 1.5rem;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
        margin-bottom: 0.75rem;
    }
    .letter-card-header {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.5rem;
        padding-bottom: 0.8rem;
        margin-bottom: 1rem;
        border-bottom: 1px dashed #CBD5E1;
    }
    .letter-id {
        font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif;
        font-weight: 700;
        font-size: 1rem;
        color: #0F172A;
    }
    .chip {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-left: 0.25rem;
    }
    .chip-teal { background: #CCFBF1; color: #0F766E; }
    .chip-amber { background: #FEF3C7; color: #B45309; }
    .chip-slate { background: #F1F5F9; color: #334155; }
    .chip-green { background: #DCFCE7; color: #166534; }
    .letter-body {
        white-space: pre-wrap;
        font-family: 'Georgia', 'Times New Roman', serif;
        font-size: 0.98rem;
        line-height: 1.65;
        color: #1E293B;
        background: #FCFDFC;
        border-left: 3px solid #0F766E;
        padding: 0.9rem 1.1rem;
        border-radius: 0 8px 8px 0;
    }

    /* Sidebar status pill */
    .sidebar-card {
        background: #FFFFFF;
        border: 1px solid #DCE5E2;
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
        margin-bottom: 0.75rem;
        font-size: 0.84rem;
        color: #1E293B;
    }
    .status-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        margin-right: 6px;
    }
    .dot-ok { background: #16A34A; }
    .dot-warn { background: #D97706; }

    /* Streamlit native container polish */
    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0F766E;
        border-radius: 10px;
        padding: 0.85rem 1rem;
    }
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
    }
    .stDownloadButton > button {
        border-radius: 8px;
        font-weight: 600;
    }
    </style>
    """, unsafe_allow_html=True)


def render_hero(source_label: str, record_count: int) -> None:
    safe_source = html.escape(source_label)
    st.markdown(f"""
    <div class="ngo-hero">
        <div>
            <div class="ngo-hero-badge">AI-41 · NGO Donation Insight &amp; Thank-You Writer</div>
            <div class="ngo-hero-title">NGO Donation Insight Studio</div>
            <p class="ngo-hero-sub">Analyse giving trends with pandas, craft verified thank-you letters, and brief your board in one click.</p>
        </div>
        <div class="ngo-hero-pill">
            <div class="ngo-hero-pill-label">Active Dataset</div>
            <div class="ngo-hero-pill-val">{record_count:,} Records · {safe_source}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_kpi_card(label: str, value: str, subtitle: str, accent: bool = False) -> None:
    cls = "kpi-card accent" if accent else "kpi-card"
    st.markdown(f"""
    <div class="{cls}">
        <div class="kpi-label">{html.escape(label)}</div>
        <div class="kpi-value">{html.escape(value)}</div>
        <div class="kpi-sub">{html.escape(subtitle)}</div>
    </div>
    """, unsafe_allow_html=True)


def page_dashboard(df: pd.DataFrame) -> None:
    st.sidebar.markdown("### Dashboard Filters")
    campaigns = ["All campaigns"] + sorted(df["campaign"].unique().tolist())
    selected_campaign = st.sidebar.selectbox("Campaign", campaigns)

    donor_type_filter = st.sidebar.segmented_control(
        "Donor type", ["All", "Individual", "Corporate"], default="All"
    ) or "All"

    min_date = df["donation_date"].min().date()
    max_date = df["donation_date"].max().date()
    date_selection = st.sidebar.date_input(
        "Date range", (min_date, max_date), min_value=min_date, max_value=max_date
    )

    filtered = df.copy()
    if selected_campaign != "All campaigns":
        filtered = filtered[filtered["campaign"] == selected_campaign]
    if donor_type_filter != "All":
        filtered = filtered[filtered["donor_type"] == donor_type_filter.lower()]

    if isinstance(date_selection, (tuple, list)):
        if len(date_selection) == 2:
            start_date, end_date = date_selection
            filtered = filtered[
                (filtered["donation_date"].dt.date >= start_date)
                & (filtered["donation_date"].dt.date <= end_date)
            ]
        elif len(date_selection) == 1:
            start_date = end_date = date_selection[0]
            filtered = filtered[filtered["donation_date"].dt.date == start_date]
    else:
        start_date = end_date = date_selection
        filtered = filtered[filtered["donation_date"].dt.date == start_date]

    if filtered.empty:
        st.warning("No donation records match the selected filters. Adjust the sidebar filters to view analytics.")
        return

    stats = calculate_analytics(filtered)
    date_span = f"{filtered['donation_date'].min().strftime('%d %b %Y')} – {filtered['donation_date'].max().strftime('%d %b %Y')}"
    st.markdown(
        f'<div class="context-strip">Showing <strong>{stats["total_count"]:,}</strong> of {len(df):,} records '
        f'· Campaign: <strong>{html.escape(selected_campaign)}</strong> '
        f'· Type: <strong>{html.escape(donor_type_filter)}</strong> '
        f'· Period: <strong>{date_span}</strong></div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Total Raised",
            format_currency(stats["total_amount"]),
            f"Across {stats['total_count']:,} verified donations",
        )
    with c2:
        render_kpi_card(
            "Average Gift Size",
            format_currency(stats["average_amount"]),
            f"Median gift: {format_currency(stats['median_amount'])}",
        )
    with c3:
        render_kpi_card(
            "Repeat Donor Rate",
            f"{stats['repeat_rate']:.1%}",
            f"{stats['repeat_count']:,} repeat · {stats['first_count']:,} first-time",
            accent=True,
        )
    with c4:
        render_kpi_card(
            "Donor Mix",
            f"{stats['individual_count']:,} / {stats['corporate_count']:,}",
            f"Individual vs Corporate ({stats['corporate_share']:.1%} of funds)",
        )

    st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)

    chart_col, donor_col = st.columns([1.45, 1])
    with chart_col:
        with st.container(border=True):
            camp_df = stats["campaign_totals"].sort_values("amount", ascending=True)
            fig = px.bar(
                camp_df,
                x="amount",
                y="campaign",
                orientation="h",
                title="Giving by Campaign",
                labels={"amount": "Total Amount (₹)", "campaign": ""},
                color="amount",
                color_continuous_scale=["#5EEAD4", "#0F766E"],
                text=camp_df["amount"].map(lambda v: f"₹{v:,.0f}"),
            )
            fig.update_traces(textposition="outside", cliponaxis=False, hovertemplate="%{y}<br>₹%{x:,.2f}<extra></extra>")
            fig.update_coloraxes(showscale=False)
            style_plotly(fig, height=340)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    with donor_col:
        with st.container(border=True):
            donor_counts = pd.DataFrame({
                "Donor type": ["Individual", "Corporate"],
                "Count": [stats["individual_count"], stats["corporate_count"]],
            })
            fig = px.pie(
                donor_counts,
                names="Donor type",
                values="Count",
                title="Donor Type Split",
                hole=0.58,
                color="Donor type",
                color_discrete_map={"Individual": BRAND_PRIMARY, "Corporate": BRAND_ACCENT},
            )
            fig.update_traces(
                textinfo="percent+label",
                hovertemplate="%{label}: %{value} donations (%{percent})<extra></extra>",
            )
            fig.add_annotation(
                text=f"<b>{stats['total_count']}</b><br><span style='font-size:11px;color:#64748B'>gifts</span>",
                x=0.5, y=0.5, showarrow=False, font=dict(size=16, color="#0F172A"),
            )
            style_plotly(fig, height=340)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    trend_col, retention_col = st.columns([1.45, 1])
    with trend_col:
        with st.container(border=True):
            monthly_df = stats["monthly_totals"]
            fig = px.area(
                monthly_df,
                x="month",
                y="amount",
                markers=True,
                title="Monthly Donation Trend",
                labels={"amount": "Amount (₹)", "month": "Month"},
            )
            fig.update_traces(
                line=dict(color=BRAND_PRIMARY, width=3),
                marker=dict(color=BRAND_ACCENT, size=8, line=dict(color="#FFFFFF", width=1.5)),
                fillcolor="rgba(15, 118, 110, 0.12)",
                hovertemplate="Month: %{x}<br>Raised: ₹%{y:,.2f}<extra></extra>",
            )
            style_plotly(fig, height=320)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    with retention_col:
        with st.container(border=True):
            status_df = pd.DataFrame({
                "Donor Status": ["First-time", "Repeat"],
                "Donations": [stats["first_count"], stats["repeat_count"]],
            })
            fig = px.bar(
                status_df,
                x="Donor Status",
                y="Donations",
                title="First-Time vs Repeat Donors",
                text="Donations",
                color="Donor Status",
                color_discrete_map={"First-time": "#0D9488", "Repeat": BRAND_ACCENT},
            )
            fig.update_traces(textposition="outside", showlegend=False, width=0.45)
            style_plotly(fig, height=320)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    tab_summary, tab_records = st.tabs(["Campaign Breakdown", "Donation Records (CSV Preview)"])
    with tab_summary:
        summary_display = stats["campaign_summary"].copy()
        summary_display.columns = ["Campaign", "Donations", "Total Raised (₹)", "Average Gift (₹)", "Repeat Donors", "Share (%)"]
        st.dataframe(
            summary_display,
            width="stretch",
            hide_index=True,
            column_config={
                "Donations": st.column_config.NumberColumn(format="%d"),
                "Total Raised (₹)": st.column_config.NumberColumn(format="₹%,.2f"),
                "Average Gift (₹)": st.column_config.NumberColumn(format="₹%,.2f"),
                "Repeat Donors": st.column_config.NumberColumn(format="%d"),
                "Share (%)": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100),
            },
        )

    with tab_records:
        display = filtered.copy()
        display["donation_date"] = display["donation_date"].dt.strftime("%Y-%m-%d")
        display["first_time"] = display["first_time"].map(lambda v: "Yes" if v else "No")
        display["donor_type"] = display["donor_type"].str.title()
        display["donor_ref"] = display["donor_ref"].map(mask_donor_ref)
        st.dataframe(
            display,
            width="stretch",
            hide_index=True,
            column_config={
                "donation_id": "Donation ID",
                "donor_ref": "Masked Donor",
                "campaign": "Campaign",
                "donation_date": "Donated On",
                "amount": st.column_config.NumberColumn("Amount (₹)", format="₹%,.2f"),
                "donor_type": "Donor Type",
                "first_time": "First Time",
            },
        )


def render_letter_card(row: pd.Series, letter_text: str, safety_passed: bool) -> None:
    status_label = "First-time Donor" if bool(row["first_time"]) else "Repeat Donor"
    status_cls = "chip-teal" if bool(row["first_time"]) else "chip-amber"
    safety_label = "Safety Check Passed" if safety_passed else "Fallback Safe Body Used"
    safety_cls = "chip-green" if safety_passed else "chip-amber"
    safe_id = html.escape(str(row["donation_id"]))
    safe_camp = html.escape(str(row["campaign"]))
    safe_amt = html.escape(format_currency(float(row["amount"])))
    safe_body = html.escape(letter_text)

    st.markdown(f"""
    <div class="letter-card">
        <div class="letter-card-header">
            <div class="letter-id">{safe_id} · {html.escape(mask_donor_ref(row['donor_ref']))}</div>
            <div>
                <span class="chip {status_cls}">{status_label}</span>
                <span class="chip chip-slate">{safe_camp} · {safe_amt}</span>
                <span class="chip {safety_cls}">{safety_label}</span>
            </div>
        </div>
        <div class="letter-body">{safe_body}</div>
    </div>
    """, unsafe_allow_html=True)


def page_thank_you(df: pd.DataFrame) -> None:
    st.markdown("### Thank-You Letter Studio")
    st.caption(
        "Generate warm, accurate donor letters in one click. Exact amounts, campaigns, and masked IDs are "
        "injected by Python — the LLM never handles numbers or personal data."
    )

    ctrl_col, preview_col = st.columns([1, 1.35], gap="large")

    with ctrl_col:
        with st.container(border=True):
            st.markdown("#### 1. Filter & Select Donors")
            f1, f2 = st.columns(2)
            with f1:
                camp_filter = st.selectbox("Campaign filter", ["All"] + sorted(df["campaign"].unique().tolist()), key="ty_camp")
            with f2:
                status_filter = st.selectbox("Donor status", ["All", "First-time", "Repeat"], key="ty_status")

            subset = df.copy()
            if camp_filter != "All":
                subset = subset[subset["campaign"] == camp_filter]
            if status_filter == "First-time":
                subset = subset[subset["first_time"]]
            elif status_filter == "Repeat":
                subset = subset[~subset["first_time"]]

            labels = {
                f"{row.donation_id} | {row.campaign} | {format_currency(row.amount)} ({'First-time' if row.first_time else 'Repeat'})": row.donation_id
                for row in subset.itertuples(index=False)
            }
            label_list = list(labels.keys())

            if "ty_selected" not in st.session_state:
                st.session_state["ty_selected"] = label_list[:1]
            else:
                st.session_state["ty_selected"] = [x for x in st.session_state["ty_selected"] if x in labels]

            q1, q2, q3 = st.columns(3)
            if q1.button("Pick Top 3", width="stretch", disabled=not label_list):
                st.session_state["ty_selected"] = label_list[:3]
                st.rerun()
            if q2.button("Pick Top 5", width="stretch", disabled=not label_list):
                st.session_state["ty_selected"] = label_list[:5]
                st.rerun()
            if q3.button("Clear", width="stretch"):
                st.session_state["ty_selected"] = []
                st.rerun()

            selected_labels = st.multiselect(
                f"Records ({len(label_list)} matching)",
                label_list,
                key="ty_selected",
            )

            st.markdown("#### 2. Choose Letter Tone")
            tone = st.segmented_control("Tone", ["Warm", "Formal", "Inspirational"], default="Warm") or "Warm"
            st.caption("First-time donors receive a welcoming note; repeat donors receive continued-partnership appreciation.")

            with st.expander("Preview placeholder template", expanded=False):
                st.code(
                    "Dear {donor_ref_masked},\n\n"
                    "Thank you for your {first_time_or_repeat} donation.\n\n"
                    "Donation details:\nAmount: {exact_amount_inr}\nCampaign: {exact_campaign}\n\n"
                    "{ai_generated_2_to_3_sentence_body_with_zero_digits}\n\n"
                    "With sincere gratitude,\nThe NGO Team",
                    language="text",
                )

            key = get_groq_key()
            generate_clicked = st.button(
                f"Generate {len(selected_labels)} Letter(s)" if selected_labels else "Generate Letters",
                type="primary",
                width="stretch",
                disabled=not selected_labels,
            )

    if generate_clicked:
        letters = {}
        shown_errors = set()
        progress = st.progress(0, text="Generating personalised thank-you letters...")
        total = len(selected_labels)
        for idx, label in enumerate(selected_labels, start=1):
            donation_id = labels[label]
            row_series = df[df["donation_id"] == donation_id].iloc[0]
            status = "first-time" if bool(row_series["first_time"]) else "repeat"
            donor_kind = str(row_series["donor_type"])
            tone_instruction = (
                "Welcome this new supporter warmly to our community."
                if status == "first-time"
                else "Express deep appreciation for their continued, recurring partnership."
            )
            safety_passed = True
            try:
                raw_body = call_groq_chat(
                    "You are a concise, warm NGO communications assistant. Produce only a 2-3 sentence thank-you body. "
                    "Never output digits, numbers, currency symbols, campaign names, or donor references. "
                    "Do not include a greeting or closing.",
                    f"Write the body for a {status} {donor_kind} donor. Tone: {tone}. {tone_instruction} "
                    "Do not mention any quantity or campaign.",
                    key,
                )
                if not raw_body or not validate_ai_letter_text(raw_body):
                    safety_passed = False
                    body = FALLBACK_BODY
                else:
                    body = raw_body
            except Exception as exc:
                err_msg = groq_error_message(exc)
                if err_msg not in shown_errors:
                    st.error(err_msg)
                    shown_errors.add(err_msg)
                safety_passed = False
                body = FALLBACK_BODY

            letter = build_thank_you_letter(row_series, body)
            letters[donation_id] = {
                "letter": letter,
                "row": row_series.to_dict(),
                "safety_passed": safety_passed,
            }
            progress.progress(idx / total, text=f"Generated {idx} of {total} letters")
        progress.empty()
        st.session_state["generated_letters"] = letters

    with preview_col:
        letters = st.session_state.get("generated_letters", {})
        if letters:
            head_left, head_right = st.columns([1.4, 1])
            with head_left:
                st.markdown(f"#### Ready Letters ({len(letters)})")
            with head_right:
                zip_buffer = io.BytesIO()
                with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as archive:
                    for did, item in letters.items():
                        archive.writestr(f"thank-you-{did}.txt", item["letter"])
                st.download_button(
                    "Download All (.zip)",
                    zip_buffer.getvalue(),
                    file_name="thank-you-letters.zip",
                    mime="application/zip",
                    type="primary",
                    width="stretch",
                )

            for donation_id, item in letters.items():
                row_series = pd.Series(item["row"])
                render_letter_card(row_series, item["letter"], item["safety_passed"])
                with st.expander(f"Edit or download {donation_id}"):
                    edited = st.text_area("Letter text", item["letter"], height=200, key=f"area-{donation_id}")
                    st.download_button(
                        f"Download {donation_id}.txt",
                        edited,
                        file_name=f"thank-you-{donation_id}.txt",
                        mime="text/plain",
                        key=f"txt-{donation_id}",
                    )
        else:
            with st.container(border=True):
                st.markdown("#### Live Placeholder Preview")
                st.info("Select one or more donors on the left and click **Generate** to produce personalised letters.")
                if selected_labels:
                    sample_id = labels[selected_labels[0]]
                    sample_row = df[df["donation_id"] == sample_id].iloc[0]
                    sample_preview = build_thank_you_letter(
                        sample_row,
                        "[AI-generated 2-3 sentence appreciation body tailored to donor status and tone will appear here — verified to contain zero digits.]",
                    )
                    render_letter_card(sample_row, sample_preview, True)


def page_monthly_report(df: pd.DataFrame) -> None:
    st.markdown("### Board Monthly Fundraising Summary")
    st.caption("Pandas computes all monthly totals and campaign splits; Groq narrates only the verified summary JSON.")

    df = df.copy()
    df["month"] = df["donation_date"].dt.to_period("M").astype(str)
    months = sorted(df["month"].unique(), reverse=True)

    sel_col, btn_col = st.columns([1.2, 1], vertical_alignment="bottom")
    with sel_col:
        month = st.selectbox("Select reporting month", months)
    month_df = df[df["month"] == month]
    stats = calculate_analytics(month_df)
    stats["month_count"] = len(month_df)

    with btn_col:
        generate_report = st.button("Generate Board Summary", type="primary", width="stretch")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Monthly Donations", f"{stats['total_count']:,}", f"Reporting period: {month}")
    with c2:
        render_kpi_card("Total Raised", format_currency(stats["total_amount"]), "Verified pandas sum")
    with c3:
        render_kpi_card("Average Gift", format_currency(stats["average_amount"]), f"Median: {format_currency(stats['median_amount'])}")
    with c4:
        render_kpi_card("Repeat Share", f"{stats['repeat_rate']:.1%}", f"{stats['repeat_count']} repeat donors", accent=True)

    st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

    left_col, right_col = st.columns([1.1, 1.3], gap="large")
    compact = monthly_report_markdown(stats, month)

    with left_col:
        with st.container(border=True):
            fig = px.bar(
                stats["campaign_totals"],
                x="campaign",
                y="amount",
                title=f"Campaign Mix ({month})",
                labels={"campaign": "", "amount": "Amount (₹)"},
                color_discrete_sequence=[BRAND_PRIMARY],
                text=stats["campaign_totals"]["amount"].map(lambda v: f"₹{v:,.0f}"),
            )
            fig.update_traces(textposition="outside", cliponaxis=False)
            style_plotly(fig, height=300)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        with st.expander("Inspect verified JSON sent to Groq", expanded=False):
            st.json(json.loads(compact))

    with right_col:
        key = get_groq_key()
        if generate_report:
            with st.spinner("Drafting board summary from verified metrics..."):
                try:
                    ai_report = call_groq_chat(
                        "You are a factual nonprofit reporting assistant. Explain only the verified values in the supplied JSON. "
                        "Do not invent figures, projections, or recommendations.",
                        f"Using only this verified JSON: {compact}\nWrite a concise Markdown board report with Overview, Key observations, and Considerations.",
                        key,
                    )
                    if not ai_report:
                        raise ValueError("The model returned an empty report.")
                    st.session_state["monthly_report_cache"] = {"month": month, "ai_report": ai_report, "compact": compact}
                except Exception as exc:
                    st.error(groq_error_message(exc))

        cached = st.session_state.get("monthly_report_cache")
        if cached and cached.get("month") == month:
            verified = json.loads(cached["compact"])
            report = (
                f"# Monthly Report - {month}\n\n"
                f"**Verified donation count:** {verified['donation_count']}\n\n"
                f"**Verified total amount:** {format_currency(verified['total_amount'])}\n\n"
                f"**Verified average amount:** {format_currency(verified['average_amount'])}\n\n"
                f"## AI explanation\n{cached['ai_report']}\n"
            )
            with st.container(border=True):
                st.markdown(report)
                d1, d2 = st.columns(2)
                d1.download_button("Download Markdown (.md)", report, f"monthly-report-{month}.md", "text/markdown", width="stretch")
                d2.download_button("Download Text (.txt)", report, f"monthly-report-{month}.txt", "text/plain", width="stretch")
        else:
            with st.container(border=True):
                st.markdown("#### Board Executive Brief")
                st.info("Click **Generate Board Summary** above to create a verified Markdown brief for this month.")


def page_about() -> None:
    st.markdown("### Responsible AI & Architecture")
    st.caption("Designed around strict data verification, privacy-preserving prompts, and deterministic financial accuracy.")

    a1, a2, a3 = st.columns(3)
    with a1:
        with st.container(border=True):
            st.markdown("#### 1. Critical AI Rule")
            st.markdown(
                "- All counts, totals, averages, and rates are computed exclusively with **pandas**.\n"
                "- Exact donation amounts and campaign names are inserted by **Python**.\n"
                "- Every Groq letter body is scanned with regex (`validate_ai_letter_text`) and rejected if any digit appears."
            )
    with a2:
        with st.container(border=True):
            st.markdown("#### 2. Privacy & Secrets")
            st.markdown(
                "- Uses synthetic records in `data/donations.csv` with zero real PII.\n"
                "- Donor IDs are masked (`DNR-****`) before display or letter assembly.\n"
                "- `GROQ_API_KEY` is read solely from `st.secrets` or `.env` and never logged or shown in the UI."
            )
    with a3:
        with st.container(border=True):
            st.markdown("#### 3. Scoped AI Workflow")
            st.markdown(
                "- Never pastes raw CSV tables into LLM prompts.\n"
                "- Thank-you prompts receive only donor status (`first-time`/`repeat`), type, and tone.\n"
                "- Board summaries receive only a compact verified monthly JSON block."
            )

    with st.container(border=True):
        st.markdown("#### Technology Stack")
        st.markdown("`Streamlit` · `Pandas` · `Plotly` · `Groq API` · `python-dotenv` · `Python zipfile` · `pytest`")


def main() -> None:
    st.set_page_config(
        page_title="NGO Donation Insight & Thank-You Writer",
        layout="wide",
        page_icon=":material/volunteer_activism:",
    )
    load_css()

    with st.sidebar:
        st.markdown("## NGO Insight")
        st.caption("AI-41 · Placement Training Project")

        groq_key = get_groq_key()
        if not groq_key:
            dot_cls = "dot-warn"
            api_text = "Groq API key missing"
        elif groq_key.startswith("gsk_"):
            dot_cls = "dot-ok"
            api_text = "Groq API configured"
        else:
            dot_cls = "dot-warn"
            api_text = "Groq key format invalid (expected gsk_...)"
        st.markdown(
            f'<div class="sidebar-card">'
            f'<div><span class="status-dot {dot_cls}"></span><strong>{api_text}</strong></div>'
            f'<div style="color:#64748B;margin-top:4px;">Privacy mode: Masked donor IDs</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown("### Dataset Source")
        uploaded = st.file_uploader("Upload donations CSV", type=["csv"], help="Upload a CSV matching the required 7-column schema.")
        with st.popover("Required CSV columns", width="stretch"):
            st.markdown(
                "- `donation_id` (unique ID)\n"
                "- `donor_ref` (masked donor ID)\n"
                "- `campaign` (non-blank)\n"
                "- `donation_date` or `donated_on` (`YYYY-MM-DD`)\n"
                "- `amount` (positive number in INR)\n"
                "- `donor_type` (`individual` / `corporate`)\n"
                "- `first_time` (`yes` / `no`, `true` / `false`, `1` / `0`)"
            )

    data_path = Path(__file__).parent / "data" / "donations.csv"
    try:
        if uploaded is not None:
            if uploaded.size == 0:
                raise ValueError("The uploaded CSV is empty.")
            raw = pd.read_csv(uploaded)
            source_label = uploaded.name
        else:
            raw = pd.read_csv(data_path)
            source_label = "Sample CSV"
        df = clean_donation_data(raw)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        st.error(f"CSV could not be read: {exc}")
        st.stop()
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    render_hero(source_label, len(df))

    nav_options = ["Dashboard", "Thank-you Studio", "Monthly Report", "Responsible AI"]
    page = st.segmented_control(
        "Workspace",
        nav_options,
        default="Dashboard",
        label_visibility="collapsed",
    ) or "Dashboard"

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    if page == "Dashboard":
        page_dashboard(df)
    elif page == "Thank-you Studio":
        page_thank_you(df)
    elif page == "Monthly Report":
        page_monthly_report(df)
    else:
        page_about()


if __name__ == "__main__":
    main()
