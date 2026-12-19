"""Budget Leak Detector – månadsöversikt."""
import hashlib

import altair as alt
import pandas as pd
import streamlit as st

from bank_import import read_bank_file
from finance import (
    OUT, IN, TRANSFER, SETTLEMENT, prepare_ledger, apply_own_transfers,
    currency_of, month_view, month_totals, category_totals, category_detail,
    swish_people,
)

st.set_page_config(page_title="Budget Leak Detector", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
    /* Ljust färgschema och inga Streamlit-menyknappar. */
    :root, .stApp { color-scheme: light; }
    #MainMenu,
    [data-testid="stMainMenu"],
    [data-testid="stMainMenuButton"],
    [data-testid="stAppDeployButton"],
    .stAppDeployButton { display: none !important; }
    .stApp { background-color: #FDF2F8; color: #4A1942; }
    [data-testid="stSidebar"] { background-color: #FCE4EC; }
    [data-testid="stHeader"] { background-color: #FDF2F8; }
    .stApp h1, .stApp h2, .stApp h3 { color: #AD1457 !important; }
    .block-container, [data-testid="stMainBlockContainer"] {
        max-width: 1440px; padding: 4rem 1.5rem 1.2rem;
    }
    /* Kompakt, men med läsbara radavstånd och luft mellan text och kort. */
    [data-testid="stVerticalBlock"] { gap: 0.95rem !important; }
    [data-testid="stHorizontalBlock"] { gap: 0.9rem; }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.85rem !important; }
    [data-testid="stHeading"] { margin-bottom: 0.2rem !important; }
    .stApp h1, .stApp h2, .stApp h3 {
        line-height: 1.3 !important; margin: 0 !important;
        padding: 0.15rem 0 0.4rem !important;
    }
    .stApp h1 { font-size: 1.85rem; }
    .stApp h2 { font-size: 1.3rem; }
    .stApp h3 { font-size: 1.1rem; }
    [data-testid="stCaptionContainer"] {
        padding: 0.1rem 0 0.35rem;
    }
    [data-testid="stCaptionContainer"] p {
        margin: 0 !important; font-size: 0.85rem; line-height: 1.5;
        color: #76556E;
    }
    [data-testid="stTabs"] [role="tablist"] { gap: 0.85rem; margin-bottom: 0.3rem; }
    [data-testid="stMetric"] {
        background-color: #FFFFFF; border: 1px solid #F3C4D7;
        border-radius: 9px; padding: 12px 14px;
    }
    [data-testid="stMetricValue"] { color: #AD1457 !important; font-size: 1.5rem; line-height: 1.4; }
    [data-testid="stMetricLabel"] { font-size: 0.85rem; line-height: 1.4; }
    @media (max-width: 800px) {
        .block-container, [data-testid="stMainBlockContainer"] { padding-left: 0.8rem; padding-right: 0.8rem; }
        [data-testid="stMetricValue"] { font-size: 1.15rem; }
    }
    [data-testid="stTabs"] button[role="tab"] { color: #4A1942 !important; }
    .stButton > button[kind="primary"] {
        background-color: #AD1457; color: #fff; border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

PINKS = ["#AD1457", "#EC407A", "#F48FB1", "#CE93D8", "#9575CD", "#F9A8D4",
         "#F59E0B", "#94A3B8", "#8B5CF6", "#DB2777", "#64748B", "#0D9488"]
GREENS = ["#15803D", "#22C55E", "#4ADE80", "#86EFAC", "#0D9488", "#65A30D",
          "#14B8A6", "#16A34A", "#64748B"]
STANDARD_COLUMNS = ["Date", "Description", "Amount", "Transaction Type",
                    "Category", "Category Source", "Counterparty"]
DISPLAY_NAMES = {
    "Date": "Datum", "Description": "Originaltext", "Amount": "Belopp",
    "Transaction Type": "Riktning", "Category": "Kategori",
    "Category Source": "Kategorikälla", "Counterparty": "Motpart", "Flow": "Flöde",
    "Month": "Månad",
}

def money(value, currency):
    number = f"{float(value):,.2f}".replace(",", " ").replace(".", ",")
    return f"{number} {currency}".strip()

def format_month(value):
    names = ["januari", "februari", "mars", "april", "maj", "juni",
             "juli", "augusti", "september", "oktober", "november", "december"]
    year, month = value.split("-")
    return f"{names[int(month)-1].capitalize()} {year}"

def table(data, columns=None):
    cols = columns or STANDARD_COLUMNS
    shown = data[[c for c in cols if c in data.columns]].copy()
    if "Date" in shown:
        shown["Date"] = pd.to_datetime(shown["Date"]).dt.strftime("%Y-%m-%d")
    if "Transaction Type" in shown:
        shown["Transaction Type"] = shown["Transaction Type"].map({"debit": "Ut", "credit": "In"})
    st.dataframe(shown.rename(columns=DISPLAY_NAMES), hide_index=True, use_container_width=True,
                 height=min(260, 38 + 35 * max(1, len(shown))))

def download(data, filename, key):
    st.download_button("Ladda ned CSV",
        data.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
        file_name=filename, mime="text/csv", key=key)

def donut(data, colors):
    if data.empty:
        st.info("Inga transaktioner i den här gruppen under vald månad.")
        return
    palette = [colors[i % len(colors)] for i in range(len(data))]
    # Reservera plats för både cirkeln och kategorierna under den.
    legend_rows = (len(data) + 1) // 2
    chart_height = max(245, 175 + legend_rows * 22)
    chart = (alt.Chart(data)
        .mark_arc(innerRadius=38, outerRadius=65, stroke="#FFFFFF", strokeWidth=1.5)
        .encode(theta=alt.Theta("Amount:Q", stack=True),
                color=alt.Color("Category:N", title=None,
                    scale=alt.Scale(domain=data["Category"].tolist(), range=palette),
                    legend=alt.Legend(orient="bottom", columns=2, labelLimit=180, labelFontSize=12, rowPadding=5, columnPadding=14, offset=12)),
                tooltip=[alt.Tooltip("Category:N", title="Kategori"),
                         alt.Tooltip("Amount:Q", title="Belopp", format=",.2f")])
        .properties(height=chart_height, background="#FFFFFF")
        .configure_view(stroke=None)
        .configure_legend(labelColor="#4A1942"))
    st.altair_chart(chart, theme=None, use_container_width=True)
    with st.expander("Belopp per kategori"):
        st.dataframe(data.rename(columns={"Category": "Kategori", "Amount": "Summa"}),
                     hide_index=True, use_container_width=True,
                     height=min(250, 38 + 35 * max(1, len(data))))

def bars(data, group, amount, color="#EC407A"):
    if data.empty:
        st.info("Inget att visa för den här perioden.")
        return
    chart = (alt.Chart(data.head(12))
        .mark_bar(color=color, cornerRadiusEnd=4)
        .encode(x=alt.X(f"{amount}:Q", title="Belopp"),
                y=alt.Y(f"{group}:N", sort="-x", title=None,
                        axis=alt.Axis(labelLimit=180)),
                tooltip=[alt.Tooltip(f"{group}:N"), alt.Tooltip(f"{amount}:Q", format=",.2f")])
        .properties(height=max(80, min(220, len(data) * 23)), background="#FFFFFF")
        .configure_axis(labelColor="#4A1942", titleColor="#4A1942", gridColor="#F4CBD9")
        .configure_view(stroke=None))
    st.altair_chart(chart, theme=None, use_container_width=True)

st.title("Budget Leak Detector")
with st.sidebar:
    st.header("Kontoutdrag")
    upload = st.file_uploader("Ladda upp Nordea-fil", type=["xlsx", "csv"],
                              help="Importen använder Bokföringsdag, Rubrik, Belopp och Valuta.")

# Ingen exempeldata eller Kaggle-fil laddas vid start.
if upload is None:
    for key in ("ledger", "ledger_signature", "reserved_count"):
        st.session_state.pop(key, None)
    st.info("Ladda upp ditt kontoutdrag i sidopanelen för att visa din månadsöversikt.")
    st.stop()

try:
    data = upload.getvalue()
    signature = hashlib.sha256(data).hexdigest()
    if st.session_state.get("ledger_signature") != signature:
        normalized = read_bank_file(data, upload.name)
        st.session_state["ledger"] = prepare_ledger(normalized)
        st.session_state["reserved_count"] = normalized.attrs.get("reserved_skipped", 0)
        st.session_state["ledger_signature"] = signature
    base_ledger = st.session_state["ledger"]
    skipped = st.session_state.get("reserved_count", 0)
    if skipped:
        st.sidebar.caption(f"{skipped} reserverade transaktioner exkluderades.")
    dataset_id = signature
except (ValueError, KeyError, OSError) as exc:
    st.error(f"Kunde inte importera filen: {exc}")
    st.stop()

currency = currency_of(base_ledger)
if not currency:
    st.caption("Valuta saknas i datafilen; beloppen visas i datasetets valuta utan omräkning.")

# Manuellt val av egna överföringar: tvetydiga betalningar gissas inte.
with st.sidebar.expander("Egna kontoöverföringar", expanded=False):
    st.caption("Välj bara transaktioner som faktiskt flyttar pengar mellan dina egna konton. "
               "En vanlig Swish eller banköverföring till någon annan ska inte markeras som egen.")
    candidate = base_ledger.loc[base_ledger["Category"].isin(
        ["Swish", "Överföringar (ej bekräftat egna)", "Okategoriserat", "Övriga inbetalningar"])]
    # Bevara samtliga valda rad-ID även när den användarvalda perioden ändras.
    labels = {int(row["Transaction ID"]):
        f'{row["Date"]:%Y-%m-%d} · {row["Description"]} · '
        f'{"−" if row["Transaction Type"]=="debit" else "+"}{money(row["Amount"], currency)} (rad {row["Transaction ID"]})'
        for _, row in candidate.iterrows()}
    own_ids = st.multiselect("Bekräfta egna överföringar", list(labels),
        format_func=lambda x: labels[x], key="own_" + dataset_id)
ledger = apply_own_transfers(base_ledger, own_ids)
months = sorted(ledger["Month"].unique(), reverse=True)
month = st.sidebar.selectbox("Välj månad", months, format_func=format_month,
                             key="month_" + dataset_id)
monthly = month_view(ledger, month)
st.caption(f"{format_month(month)} · Bokförda {monthly.Date.min():%Y-%m-%d} – {monthly.Date.max():%Y-%m-%d}")
tot = month_totals(monthly)
out_cats = category_totals(monthly, OUT)
in_cats = category_totals(monthly, IN)
metric_cols = st.columns(4)
metric_cols[0].metric("Utgående betalningar", money(tot["outgoing"], currency))
metric_cols[1].metric("Inbetalningar", money(tot["incoming"], currency))
metric_cols[2].metric("Netto", money(tot["net"], currency), help="Visade betalningsflöden, inte saldo eller sparande. Exklusive egna överföringar och identifierade kreditkortsavräkningar.")
metric_cols[3].metric("Bokförda transaktioner", tot["count"])


tabs = st.tabs(["Översikt", "Utgifter", "Inbetalningar", "Överföringar"])

with tabs[0]:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Vad har jag lagt pengar på?")
        donut(out_cats, PINKS)
    with c2:
        st.subheader("Varifrån kommer pengarna?")
        donut(in_cats, GREENS)
    with st.expander("Kassaflöde inklusive överföringar"):
        c1, c2, c3 = st.columns(3)
        c1.metric("Alla insättningar", money(tot["all_in"], currency))
        c2.metric("Alla uttag", money(tot["all_out"], currency))
        c3.metric("Netto i filen", money(tot["all_net"], currency))
    unknown = int((monthly["Category"] == "Okategoriserat").sum())
    if unknown:
        st.info(f"{unknown} utgående transaktioner kunde inte kategoriseras säkert och visas som Okategoriserat.")
    with st.expander("Alla bokförda transaktioner denna månad"):
        table(monthly, STANDARD_COLUMNS + ["Flow"])
        download(monthly, f"transaktioner_{month}.csv", "all_month")

def show_swish(monthly, key):
    outgoing = swish_people(monthly, "debit")
    incoming = swish_people(monthly, "credit")
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Swish skickat", money(outgoing["Belopp"].sum(), currency))
        st.write("Personer / motparter du har swishat")
        if outgoing.empty:
            st.info("Ingen utgående Swish den här månaden.")
        else:
            st.dataframe(outgoing, hide_index=True, use_container_width=True)
    with c2:
        st.metric("Swish mottaget", money(incoming["Belopp"].sum(), currency))
        st.write("Personer / motparter som har swishat dig")
        if incoming.empty:
            st.info("Ingen inkommande Swish den här månaden.")
        else:
            st.dataframe(incoming, hide_index=True, use_container_width=True)
    st.caption("Motparten hämtas ur bankens text. Namnvarianter kan fortfarande visas separat.")
    swish = category_detail(monthly, "Swish")
    with st.expander("Alla Swish-transaktioner"):
        table(swish)
        download(swish, f"swish_{month}.csv", "swish_" + key)

def show_category_panel(flow, grouped, key, palette):
    options = grouped["Category"].tolist()
    # Visa Swish-detaljer även om riktningen har noll, om motsatt riktning finns.
    if "Swish" not in options and (monthly["Category"] == "Swish").any():
        options.append("Swish")
    if not options:
        st.info("Ingen kategori att öppna för den här perioden.")
        return
    category = st.selectbox("Välj kategori för detaljer", options, key=f"detail_{key}_{month}_{dataset_id}")
    if category == "Swish":
        show_swish(monthly, key)
        return
    details = category_detail(monthly, category, flow)
    left, right = st.columns(2)
    left.metric("Summa", money(details["Amount"].sum(), currency))
    right.metric("Antal transaktioner", len(details))
    group = details.groupby("Counterparty", as_index=False)["Amount"].sum().sort_values("Amount", ascending=False)
    chart_col, table_col = st.columns([2, 3])
    with chart_col:
        bars(group, "Counterparty", "Amount", palette[0])
    with table_col:
        table(details)
    download(details, f"kategori_{key}_{month}.csv", "cat_" + key)

with tabs[1]:
    st.subheader("Utgående betalningar")
    st.caption("Utgående Swish och obekräftade banköverföringar visas som separata kategorier, "
               "men behöver inte motsvara konsumtion.")
    show_category_panel(OUT, out_cats, "out", PINKS)

with tabs[2]:
    st.subheader("Inbetalningar")
    st.caption("Lön, studiemedel, Swish och övriga inbetalningar. En inbetalning är inte alltid ny inkomst.")
    show_category_panel(IN, in_cats, "in", GREENS)

with tabs[3]:
    st.subheader("Egna kontoöverföringar")
    c1, c2 = st.columns(2)
    c1.metric("Till egna konton / in", money(tot["own_in"], currency))
    c2.metric("Från kontot / ut", money(tot["own_out"], currency))
    own = monthly.loc[monthly["Flow"] == TRANSFER]
    if own.empty:
        st.info("Inga bekräftade egna överföringar under månaden.")
    else:
        table(own)
    st.subheader("Kreditkortsavräkningar")
    c1, c2 = st.columns(2)
    c1.metric("In", money(tot["settlement_in"], currency))
    c2.metric("Ut", money(tot["settlement_out"], currency))
    settlements = monthly.loc[monthly["Flow"] == SETTLEMENT]
    if settlements.empty:
        st.info("Inga identifierade kreditkortsavräkningar.")
    else:
        table(settlements)
    st.caption("Dessa flöden visas separat för att inte räkna ett köp och betalningen av kreditkortsfakturan som två köp. "
               "Otydliga överföringar ligger kvar under utgående eller inkommande tills de kan bekräftas.")
