"""Månadsöversikt, kategorisering och separat AI-analys.

Alla bokförda in- och utbetalningar bevaras i en gemensam huvudtabell.
Reglerna kategoriserar med explicita, granskbara matchningar. Okända
transaktioner lämnas okategoriserade; interna överföringar gissas inte.
"""
import re

import numpy as np
import pandas as pd

from detector import analyse

OUT = "Utgående"
IN = "Inkommande"
TRANSFER = "Egna överföringar"
SETTLEMENT = "Kreditkortsbetalningar"

# Lägg till nya kategorier här när ni har testat fler bankfiler.
# Reglerna provas i ordning. Matcha texten i Nordeas kolumn Rubrik.
OUT_RULES = [
    ("Försäkringar", r"\b(folksam|trygg-hansa|länsförsäkringar|försäkring|nordea liv|utgiftsskydd)\b"),
    ("Bankavgifter", r"\bnordea vardagspaket\b"),
    ("Lån", r"\b(lån|bolån|lånebetalning)\b"),
    ("Kredit och finans", r"\bentercard\b"),
    ("Träning", r"\b(fitness24\w*)\b"),
    ("Autogiro (okänt ändamål)", r"\bautogiro\b"),
]
IN_RULES = [
    ("Lön", r"\b(lön|löneutbetalning)\b"),
    ("Studiemedel", r"\b(csn|studiemedel|studiestöd|studiebidrag|centrala studiestödsnämnden)\b"),
    ("Återbetalningar", r"\b(återbetalning|refund)\b"),
]

def text_key(value):
    return " ".join(str(value).strip().casefold().split())

def swish_name(description):
    """Ta bort enbart välkända Swish-prefix; behåll resten för granskning."""
    text = str(description).strip()
    match = re.search(r"\bswish\b\s*(?:(?:betalning|inbetalning|utbetalning|återbetalning|mottaget|skickat|payment|received|sent)\b\s*)*", text, flags=re.I)
    if not match:
        return text or "Okänd motpart"
    name = text[match.end():].strip(" -:;/")
    if not name or not any(c.isalpha() for c in name):
        return "Okänd motpart"
    return " ".join(name.split())

def classify_transaction(description, direction):
    """Kategorisera Nordea-texten utan att gissa en okänd motpart."""
    text = text_key(description)
    flow = OUT if direction == "debit" else IN
    counterparty = str(description).strip()
    if re.search(r"\b(betalning av kreditkort|kreditkortsbetalning|kreditkortsfaktura)\b", text):
        return SETTLEMENT, SETTLEMENT, "Regel: kreditkortsavräkning", counterparty
    if re.search(r"\b(överföring (?:till|från) (?:mitt |eget |egna )konto|mellan egna konton|intern överföring)\b", text):
        return TRANSFER, TRANSFER, "Regel: uttryckligt eget konto", counterparty
    if re.search(r"\bswish\b", text):
        return flow, "Swish", "Regel: betalningskanal", swish_name(description)
    for name, pattern in (OUT_RULES if direction == "debit" else IN_RULES):
        if re.search(pattern, text):
            return flow, name, "Regel: transaktionstext", counterparty
    if re.search(r"\b(överföring|banköverföring)\b", text):
        return flow, "Överföringar (ej bekräftat egna)", "Regel: okänd motpart", counterparty
    fallback = "Okategoriserat" if direction == "debit" else "Övriga inbetalningar"
    return flow, fallback, "Okänd kategori", counterparty

def prepare_ledger(source):
    """Läs alla transaktioner, oavsett debet/kredit. Bevara originalbeskrivning."""
    df = source.copy()
    required = {"Date", "Description", "Amount", "Category", "Transaction Type"}
    if missing := required - set(df.columns):
        raise ValueError(f"Saknade kolumner: {', '.join(sorted(missing))}")
    df = df.reset_index(drop=True)
    df["Transaction ID"] = np.arange(1, len(df) + 1)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Description"] = df["Description"].fillna("").astype(str).str.strip()
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    df["Transaction Type"] = df["Transaction Type"].astype(str).str.strip().str.lower()
    invalid = (df["Date"].isna() | df["Description"].eq("") |
               ~np.isfinite(df["Amount"]) | (df["Amount"] < 0) |
               ~df["Transaction Type"].isin(["debit", "credit"]))
    if invalid.any():
        raise ValueError(f"{invalid.sum()} normaliserade rader har ogiltigt datum, belopp, text eller transaktionstyp.")
    df = df.loc[df["Amount"] > 0].copy()
    if df.empty:
        raise ValueError("Inga transaktioner med belopp över noll finns.")
    if "Currency" in df:
        currencies = df["Currency"].dropna().astype(str).str.strip().str.upper()
        currencies = currencies[currencies.ne("")]
        if currencies.nunique() > 1:
            raise ValueError("Filen innehåller flera valutor. Analysera dem separat; belopp får inte summeras över valutor.")

    classification = [classify_transaction(d, t) for d, t in zip(
        df["Description"], df["Transaction Type"])]
    df[["Flow", "Category", "Category Source", "Counterparty"]] = pd.DataFrame(
        classification, index=df.index, columns=["Flow", "Category", "Category Source", "Counterparty"])
    df["Month"] = df["Date"].dt.strftime("%Y-%m")
    return df.sort_values("Date", ascending=False).reset_index(drop=True)

def apply_own_transfers(ledger, transaction_ids=()):
    """Användaren kan bekräfta ett faktiskt urval som egna kontoöverföringar."""
    df = ledger.copy()
    selected = df["Transaction ID"].isin(transaction_ids)
    df.loc[selected, ["Flow", "Category", "Category Source"]] = [TRANSFER, TRANSFER, "Manuellt bekräftad"]
    return df

def currency_of(ledger):
    if "Currency" not in ledger:
        return ""
    values = ledger["Currency"].dropna().astype(str).str.strip().str.upper()
    values = values[values.ne("")]
    return values.iloc[0] if not values.empty else ""

def month_view(ledger, month):
    return ledger.loc[ledger["Month"] == month].copy()

def category_totals(monthly, flow):
    grouped = (monthly.loc[monthly["Flow"] == flow]
               .groupby("Category", as_index=False)["Amount"].sum()
               .sort_values("Amount", ascending=False))
    return grouped.reset_index(drop=True)

def month_totals(monthly):
    totals = {}
    for flow in (OUT, IN, TRANSFER, SETTLEMENT):
        for direction in ("debit", "credit"):
            rows = monthly.loc[(monthly["Flow"] == flow) & (monthly["Transaction Type"] == direction)]
            totals[(flow, direction)] = float(rows["Amount"].sum())
    outgoing, incoming = totals[(OUT, "debit")], totals[(IN, "credit")]
    real_in = float(monthly.loc[monthly["Transaction Type"] == "credit", "Amount"].sum())
    real_out = float(monthly.loc[monthly["Transaction Type"] == "debit", "Amount"].sum())
    return {
        "outgoing": outgoing, "incoming": incoming, "net": incoming - outgoing,
        "own_in": totals[(TRANSFER, "credit")], "own_out": totals[(TRANSFER, "debit")],
        "settlement_in": totals[(SETTLEMENT, "credit")], "settlement_out": totals[(SETTLEMENT, "debit")],
        "all_in": real_in, "all_out": real_out, "all_net": real_in - real_out,
        "count": len(monthly),
    }

def category_detail(monthly, category, flow=None):
    rows = monthly.loc[monthly["Category"] == category]
    if flow is not None:
        rows = rows.loc[rows["Flow"] == flow]
    return rows.sort_values("Date", ascending=False).copy()

def swish_people(monthly, direction):
    rows = monthly.loc[(monthly["Category"] == "Swish") & (monthly["Transaction Type"] == direction)]
    rows = rows.copy()
    # Gruppera samma namn utan skillnader i versaler eller överflödiga mellanslag.
    rows["_key"] = rows["Counterparty"].map(text_key)
    return (rows.groupby("_key", as_index=False).agg(
        Person=("Counterparty", "first"), Antal=("Amount", "size"), Belopp=("Amount", "sum"))
        .drop(columns="_key").sort_values("Belopp", ascending=False).reset_index(drop=True))

def ai_eligible(ledger):
    """Uteslut osäkra överföringar och lån/kredit från budgetläckeanalysen."""
    return ledger.loc[(ledger["Flow"] == OUT) & ~ledger["Category"].isin(
        ["Swish", "Överföringar (ej bekräftat egna)", "Lån", "Kredit och finans"])].copy()

def analyse_leaks(ledger, min_total=100):
    eligible = ai_eligible(ledger)
    if eligible.empty:
        return None
    data = eligible[["Date", "Description", "Amount", "Transaction Type", "Category"]].copy()
    return analyse(source=data, bank_mode=True, min_total=min_total, merchant_file=None)

def monthly_leaks(result, month):
    if result is None:
        return None
    return {
        "habits": result["habits"].loc[result["habits"]["Month"] == month].copy(),
        "bills": result["bills"].loc[result["bills"]["Month"] == month].copy(),
        "anomalies": result["anomalies"].loc[
            pd.to_datetime(result["anomalies"]["Date"]).dt.strftime("%Y-%m") == month].copy(),
    }
