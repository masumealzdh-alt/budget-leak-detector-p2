"""Avskalad import för Nordea-liknande kontoutdrag med fasta rubriker."""
from pathlib import Path
import io
import re
from numbers import Real

import numpy as np
import pandas as pd

REQUIRED = ["Bokföringsdag", "Rubrik", "Belopp", "Valuta"]


def parse_amount(value):
    """Numeriska Excel-celler samt tydliga svenska/engelska decimalbelopp."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, Real):
        return float(value)
    text = re.sub(r"\s+", "", str(value)).replace("−", "-")
    if "," in text and "." in text:
        decimal = "," if text.rfind(",") > text.rfind(".") else "."
        other = "." if decimal == "," else ","
        whole = text.split(decimal)[0]
        if not re.fullmatch(r"[+-]?\d{1,3}(?:" + re.escape(other) + r"\d{3})+", whole):
            return np.nan
        text = text.replace(other, "").replace(decimal, ".")
    elif "," in text or "." in text:
        # Bankbelopp har normalt högst två decimaler. Gissa inte tvetydiga tal.
        if not re.fullmatch(r"[+-]?\d+[,.]\d{1,2}", text):
            return np.nan
        text = text.replace(",", ".")
    if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", text):
        return np.nan
    return float(text)


def read_bank_file(data, filename):
    """Första Excel-bladet eller en CSV, med rubriker på första raden."""
    extension = Path(filename).suffix.lower()
    if extension == ".xlsx":
        frame = pd.read_excel(io.BytesIO(data))
    elif extension == ".csv":
        try:
            content = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            content = data.decode("cp1252")
        frame = pd.read_csv(io.StringIO(content), sep=None, engine="python", dtype=str)
    else:
        raise ValueError("Använd en Excel-fil (.xlsx) eller CSV-fil med Nordea-rubriker.")
    return normalize_bank_data(frame)


def normalize_bank_data(frame):
    """Välj bara de fyra fält som behövs. Behåll utgifter OCH inbetalningar."""
    frame = frame.dropna(how="all").copy()
    frame.columns = frame.columns.astype(str).str.strip()
    if missing := set(REQUIRED) - set(frame.columns):
        raise ValueError("Bankfilen måste ha rubrikerna på första raden. Saknas: " +
                         ", ".join(sorted(missing)))
    frame = frame[REQUIRED].copy()
    reserved = frame["Bokföringsdag"].astype(str).str.strip().str.casefold().isin(
        ["reserverat", "reserverad", "reservation", "pending", "reserved"])
    frame = frame.loc[~reserved].copy()
    if frame.empty:
        raise ValueError("Inga bokförda transaktioner hittades.")
    dates = pd.to_datetime(frame["Bokföringsdag"], errors="coerce", format="mixed", dayfirst=True)
    amounts = frame["Belopp"].map(parse_amount)
    descriptions = frame["Rubrik"].fillna("").astype(str).str.strip()
    currencies = frame["Valuta"].fillna("").astype(str).str.strip().str.upper()
    bad = dates.isna() | ~np.isfinite(amounts) | descriptions.eq("") | currencies.eq("")
    if bad.any():
        raise ValueError(f"{bad.sum()} bokförda rader har ogiltigt datum, belopp, rubrik eller valuta.")
    if currencies.nunique() != 1:
        raise ValueError("Filen måste innehålla en valuta. Dela upp olika valutor i separata filer.")
    result = pd.DataFrame({
        "Date": dates,
        "Description": descriptions,
        "Amount": amounts.abs(),
        "Transaction Type": np.where(amounts < 0, "debit", "credit"),
        "Category": "Unknown",
        "Currency": currencies,
    }).reset_index(drop=True)
    result.attrs["reserved_skipped"] = int(reserved.sum())
    return result
