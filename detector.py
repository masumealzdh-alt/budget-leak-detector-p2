"""Budget Leak Detector – NLP, regler, Decision Tree och Isolation Forest."""
import argparse
import csv
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.tree import DecisionTreeClassifier, export_text

BASE = Path(__file__).resolve().parent
DATA_FILE = BASE / "transactions.xlsx"
LABEL_FILE = BASE / "to_label.csv"
MERCHANT_FILE = BASE / "merchants.csv"  # Valfri lista med korrekta butiksnamn

FEATURES = ["visits", "total", "average", "spread", "gap_days", "amount_change"]
LABELS = ["normal", "habit", "bill"]
KEYS = ["Description", "Month"]
TEST_FROM = "2019-04"
MATCH_THRESHOLD = 0.65
MATCH_MARGIN = 0.08
CONTAMINATION = 0.05
MIN_CATEGORY_SIZE = 3


# ---------- Datahantering ----------
def load(source=DATA_FILE):
    df = source.copy() if isinstance(source, pd.DataFrame) else pd.read_excel(source)
    required = {"Date", "Description", "Category", "Amount", "Transaction Type"}
    if missing := required - set(df.columns):
        raise ValueError(f"Saknade kolumner: {', '.join(sorted(missing))}")

    kind = df["Transaction Type"].astype(str).str.strip().str.lower()
    desc = df["Description"].astype(str).str.strip().str.lower()
    df = df.loc[(kind == "debit") & (desc != "credit card payment")].copy()

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce").abs()
    df["Description"] = df["Description"].fillna("").astype(str).str.strip()
    df["Category"] = df["Category"].fillna("Unknown").astype(str).str.strip()
    if (df["Date"].isna().any() or not np.isfinite(df["Amount"]).all()
            or df["Description"].eq("").any()):
        raise ValueError("En utgift har ogiltigt datum, belopp eller butiksnamn.")

    df = df.loc[df["Amount"] > 0].copy()
    if df.empty:
        raise ValueError("Filen innehåller inga positiva utgiftsbelopp att analysera.")

    df["Month"] = df["Date"].dt.strftime("%Y-%m")
    return df.sort_values("Date").reset_index(drop=True)


# ---------- NLP ----------
def clean_name(text):
    """Ta bort vanligt bankbrus och normalisera text."""
    text = str(text).casefold()
    text = re.sub(r"[#*]\s*\w+|\d+", " ", text)
    text = re.sub(r"\b(stockholm|se|kortköp|card|purchase)\b", " ", text)
    text = re.sub(r"[^\w\s'-]", " ", text)
    text = text.replace("_", " ")
    return " ".join(text.split())


class NameMatcher:
    """Matcha mot en namnlista med tecken-n-gram, TF-IDF och cosine similarity."""

    def __init__(self, names):
        # Ett kanoniskt namn per unik normaliserad text.
        self.exact = {}
        for name in sorted(set(map(str, names)), key=lambda n: (len(n), n.casefold())):
            key = clean_name(name)
            if key:
                self.exact.setdefault(key, name)
        self.keys = list(self.exact)
        self.names = list(self.exact.values())
        if not self.names:
            raise ValueError("Namnlistan innehåller inga användbara butiksnamn.")
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        self.matrix = self.vectorizer.fit_transform(self.keys)

    def match(self, text):
        key = clean_name(text)
        if key in self.exact:
            return self.exact[key], "exact"
        if not key:
            return str(text), "unmatched"

        scores = cosine_similarity(self.vectorizer.transform([key]), self.matrix)[0]
        order = np.argsort(scores)
        best = int(order[-1])
        second = scores[order[-2]] if len(order) > 1 else 0
        if scores[best] >= MATCH_THRESHOLD and scores[best] - second >= MATCH_MARGIN:
            return self.names[best], "fuzzy"

        # Hellre behålla det okända namnet än slå ihop fel butiker.
        return key, "unmatched"


def standardize_names(df, matcher):
    df = df.copy()
    df["Original Description"] = df["Description"]
    lookup = {name: matcher.match(name) for name in df["Description"].unique()}
    df["Description"] = df["Original Description"].map(lambda n: lookup[n][0])
    df["Name Match"] = df["Original Description"].map(lambda n: lookup[n][1])
    return df


def add_noise(name, rng):
    if len(name) > 4:
        i = rng.randrange(1, len(name) - 1)
        name = name[:i] + name[i + 1:]
    return f"KORTKÖP {name.upper()} #{rng.randrange(1000, 9999)} STOCKHOLM SE"


def evaluate_nlp(matcher):
    """Kontrollerat test på kända namn med simulerat brus."""
    rng = random.Random(42)
    exact_hits, fuzzy_hits, rejected, count = 0, 0, 0, 0
    for name in matcher.names:
        for _ in range(5):
            noisy = add_noise(name, rng)
            exact_hits += matcher.exact.get(clean_name(noisy)) == name
            predicted, status = matcher.match(noisy)
            fuzzy_hits += predicted == name and status != "unmatched"
            rejected += status == "unmatched"
            count += 1
    return {"samples": count, "baseline_accuracy": exact_hits / count,
            "accuracy": fuzzy_hits / count, "rejected_rate": rejected / count}


# ---------- Feature engineering ----------
def monthly_summary(df):
    summary = (df.groupby(KEYS)
                 .agg(visits=("Amount", "size"), total=("Amount", "sum"),
                      average=("Amount", "mean"), spread=("Amount", "std"),
                      first=("Date", "min"))
                 .fillna({"spread": 0}).reset_index()
                 .sort_values(KEYS).reset_index(drop=True))

    previous = summary.groupby("Description")
    summary["gap_days"] = (
        summary["first"] - previous["first"].shift()
    ).dt.days.fillna(999)
    summary["amount_change"] = (
        summary["average"] / previous["average"].shift() - 1
    ).abs().fillna(1)
    return summary


# ---------- Regelbaserad AI ----------
def rule_label(row, min_total=10):
    if row.visits == 1 and 25 <= row.gap_days <= 35 and row.amount_change <= 0.10:
        return "bill"
    if row.visits >= 3 and row.total > min_total:
        return "habit"
    return "normal"


# ---------- Manuella etiketter ----------
def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as file:
        header = file.readline()
    try:
        separator = csv.Sniffer().sniff(header, delimiters=",;\t").delimiter
    except csv.Error:
        separator = ","
    return pd.read_csv(path, sep=separator, encoding="utf-8-sig",
                       dtype=str, keep_default_na=False)


def read_labels(summary, path=LABEL_FILE):
    empty = pd.Series("", index=summary.index, dtype=str)
    if path is None or not Path(path).exists():
        return empty

    labels = read_csv(path)
    if not set(KEYS + ["label"]).issubset(labels.columns):
        raise ValueError("Etikettfilen måste ha Description, Month och label.")
    labels["Description"] = labels["Description"].str.strip()
    labels["Month"] = labels["Month"].str.strip()
    labels["label"] = labels["label"].str.strip().str.lower()
    if labels.duplicated(KEYS).any():
        raise ValueError("Etikettfilen har dubbla kombinationer av butik och månad.")
    wrong = set(labels["label"]) - set(LABELS) - {""}
    if wrong:
        raise ValueError(f"Okända etiketter: {', '.join(sorted(wrong))}")

    # Matcha efter butik och månad, INTE radnummer.
    known = labels.loc[labels["label"] != "", KEYS + ["label"]]
    lookup = known.set_index(KEYS)["label"]
    target = pd.MultiIndex.from_frame(summary[KEYS])
    unmatched = lookup.index.difference(target)
    if len(unmatched):
        raise ValueError(
            f"{len(unmatched)} märkta rader matchar inte analysdatan. "
            "Kontrollera butiksnamn/månad eller skapa en ny etikettmall."
        )
    return pd.Series(lookup.reindex(target).fillna("").to_numpy(), index=summary.index)


def make_label_template(summary, destination):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"{destination} finns redan – skrivs inte över.")
    template = summary[KEYS + FEATURES].copy()
    template["label"] = ""
    template.to_csv(destination, index=False, sep=";", encoding="utf-8-sig")


# ---------- Decision Tree ----------
def train_classifier(summary, labels, test_from=TEST_FROM):
    rules = summary.apply(rule_label, axis=1)
    known = labels != ""
    train = known & (summary["Month"] < test_from)
    test = known & (summary["Month"] >= test_from)
    train_classes = set(labels[train])

    info = (f"Träningsrader: {train.sum()} | Testrader: {test.sum()}\n"
            f"Tidsgräns: {test_from}\n"
            f"Klasser i träning: {', '.join(sorted(train_classes)) or 'inga'}\n")
    if train.sum() < 30 or test.sum() < 10 or train_classes != set(LABELS):
        return None, (info + "\nDecision Tree är INTE tränat. Minst 30 manuellt "
                      "märkta träningsrader, 10 testrader och alla tre klasser "
                      "i träningsdelen krävs. Regler används i stället."), None

    tree = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=42)
    tree.fit(summary.loc[train, FEATURES], labels[train])
    prediction = tree.predict(summary.loc[test, FEATURES])
    truth = labels[test]
    report = (info + "\nDECISION TREE – TESTDATA\n"
              + classification_report(truth, prediction, labels=LABELS, zero_division=0)
              + "\nREGLER – SAMMA TESTDATA\n"
              + classification_report(truth, rules[test], labels=LABELS, zero_division=0)
              + "\nTrädets regler\n" + export_text(tree, feature_names=FEATURES))
    if set(truth) != set(LABELS):
        report += "\nOBS: Alla klasser finns inte representerade i testdata."
    matrix = pd.DataFrame(confusion_matrix(truth, prediction, labels=LABELS),
                          index=LABELS, columns=LABELS)
    matrix.index.name = "Verklig"
    matrix.columns.name = "Förutsagd"
    return tree, report, matrix


# ---------- Isolation Forest ----------
def fit_anomaly_model(df):
    stats = df.groupby("Category")["Amount"].agg(["median", "size"])
    medians = stats.loc[stats["size"] >= MIN_CATEGORY_SIZE, "median"]
    ratios = df["Amount"] / df["Category"].map(medians)
    valid = ratios.notna()
    if valid.sum() < 10:
        return None, ratios, valid, medians
    X = np.log(ratios[valid]).to_frame("log_ratio")
    forest = IsolationForest(contamination=CONTAMINATION, random_state=42)
    forest.fit(X)
    return forest, ratios, valid, medians


def find_anomalies(df):
    forest, ratios, valid, medians = fit_anomaly_model(df)
    flagged = pd.Series(False, index=df.index)
    stress = None
    if forest is not None:
        X = np.log(ratios[valid]).to_frame("log_ratio")
        flagged.loc[valid] = (forest.predict(X) == -1) & (ratios[valid] > 1.5)

        # Syntetiskt stresstest: modellen är redan tränad; testa 5x och 10x belopp.
        sample = ratios[valid].sample(n=min(30, int(valid.sum())), random_state=42)
        stress = {}
        for multiplier in (5, 10):
            altered = sample * multiplier
            test_X = np.log(altered).to_frame("log_ratio")
            hits = (forest.predict(test_X) == -1) & (altered > 1.5)
            stress[multiplier] = float(hits.mean())
        stress["samples"] = len(sample)

    out = df.loc[flagged, ["Date", "Description", "Category", "Amount"]].copy()
    out["ratio"] = ratios[flagged].round(2)
    out["explanation"] = [f"{value:.1f} gånger medianbeloppet i kategorin"
                          for value in ratios[flagged]]
    info = {"trained": forest is not None, "eligible": int(valid.sum()),
            "excluded": int((~valid).sum()), "stress": stress}
    return out.sort_values("Amount", ascending=False), info


# ---------- Hela analysen ----------
def reference_matcher(original, merchant_file=MERCHANT_FILE):
    if merchant_file is not None and Path(merchant_file).exists():
        merchants = read_csv(merchant_file)
        if "Description" not in merchants:
            raise ValueError("merchants.csv måste innehålla kolumnen Description.")
        return NameMatcher(merchants["Description"]), "separat namnlista"
    return NameMatcher(original["Description"]), "namn från originaldatan"


def analyse(source=None, label_file=LABEL_FILE, reference_file=DATA_FILE,
            merchant_file=MERCHANT_FILE, test_from=TEST_FROM,
            bank_mode=False, min_total=10):
    if bank_mode:
        if source is None:
            raise ValueError("Ingen bankfil vald.")
        df = load(source)
        matcher, reference_kind = reference_matcher(df, merchant_file)
        if reference_kind == "namn från originaldatan":
            reference_kind = "namn från den uppladdade bankfilen"
        df = standardize_names(df, matcher)
        tree, matrix = None, None
        report = ("Regelbaserad klassificering används för bankfilen. "
                  "Decision Tree används inte utan manuellt märkta träningsdata för bankfilen.")
    else:
        original = load(reference_file)
        matcher, reference_kind = reference_matcher(original, merchant_file)
        original = standardize_names(original, matcher)
        original_summary = monthly_summary(original)
        labels = read_labels(original_summary, label_file)
        tree, report, matrix = train_classifier(original_summary, labels, test_from)
        df = original if source is None else standardize_names(load(source), matcher)

    summary = monthly_summary(df)
    if tree is None:
        summary["leak"] = summary.apply(lambda row: rule_label(row, min_total), axis=1)
    else:
        summary["leak"] = tree.predict(summary[FEATURES])

    habits = summary.loc[summary.leak == "habit", KEYS + ["visits", "total"]].copy()
    habits["explanation"] = [
        f"{v} köp på en månad, totalt {t:.2f}"
        for v, t in zip(habits.visits, habits.total)]
    bills = summary.loc[summary.leak == "bill", KEYS + ["total"]].copy()
    bills["explanation"] = "Möjlig återkommande betalning"

    anomalies, anomaly_info = find_anomalies(df)
    return {"habits": habits, "bills": bills, "anomalies": anomalies,
            "report": report, "matrix": matrix, "trained": tree is not None,
            "nlp": evaluate_nlp(matcher), "name_reference": reference_kind,
            "name_counts": df["Name Match"].value_counts(),
            "name_changes": df.loc[df["Original Description"] != df["Description"],
                ["Original Description", "Description", "Name Match"]].drop_duplicates(),
            "anomaly_info": anomaly_info,
            "transactions": len(df), "total": float(df["Amount"].sum())}


def main():
    parser = argparse.ArgumentParser(description="Budget Leak Detector")
    parser.add_argument("--make-labels", nargs="?", const=str(LABEL_FILE),
                        help="Skapa en tom etikettmall (skrivs aldrig över).")
    parser.add_argument("--test-from", default=TEST_FROM, help="Tidsgräns ÅÅÅÅ-MM.")
    args = parser.parse_args()
    if args.make_labels:
        data = load()
        matcher, _ = reference_matcher(data)
        make_label_template(monthly_summary(standardize_names(data, matcher)), args.make_labels)
        print(f"Etikettmall skapad: {args.make_labels}")
        return

    result = analyse(test_from=args.test_from)
    print(result["report"])
    print(f"TF-IDF på simulerat brus: {result['nlp']['accuracy']:.1%}")
    for key in ["habits", "bills", "anomalies"]:
        destination = BASE / f"leaks_{key}.csv"
        result[key].to_csv(destination, index=False, sep=";", decimal=",", encoding="utf-8-sig")
        print(f"{len(result[key])} träffar sparade i {destination.name}")


if __name__ == "__main__":
    main()
