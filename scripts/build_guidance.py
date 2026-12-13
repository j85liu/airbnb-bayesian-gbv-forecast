"""Build data/guidance.csv: Airbnb's quarterly revenue guidance vs the actual outcome.

Each quarter's guidance comes from the Outlook section of the PREVIOUS quarter's shareholder
letter (Form 8-K, Exhibit 99.1, on SEC EDGAR). Actual revenue comes from data/reported_kpis.csv,
except Q4'22, which is taken from the Q4'22 letter's income statement. Every row keeps the
letter's URL and the exact sentence the figures were parsed from, so each one can be checked.

Usage:  uv run python scripts/build_guidance.py      (raw letters cached in data/raw/sec/)
"""
import html
import re
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = DATA / "raw" / "sec"
# SEC asks automated clients to identify themselves; a generic research identifier is used.
UA = {"User-Agent": "independent-research-script research@example.com"}
EDGAR = "https://www.sec.gov/Archives/edgar/data/1559720"

# Guided quarter -> (filing date, accession number, Exhibit 99.1 file) of the letter that guided it.
LETTERS = {
    "Q4'22": ("2022-11-01", "0001193125-22-274904", "d408297dex991.htm"),
    "Q1'23": ("2023-02-14", "0001193125-23-039008", "d451233dex991.htm"),
    "Q2'23": ("2023-05-09", "0001193125-23-139392", "d453262dex991.htm"),
    "Q3'23": ("2023-08-03", "0001193125-23-202832", "d446942dex991.htm"),
    "Q4'23": ("2023-11-01", "0001193125-23-268164", "d481318dex991.htm"),
    "Q1'24": ("2024-02-13", "0001193125-24-033706", "d646462dex991.htm"),
    "Q2'24": ("2024-05-08", "0001193125-24-134183", "d813800dex991.htm"),
    "Q3'24": ("2024-08-06", "0001193125-24-194849", "d831385dex991.htm"),
    "Q4'24": ("2024-11-07", "0001193125-24-253103", "d886752dex991.htm"),
    "Q1'25": ("2025-02-13", "0001193125-25-026054", "d915198dex991.htm"),
    "Q2'25": ("2025-05-01", "0001193125-25-109934", "d40594dex991.htm"),
    "Q3'25": ("2025-08-06", "0001193125-25-174438", "d17531dex991.htm"),
    "Q4'25": ("2025-11-06", "0001193125-25-269432", "d40503dex991.htm"),
    "Q1'26": ("2026-02-12", "0001193125-26-048670", "d58192dex991.htm"),
    "Q2'26": ("2026-05-07", "0001193125-26-211816", "d23351dex991.htm"),
    "Q3'26": ("2026-08-06", "0001193125-26-337928", "d70413dex991.htm"),
    "Q4'26": ("2026-11-05", "0001193125-26-449727", "d437988dex991.htm"),
}
Q4_22_ACTUAL_LETTER = ("2023-02-14", "0001193125-23-039008", "d451233dex991.htm")

# Q4'26 consensus: a REQUIRED, user-verified input. No dated post-guidance consensus could be
# found from a free source. Candidates found, both unverified:
#  - ~$3.16bn, pre-guidance (cited around the Nov 5, 2026 print, e.g.
#    https://www.gurufocus.com/news/9180665/airbnb-guides-fiscal-q4-revenue-to-322-billion-to-328-billion-on-nov-5)
#  - $3.226bn, a free estimates page as of early Dec 2026 (not independently re-checked here)
CONSENSUS_Q4_26 = {"consensus_mm": 3226.0, "consensus_status": "verify",
                   "consensus_source": "free estimates page, early Dec 2026, unverified; "
                                       "pre-guidance figure ~$3.16bn cited around Nov 5, 2026"}


def url_for(acc, doc):
    return f"{EDGAR}/{acc.replace('-', '')}/{doc}"


def letter_text(acc, doc) -> str:
    """Download (once) and return a letter as plain text."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{acc}.htm"
    if not path.exists():
        time.sleep(0.3)  # stay well under the SEC rate limit
        req = urllib.request.Request(url_for(acc, doc), headers=UA)
        path.write_bytes(urllib.request.urlopen(req, timeout=60).read())
    raw = path.read_bytes().decode("utf-8", "ignore")
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", raw)))


def _num(s):
    return float(s.replace(",", ""))


def parse_guidance(text: str, quarter: str) -> dict:
    """Find the guided revenue range, growth range and the sentence they come from."""
    q, yy = quarter[1], quarter[-2:]
    label = f"Q{q} 20{yy}"
    # First "$x billion to/and $y billion" with the quarter label and "expect" close by.
    rng = r"\$(\d+(?:\.\d+)?) billion (?:to|and) \$(\d+(?:\.\d+)?) billion"
    m = next((m for m in re.finditer(rng, text)
              if label in text[max(0, m.start() - 200): m.end() + 60]
              and "expect" in text[max(0, m.start() - 200): m.start()]), None)
    if not m:
        raise ValueError(f"no guidance sentence found for {quarter}")
    lo, hi = m.group(1), m.group(2)
    start = text.rfind(".", 0, m.start()) + 1
    end = text.find(". ", m.end())
    sentence = text[start:end + 1].strip()
    # The growth range and FX remark sit in the same or the next sentence.
    tail = text[m.start():m.start() + 600]
    g = re.search(r"(?:between |of )?(\d+)% (?:and|to) (\d+)%", tail)
    nxt = text[end + 1: text.find(". ", end + 2) + 1].strip()
    fx = next((s for s in (sentence, nxt) if re.search(r"(?i)FX|foreign exchange", s)), "")
    return {"guide_low_mm": _num(lo) * 1000, "guide_high_mm": _num(hi) * 1000,
            "guided_yoy_low": int(g.group(1)) / 100 if g else None,
            "guided_yoy_high": int(g.group(2)) / 100 if g else None,
            "guidance_text": sentence, "fx_text": fx}


def q4_22_actual() -> float:
    """Q4'22 revenue ($mm) from the income statement in the Q4'22 letter."""
    text = letter_text(*Q4_22_ACTUAL_LETTER[1:])
    # Statement row: "Revenue $ 1,532 $ 1,902 $ 5,992 $ 8,399" (Q4'21, Q4'22, FY21, FY22).
    m = re.search(r"Revenue \$ ?([\d,]+) \$ ?([\d,]+) \$ ?([\d,]+) \$ ?([\d,]+)", text)
    if not m or not 8000 < _num(m.group(4)) < 9000:
        raise ValueError("Q4'22 revenue row not found")
    return _num(m.group(2))


def q4_26_extras(text: str) -> dict:
    """Non-revenue Q4'26 guidance (GBV, nights, ADR, take rate) as quoted text."""
    i = text.find("Q4 2026 • We expect to generate revenue")
    block = text[i:i + 1500] if i >= 0 else ""
    sents = [s.strip() + "." for s in block.split(". ") if re.search(r"GBV|Nights|take rate", s)]
    return {"other_guidance_text": " ".join(sents[:3])}


def main():
    kpi = pd.read_csv(DATA / "reported_kpis.csv").set_index("quarter")["revenue_mm"]
    rows = []
    for quarter, (date, acc, doc) in LETTERS.items():
        text = letter_text(acc, doc)
        row = {"quarter": quarter, **parse_guidance(text, quarter), "letter_date": date,
               "source_url": url_for(acc, doc)}
        row["guide_mid_mm"] = (row["guide_low_mm"] + row["guide_high_mm"]) / 2
        if quarter == "Q4'22":
            row["actual_mm"] = q4_22_actual()
            row["actual_source"] = url_for(*Q4_22_ACTUAL_LETTER[1:])
        elif quarter in kpi.index:
            row["actual_mm"] = float(kpi[quarter])
            row["actual_source"] = "data/reported_kpis.csv (shareholder letters)"
        if quarter == "Q4'26":
            row.update(q4_26_extras(text))
            row.update(CONSENSUS_Q4_26)
        rows.append(row)
    cols = ["quarter", "guide_low_mm", "guide_high_mm", "guide_mid_mm", "guided_yoy_low",
            "guided_yoy_high", "actual_mm", "letter_date", "source_url", "actual_source",
            "guidance_text", "fx_text", "other_guidance_text", "consensus_mm", "consensus_status",
            "consensus_source"]
    df = pd.DataFrame(rows).reindex(columns=cols)
    df.to_csv(DATA / "guidance.csv", index=False)
    show = df[["quarter", "guide_low_mm", "guide_high_mm", "guided_yoy_low", "guided_yoy_high",
               "actual_mm", "letter_date"]]
    print(show.to_string(index=False))
    print("\nFX text check:")
    for q, t in zip(df["quarter"], df["fx_text"]):
        print(f"  {q}: {t[:140]}")


if __name__ == "__main__":
    main()
