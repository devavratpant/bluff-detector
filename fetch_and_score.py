"""SEC 8-K Item 2.02 text + yfinance prices -> data/signals.csv"""
import html, logging, math, os, re, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

UNIVERSE = {  # ticker: (SEC CIK, sector) - edit freely
    "AAPL": (320193, "Tech"), "MSFT": (789019, "Tech"), "NVDA": (1045810, "Semis"),
    "AMZN": (1018724, "Consumer"), "GOOGL": (1652044, "Comms"), "META": (1326801, "Comms"),
    "TSLA": (1318605, "Autos"), "AVGO": (1730168, "Semis"), "AMD": (2488, "Semis"),
    "NFLX": (1065280, "Comms"), "JPM": (19617, "Financials"), "BAC": (70858, "Financials"),
    "V": (1403161, "Financials"), "WMT": (104169, "Staples"), "COST": (909832, "Staples"),
    "UNH": (731766, "Health"), "LLY": (59478, "Health"), "CVX": (93410, "Energy"),
    "HD": (354950, "Consumer"), "CRM": (1108524, "Tech"),
}

HEDGE_RE = re.compile(r"\b(?:may|might|could|possibl[ey]|perhaps|potential(?:ly)?|uncertain(?:ty|ties)?|"
    r"unclear|unpredictab\w+|volatil\w+|approximately|roughly|somewhat|appears?|seems?|believes?|"
    r"expects?|anticipat\w+|estimat\w+|assum\w+|intends?|hopes?|cautious(?:ly)?|challeng\w+|"
    r"headwinds?|pressures?|soft(?:ness|er)?|moderat\w+|depend\w+|contingent|subject to|fluctuat\w+|"
    r"risks?|difficult\w*|transitory|temporar\w+|macroeconomic|to some extent|we think|if)\b", re.I)
ASSERT_RE = re.compile(r"\b(?:will|record|strong(?:er|est|ly)?|robust|confident(?:ly)?|confidence|"
    r"committed|deliver(?:ed|ing|s)?|achiev\w+|exceed\w*|accelerat\w+|outperform\w*|growth|grew|"
    r"increas\w+|expand\w*|momentum|leading|leader(?:ship)?|solid|exceptional|outstanding|excellent|"
    r"clear(?:ly)?|definitely|certain(?:ly)?|always|best|highest|raised?|raising|surpass\w*|proud)\b", re.I)
BOILERPLATE = re.compile(r"forward[- ]looking|safe harbor|litigation reform|actual results|"
    r"undertakes? no (?:obligation|duty)|obligation to update|factors that (?:could|may)|"
    r"risks? and uncertaint|non-gaap", re.I)

# Signaling game assumptions (not fitted to data)
BASE_PRIOR = 0.30   # P(bad type) after a flat month
PRIOR_SLOPE = 0.50  # >0: run-ups raise risk ("overextended")
BLUFF_PROB = 0.40   # share of bad types that mimic confident language
MU_GOOD, MU_HEDGE = -0.25, 1.0  # expected hedging z-score by message type

SESSION = requests.Session()
SESSION.headers["User-Agent"] = os.getenv("SEC_USER_AGENT") or "BluffDetector your-email@example.com"
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

def get(url):
    time.sleep(0.15)  # stay under SEC's 10 requests/second
    r = SESSION.get(url, timeout=30)
    r.raise_for_status()
    return r

def latest_release(cik):
    rec = get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()["filings"]["recent"]
    keys = ("accessionNumber", "filingDate", "form", "items", "primaryDocument")
    for acc, date, form, items, doc in zip(*(rec[k] for k in keys)):
        if form == "8-K" and "2.02" in items:
            break
    else:
        raise ValueError("no Item 2.02 8-K found")
    base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}"
    urls = []
    # The narrative lives in Exhibit 99, not in the 8-K cover page
    for row in re.findall(r"(?is)<tr.*?</tr>", get(f"{base}/{acc}-index.htm").text):
        link = re.search(r'href="(?:/ix\?doc=)?(/Archives/[^"]+\.(?:html?|txt))"', row)
        if link and re.search(r">\s*EX-99", row):
            urls.append("https://www.sec.gov" + link.group(1))
    urls = urls[:2] or [f"{base}/{doc}"]
    return date, urls[0], "\n".join(get(u).text for u in urls)

def sentences(raw):
    t = re.sub(r"\s+", " ", raw)
    t = re.sub(r"(?i)</(?:p|div|li|tr|h\d)>|<br\s*/?>", "\n", t)
    t = re.sub(r"(?i)</td>", " ", t)
    t = html.unescape(re.sub(r"<[^>]+>", "", t)).replace("\xa0", " ")
    legal = re.compile(r"forward[- ]looking statements", re.I).search(t, int(len(t) * 0.4))
    if legal:  # drop the trailing legal section
        t = t[:legal.start()]
    out = []
    for s in re.split(r"(?<=[.!?])\s+|\n", t):
        s = " ".join(s.split())
        if (5 <= len(s.split()) <= 90 and sum(c.isalpha() for c in s) / len(s) > 0.6
                and not BOILERPLATE.search(s)):
            out.append(s)
    return out

def analyse(sents):
    words = sum(len(s.split()) for s in sents)
    if words < 150:
        raise ValueError("too little narrative text")
    # "May 5" is a date, not a hedge
    hits = [len(HEDGE_RE.findall(re.sub(r"\bMay \d+", "", s))) for s in sents]
    h, a = sum(hits), sum(len(ASSERT_RE.findall(s)) for s in sents)
    score = 100 * (0.6 * h / max(h + a, 1) + 0.4 * min(h * 1000 / words / 15, 1))
    vader = SentimentIntensityAnalyzer()
    i = max(range(len(sents)), key=lambda j: (hits[j], hits[j] / len(sents[j].split())))
    return {"hedging_score": round(score, 2),
            "sentiment": round(float(np.mean([vader.polarity_scores(s)["compound"] for s in sents])), 3),
            "snippet": sents[i][:400] if hits[i] else "No hedging sentence found."}

def market(ticker):
    close = yf.Ticker(ticker).history(period="6mo", auto_adjust=True)["Close"].dropna()
    if len(close) < 31:
        raise ValueError("insufficient price history")
    ret = close.iloc[-1] / close.iloc[-22] - 1  # about one month
    vol = close.pct_change().dropna().tail(30).std() * math.sqrt(252)
    return float(ret), float(vol)

def bayesian_signal(hedge_z, ret, vol):
    """Semi-separating game. Good firms send confident language; bad firms bluff
    (copy it) with probability BLUFF_PROB, otherwise hedge. Returns (prior, posterior)."""
    move = np.clip(ret / max(vol * math.sqrt(21 / 252), 0.01), -2, 2)
    prior = 1 / (1 + math.exp(-(math.log(BASE_PRIOR / (1 - BASE_PRIOR)) + PRIOR_SLOPE * move)))
    s = np.clip(hedge_z, -2.5, 2.5)
    density = lambda mu: math.exp(-0.5 * (s - mu) ** 2)
    ratio = BLUFF_PROB + (1 - BLUFF_PROB) * density(MU_HEDGE) / density(MU_GOOD)
    return prior, prior * ratio / (prior * ratio + 1 - prior)

def main():
    rows = []
    for ticker, (cik, sector) in UNIVERSE.items():
        try:
            date, url, raw = latest_release(cik)
            ret, vol = market(ticker)
            rows.append({"ticker": ticker, "sector": sector, "return_pct": round(ret * 100, 2),
                         "vol_30d_pct": round(vol * 100, 2), "filing_date": date,
                         "filing_url": url, **analyse(sentences(raw))})
            logging.info("%s ok", ticker)
        except Exception as e:
            logging.warning("%s skipped: %s", ticker, e)
    if not rows:
        raise SystemExit("All tickers failed; previous signals.csv left untouched")
    df = pd.DataFrame(rows)
    z = (df.hedging_score - df.hedging_score.mean()) / (df.hedging_score.std(ddof=0) or 1)
    probs = [bayesian_signal(a, r / 100, v / 100) for a, r, v in zip(z, df.return_pct, df.vol_30d_pct)]
    df["prior_risk"] = [round(p * 100, 1) for p, _ in probs]
    df["posterior_downside"] = [round(q * 100, 1) for _, q in probs]
    df["updated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    Path("data").mkdir(exist_ok=True)
    df.to_csv("data/signals.csv", index=False)

if __name__ == "__main__":
    main()
