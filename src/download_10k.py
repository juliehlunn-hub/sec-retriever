# downloads the most recent 10-K for each company from SEC EDGAR
# and saves it as plain text in data/raw/

import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

# SEC wants a name + email in the user agent
headers = {"User-Agent": "Student class project juliehlunn@gmail.com"}

# mix of big tech and finance companies
companies = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "JPM", "GS", "MS", "BAC",
             "C", "WFC", "BLK", "V", "MA", "AXP", "PYPL", "NFLX", "KO"]

out_folder = Path("data/raw")
out_folder.mkdir(parents=True, exist_ok=True)

# SEC uses CIK numbers instead of tickers, so get the mapping first
r = requests.get("https://www.sec.gov/files/company_tickers.json", headers=headers)
cik = {}
for row in r.json().values():
    cik[row["ticker"]] = str(row["cik_str"]).zfill(10)

for ticker in companies:
    save_path = out_folder / (ticker + ".txt")
    if save_path.exists():
        continue  # already downloaded

    # list of this company's 10-K filings (newest first)
    params = {"action": "getcompany", "CIK": cik[ticker], "type": "10-K",
              "count": 10, "output": "atom"}
    feed = requests.get("https://www.sec.gov/cgi-bin/browse-edgar", headers=headers, params=params).text
    filing_page = re.search(r"<filing-href>(.*?)</filing-href>", feed).group(1)

    # the filing page has a table of files, I want the one whose type is "10-K"
    page = BeautifulSoup(requests.get(filing_page, headers=headers).text, "html.parser")
    doc_link = None
    for tr in page.select("table.tableFile tr"):
        cols = tr.find_all("td")
        if len(cols) > 3 and cols[3].text.strip() == "10-K":
            doc_link = "https://www.sec.gov" + cols[2].a["href"].replace("/ix?doc=", "")
            break

    if doc_link is None:
        print(ticker, "- couldn't find the main 10-K file, skipping")
        continue

    # download the html and keep only the text
    html = requests.get(doc_link, headers=headers).text
    text = BeautifulSoup(html, "html.parser").get_text("\n")
    save_path.write_text(text, encoding="utf-8")
    print(ticker, len(text), doc_link)

    time.sleep(0.5)  # don't hit the SEC too fast (limit is 10 requests/sec)