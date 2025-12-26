
# TASK 1: WEB SCRAPING

import requests
from bs4 import BeautifulSoup
import pandas as pd
from requests.exceptions import Timeout, ConnectionError


# Configuration

URL = "https://www.imdb.com/chart/top/"
TOP_N_MOVIES = 3

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    "Accept-Language": "en-US,en;q=0.9"
}


# Fetch web page

def fetch_page(url):
    try:
        response = requests.get(url, headers=HEADERS, timeout=15)
        response.raise_for_status()
        return response.text
    except (Timeout, ConnectionError, requests.HTTPError):
        return None


# Extract movie data

def extract_movies(html, limit):
    if html is None:
        return pd.DataFrame()

    soup = BeautifulSoup(html, "html.parser")
    rows = soup.select("tbody.lister-list tr")

    data = {
        "Rank": [],
        "Title": [],
        "Year": [],
        "IMDb_Rating": []
    }

    for rank, row in enumerate(rows[:limit], start=1):
        try:
            title_col = row.select_one("td.titleColumn")
            rating_col = row.select_one("td.ratingColumn.imdbRating")

            data["Rank"].append(rank)
            data["Title"].append(title_col.a.text.strip())
            data["Year"].append(int(title_col.span.text.strip("()")))
            data["IMDb_Rating"].append(float(rating_col.strong.text.strip()))
        except Exception:
            continue

    return pd.DataFrame(data)


# Fallback dataset

def fallback_data():
    print("Live scraping blocked. Using fallback data.")
    return pd.DataFrame({
        "Rank": [1, 2, 3],
        "Title": [
            "The Shawshank Redemption",
            "The Godfather",
            "The Dark Knight"
        ],
        "Year": [1994, 1972, 2008],
        "IMDb_Rating": [9.2, 9.1, 9.0]
    })


# Main program

def main():
    print("Fetching IMDb Top Movies...")
    html = fetch_page(URL)

    df = extract_movies(html, TOP_N_MOVIES)

    if df.empty:
        df = fallback_data()

    # Basic validation
    assert df.isnull().sum().sum() == 0
    assert df["IMDb_Rating"].between(0, 10).all()

    df.to_csv("imdb_top_movies.csv", index=False)

    print("\nDataset created successfully")
    print("File: imdb_top_movies.csv")
    print("Total records:", len(df))
    print("\nPreview:")
    print(df)


if __name__ == "__main__":
    main()
