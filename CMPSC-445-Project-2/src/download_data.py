"""Download the raw files that have direct links (Person B's USDA files + the map).

Run: python -m src.download_data

The MIT election file can't be downloaded by script: its page asks for a short
form first. Person A downloads it by hand (see data/raw/README.md).
Files that already exist are skipped, so it's safe to run again.
"""
import urllib.request

from src import config

DIRECT_DOWNLOADS = {
    "education": "https://www.ers.usda.gov/media/5495/educational-attainment-for-adults-age-25-and-older-for-the-united-states-states-and-counties-1970-2023.csv?v=77166",
    "unemployment_income": "https://www.ers.usda.gov/media/5497/unemployment-and-median-household-income-for-the-united-states-states-and-counties-2000-23.csv?v=87214",
    "poverty": "https://www.ers.usda.gov/media/5496/poverty-estimates-for-the-united-states-states-and-counties-2023.csv?v=11300",
    "population": "https://www.ers.usda.gov/media/5499/population-estimates-for-the-united-states-states-and-counties-2020-23.csv?v=55815",
    "rucc": "https://ers.usda.gov/media/5768/2023-rural-urban-continuum-codes.csv?v=67081",
    "county_geojson": "https://raw.githubusercontent.com/plotly/datasets/master/geojson-counties-fips.json",
}

MIT_PAGE = "https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/VOQCHQ"


def download(url: str, destination) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (CMPSC 445 project)"})
    with urllib.request.urlopen(request, timeout=120) as response:
        destination.write_bytes(response.read())


def main() -> None:
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    for name, url in DIRECT_DOWNLOADS.items():
        destination = config.RAW_FILES[name]
        if destination.exists():
            print(f"skip   {destination.name} (already there)")
            continue
        try:
            download(url, destination)
            print(f"saved  {destination.name} ({destination.stat().st_size / 1e6:.1f} MB)")
        except Exception as error:  # network errors, blocked requests, timeouts
            print(f"FAILED {destination.name}: {error}\n       Download it by hand: {url}")

    election = config.RAW_FILES["election"]
    if not election.exists():
        print(f"\nStill needed (by hand): {election.name}\n  {MIT_PAGE}\n"
              "  Click countypres_2000-2024.tab -> Access File -> "
              "Comma Separated Values (Original File Format), fill in the form,\n"
              f"  and save it as data/raw/{election.name}")


if __name__ == "__main__":
    main()
