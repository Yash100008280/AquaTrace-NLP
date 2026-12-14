import csv
import time
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "scientific_papers.csv"

API_URL = (
    "https://www.ebi.ac.uk/europepmc/"
    "webservices/rest/search"
)

PAPERS_PER_CATEGORY = 100

retry_strategy = Retry(
    total=3,
    backoff_factor=2,
    status_forcelist=[
        429,
        500,
        502,
        503,
        504,
    ],
    allowed_methods=["GET"],
    respect_retry_after_header=True,
)

session = requests.Session()
session.mount(
    "https://",
    HTTPAdapter(max_retries=retry_strategy),
)

QUERIES = {
    "CAUSES_DRIVERS": (
        'TITLE_ABS:("harmful algal blooms" OR cyanobacteria) '
        'AND TITLE_ABS:(eutrophication OR nutrients OR phosphorus)'
    ),
    "HEALTH_IMPACTS": (
        'TITLE_ABS:(cyanotoxins OR microcystins) '
        'AND TITLE_ABS:(toxicity OR exposure OR hepatotoxicity)'
    ),
    "MONITORING_FORECASTING": (
        'TITLE_ABS:("algal blooms" OR cyanobacteria) '
        'AND TITLE_ABS:(forecasting OR prediction OR "remote sensing")'
    ),
    "MITIGATION_POLICY": (
        'TITLE_ABS:("algal blooms" OR cyanobacteria) '
        'AND TITLE_ABS:(mitigation OR remediation OR treatment OR control)'
    ),
    "GENERAL_BACKGROUND": (
        'TITLE_ABS:("harmful algal blooms" OR cyanobacteria) '
        'AND PUB_TYPE:review'
    ),
    "WATER_QUALITY": (
        'TITLE_ABS:(cyanobacteria OR "algal blooms") '
        'AND TITLE_ABS:("water quality" OR "dissolved oxygen" OR chlorophyll)'
    ),
}


def search_papers(category, query):
    params = {
        "query": (
            f"({query}) AND OPEN_ACCESS:Y "
            "AND HAS_FT:Y AND HAS_ABSTRACT:Y"
        ),
        "format": "json",
        "resultType": "core",
        "pageSize": PAPERS_PER_CATEGORY,
    }

    response = session.get(
        API_URL,
        params=params,
        timeout=(15, 120),
    )

    response.raise_for_status()

    data = response.json()

    results = data.get(
        "resultList", {}
    ).get("result", [])

    papers = []

    for result in results:
        pmcid = result.get("pmcid", "")
        abstract = result.get("abstractText", "")

        if not pmcid or not abstract:
            continue

        papers.append({
            "pmcid": pmcid,
            "doi": result.get("doi", ""),
            "title": result.get("title", ""),
            "abstract": abstract,
            "year": result.get("pubYear", ""),
            "journal": result.get("journalTitle", ""),
            "suggested_category": category,
            "source_url": (
                f"https://europepmc.org/articles/{pmcid}"
            ),
        })

    return papers


def main():
    all_papers = []
    seen = {}

    for category, query in QUERIES.items():
        print(f"\nSearching: {category}")

        try:
            papers = search_papers(
                category,
                query,
            )

            added = 0

            for paper in papers:
                pmcid = paper["pmcid"]

                if pmcid in seen:
                    existing = seen[pmcid]
                    categories = existing[
                        "suggested_category"
                    ].split("|")

                    if category not in categories:
                        existing["suggested_category"] += (
                            "|" + category
                        )

                    continue

                seen[pmcid] = paper
                all_papers.append(paper)
                added += 1

            print("Retrieved:", len(papers))
            print("Unique additions:", added)

        except requests.RequestException as error:
            print("Search failed:", error)

        time.sleep(2)

    if not all_papers:
        print("No papers found.")
        return

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(all_papers[0].keys()),
        )

        writer.writeheader()
        writer.writerows(all_papers)

    print("\nDiscovery complete")
    print("Unique papers:", len(all_papers))
    print("Saved to:", OUTPUT)


if __name__ == "__main__":
    main()