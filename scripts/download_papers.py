import csv
import time
import hashlib
import requests
import re

import xml.etree.ElementTree as ET

from pathlib import Path
from datetime import datetime, timezone
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/scientific_papers.csv"

OUTPUT = ROOT / "data/raw/xml"

MANIFEST = ROOT / "data/paper_download_manifest.csv"

API = (
    "https://www.ebi.ac.uk/europepmc/"
    "webservices/rest"
)

# Start with a small batch
MAX_PAPERS = 100

OUTPUT.mkdir(parents=True, exist_ok=True)


retry = Retry(
    total=3,
    backoff_factor=2,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"],
    respect_retry_after_header=True
)

session = requests.Session()

session.mount(
    "https://",
    HTTPAdapter(max_retries=retry)
)

def extract_license(root):

    licenses = []

    for element in root.iter():

        tag = element.tag.split("}")[-1]

        if tag != "license":
            continue

        for node in element.iter():

            for key, value in node.attrib.items():

                if key.split("}")[-1] == "href":
                    licenses.append(value)

    return sorted(set(licenses))


def is_allowed_license(licenses):

    # Conservative policy: CC BY and CC0 only

    pattern = (
        r"^https?://creativecommons\.org/"
        r"(?:licenses/by/[0-9.]+|publicdomain/zero/1\.0)/?$"
    )

    return bool(licenses) and all(
        re.fullmatch(pattern, url)
        for url in licenses
    )

def download_paper(paper):

    pmcid = paper["pmcid"]

    destination = OUTPUT / f"{pmcid}.xml"

    if destination.exists():

        print(f"SKIPPED: {pmcid}")
        return None

    url = f"{API}/{pmcid}/fullTextXML"

    response = session.get(
        url,
        timeout=(15, 120)
    )

    response.raise_for_status()

    content = response.content

    root = ET.fromstring(content)

    licenses = extract_license(root)

    if not is_allowed_license(licenses):

        print(f"LICENSE REVIEW: {pmcid}")
        print("License:", licenses)

        return None

    body = root.find(".//body")

    if body is None:

        print(f"NO ARTICLE BODY: {pmcid}")
        return None

    destination.write_bytes(content)

    print(f"DOWNLOADED: {pmcid}")

    return {
        "pmcid": pmcid,
        "doi": paper["doi"],
        "title": paper["title"],
        "suggested_category": paper[
            "suggested_category"
        ],
        "source_url": paper["source_url"],
        "download_url": url,
        "source_path": destination.relative_to(
            ROOT
        ).as_posix(),
        "license": "|".join(licenses),
        "downloaded_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "sha256": hashlib.sha256(
            content
        ).hexdigest(),
        "size_bytes": len(content)
    }

def main():

    with INPUT.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        papers = list(csv.DictReader(file))

    fields = [
        "pmcid",
        "doi",
        "title",
        "suggested_category",
        "source_url",
        "download_url",
        "source_path",
        "license",
        "downloaded_at",
        "sha256",
        "size_bytes"
    ]

    successful = 0
    failed = 0
    skipped = 0
    attempted = 0

    with MANIFEST.open(
        "a",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        if file.tell() == 0:
            writer.writeheader()

        for paper in papers:

            destination = OUTPUT / (
                paper["pmcid"] + ".xml"
            )

            if destination.exists():
                continue

            if attempted >= MAX_PAPERS:
                break

            attempted += 1

            try:

                result = download_paper(paper)

                if result:

                    writer.writerow(result)
                    file.flush()

                    successful += 1

                else:

                    skipped += 1

            except Exception as error:

                print(
                    f"FAILED: {paper['pmcid']}: "
                    f"{error}"
                )

                failed += 1

            time.sleep(2)

    print("\nDownload summary")

    print("Available paper records:", len(papers))
    print("Attempted:", attempted)
    print("New downloads:", successful)
    print("Skipped:", skipped)
    print("Failed:", failed)


if __name__ == "__main__":
    main()