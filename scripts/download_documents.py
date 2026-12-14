
import csv
import hashlib
import time
import requests

from datetime import datetime, timezone
from pathlib import Path
from bs4 import BeautifulSoup


ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "raw"

MANIFEST = ROOT / "data" / "download_manifest.csv"


SOURCES = [

    # CAUSES AND DRIVERS

    (
        "epa_hab_causes.html",
        "CAUSES_DRIVERS",
        "https://www.epa.gov/habs/what-causes-habs"
    ),
    (
        "noaa_hab_causes.html",
        "CAUSES_DRIVERS",
        "https://oceanservice.noaa.gov/facts/why_habs.html"
    ),
    (
        "noaa_nutrient_drivers.html",
        "CAUSES_DRIVERS",
        "https://www.noaa.gov/about-glri/glri-focus-area-3-nonpoint-source-pollution/decision-support-tools-for-nutrients-and-habs"
    ),

    # WATER QUALITY

    (
        "epa_lake_erie_water_quality.html",
        "WATER_QUALITY",
        "https://www.epa.gov/glwqa/lake-erie-water-quality-data"
    ),
    (
        "noaa_water_quality_metadata.html",
        "WATER_QUALITY",
        "https://www.ncei.noaa.gov/metadata/granule/geoportal/rest/metadata/item/GLERL-CIGLR-HAB-LakeErie-water-qual.0303633/html"
    ),

    # HEALTH IMPACTS

    (
        "cdc_freshwater_health.html",
        "HEALTH_IMPACTS",
        "https://www.cdc.gov/harmful-algal-blooms/hcp/clinical-signs/symptoms-freshwater-harmful-algal-blooms.html"
    ),
    (
        "noaa_hab_impacts.html",
        "HEALTH_IMPACTS",
        "https://oceanservice.noaa.gov/education/tutorial-coastal/harmful-algal-blooms/habs02.html"
    ),
    (
        "noaa_lake_erie_faq.html",
        "HEALTH_IMPACTS",
        "https://coastalscience.noaa.gov/science-areas/habs/hab-forecasts/lake-erie/faqs/"
    ),

    # MONITORING AND FORECASTING

    (
        "noaa_lake_erie_forecast.html",
        "MONITORING_FORECASTING",
        "https://coastalscience.noaa.gov/science-areas/habs/hab-forecasts/lake-erie/"
    ),
    (
        "noaa_satellite_monitoring.html",
        "MONITORING_FORECASTING",
        "https://www.nesdis.noaa.gov/harmful-algae-blooms-habs"
    ),
    (
        "noaa_great_lakes_monitoring.html",
        "MONITORING_FORECASTING",
        "https://oceanservice.noaa.gov/hazards/hab/great-lakes.html"
    ),

    # MITIGATION AND POLICY

    (
        "epa_hab_mitigation.html",
        "MITIGATION_POLICY",
        "https://www.epa.gov/water-research/harmful-algal-blooms-mitigation-and-treatment-research"
    ),
    (
        "epa_lake_erie_nutrients.html",
        "MITIGATION_POLICY",
        "https://www.epa.gov/glwqa/lake-erie-nutrients"
    ),
    (
        "epa_action_plan.html",
        "MITIGATION_POLICY",
        "https://www.epa.gov/glwqa/us-action-plan-lake-erie"
    ),
    (
        "epa_milestone_report_2025.pdf",
        "MITIGATION_POLICY",
        "https://www.epa.gov/system/files/documents/2026-06/lake_erie_dap_final-6-15-26.pdf"
    ),

    # GENERAL BACKGROUND

    (
        "epa_cyanobacteria_overview.html",
        "GENERAL_BACKGROUND",
        "https://www.epa.gov/habs/learn-about-harmful-algae-cyanobacteria-and-cyanotoxins"
    ),
    (
        "epa_about_lake_erie.html",
        "GENERAL_BACKGROUND",
        "https://www.epa.gov/greatlakes/lake-erie"
    ),
    (
        "noaa_hab_background.html",
        "GENERAL_BACKGROUND",
        "https://oceanservice.noaa.gov/education/tutorial-coastal/harmful-algal-blooms/habs01.html"
    ),
    (
        "noaa_hab_overview.html",
        "GENERAL_BACKGROUND",
        "https://www.noaa.gov/what-is-harmful-algal-bloom"
    )
]


def download_document(filename, category, url):

    extension = Path(filename).suffix.lower()

    folder = RAW / extension.lstrip(".")

    folder.mkdir(parents=True, exist_ok=True)

    destination = folder / filename

    if destination.exists():

        print(f"SKIPPED: {filename}")

        return None

    response = requests.get(
        url,
        timeout=60,
        headers={
            "User-Agent": "AquaTrace-NLP Academic Research"
        }
    )

    response.raise_for_status()

    content = response.content

    content_type = response.headers.get(
        "Content-Type", ""
    ).lower()

    if extension == ".pdf":

        if not content.startswith(b"%PDF-"):

            raise ValueError(
                "Response is not a valid PDF"
            )

    elif extension == ".html":

        if "html" not in content_type:

            raise ValueError(
                "Response is not HTML"
            )

        soup = BeautifulSoup(
            content,
            "html.parser"
        )

        title = (
            soup.title.get_text(strip=True)
            if soup.title else ""
        )

        print("Page title:", title)

        if len(soup.get_text(strip=True)) < 300:

            raise ValueError(
                "HTML contains insufficient text"
            )

    destination.write_bytes(content)

    print(f"DOWNLOADED: {filename}")

    return {
        "source_path": destination.relative_to(
            ROOT
        ).as_posix(),

        "source_url": url,

        "final_url": response.url,

        "suggested_category": category,

        "downloaded_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "sha256": hashlib.sha256(
            content
        ).hexdigest(),

        "size_bytes": len(content)
    }


def main():

    MANIFEST.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fields = [
        "source_path",
        "source_url",
        "final_url",
        "suggested_category",
        "downloaded_at",
        "sha256",
        "size_bytes"
    ]

    successful = 0

    failed = 0

    with MANIFEST.open(
        "a",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        if file.tell() == 0:

            writer.writeheader()

        for filename, category, url in SOURCES:

            try:

                result = download_document(
                    filename,
                    category,
                    url
                )

                if result:

                    writer.writerow(result)

                    file.flush()

                    successful += 1

            except Exception as error:

                print(
                    f"FAILED: {filename}: {error}"
                )

                failed += 1

            time.sleep(1)

    print("\nDownload summary")

    print("New downloads:", successful)

    print("Failed:", failed)


if __name__ == "__main__":

    main()
