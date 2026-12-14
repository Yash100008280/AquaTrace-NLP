import csv
import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFEST = ROOT / "data" / "download_manifest.csv"

SOURCES = [
    # CAUSES AND DRIVERS
    (
        "epa_hab_causes.html",
        "CAUSES_DRIVERS",
        "https://www.epa.gov/habs/what-causes-habs",
    ),
    (
        "noaa_hab_causes.html",
        "CAUSES_DRIVERS",
        "https://oceanservice.noaa.gov/facts/why_habs.html",
    ),
    (
        "noaa_nutrient_drivers.html",
        "CAUSES_DRIVERS",
        "https://www.noaa.gov/about-glri/glri-focus-area-3-nonpoint-source-pollution/decision-support-tools-for-nutrients-and-habs",
    ),

    # WATER QUALITY
    (
        "epa_lake_erie_water_quality.html",
        "WATER_QUALITY",
        "https://www.epa.gov/glwqa/lake-erie-water-quality-data",
    ),
    (
        "noaa_water_quality_metadata.html",
        "WATER_QUALITY",
        "https://www.ncei.noaa.gov/metadata/granule/geoportal/rest/metadata/item/GLERL-CIGLR-HAB-LakeErie-water-qual.0303633/html",
    ),

    # HEALTH IMPACTS
    (
        "cdc_freshwater_health.html",
        "HEALTH_IMPACTS",
        "https://www.cdc.gov/harmful-algal-blooms/hcp/clinical-signs/symptoms-freshwater-harmful-algal-blooms.html",
    ),
    (
        "noaa_hab_impacts.html",
        "HEALTH_IMPACTS",
        "https://oceanservice.noaa.gov/education/tutorial-coastal/harmful-algal-blooms/habs02.html",
    ),
    (
        "noaa_lake_erie_faq.html",
        "HEALTH_IMPACTS",
        "https://coastalscience.noaa.gov/science-areas/habs/hab-forecasts/lake-erie/faqs/",
    ),

    # MONITORING AND FORECASTING
    (
        "noaa_lake_erie_forecast.html",
        "MONITORING_FORECASTING",
        "https://coastalscience.noaa.gov/science-areas/habs/hab-forecasts/lake-erie/",
    ),
    (
        "noaa_satellite_monitoring.html",
        "MONITORING_FORECASTING",
        "https://www.nesdis.noaa.gov/harmful-algae-blooms-habs",
    ),
    (
        "noaa_great_lakes_monitoring.html",
        "MONITORING_FORECASTING",
        "https://oceanservice.noaa.gov/hazards/hab/great-lakes.html",
    ),

    # MITIGATION AND POLICY
    (
        "epa_hab_mitigation.html",
        "MITIGATION_POLICY",
        "https://www.epa.gov/water-research/harmful-algal-blooms-mitigation-and-treatment-research",
    ),
    (
        "epa_lake_erie_nutrients.html",
        "MITIGATION_POLICY",
        "https://www.epa.gov/glwqa/lake-erie-nutrients",
    ),
    (
        "epa_action_plan.html",
        "MITIGATION_POLICY",
        "https://www.epa.gov/glwqa/us-action-plan-lake-erie",
    ),
    (
        "epa_milestone_report_2025.pdf",
        "MITIGATION_POLICY",
        "https://www.epa.gov/system/files/documents/2026-06/lake_erie_dap_final-6-15-26.pdf",
    ),

    # GENERAL BACKGROUND
    (
        "epa_cyanobacteria_overview.html",
        "GENERAL_BACKGROUND",
        "https://www.epa.gov/habs/learn-about-harmful-algae-cyanobacteria-and-cyanotoxins",
    ),
    (
        "epa_about_lake_erie.html",
        "GENERAL_BACKGROUND",
        "https://www.epa.gov/greatlakes/lake-erie",
    ),
    (
        "noaa_hab_background.html",
        "GENERAL_BACKGROUND",
        "https://oceanservice.noaa.gov/education/tutorial-coastal/harmful-algal-blooms/habs01.html",
    ),
    (
        "noaa_hab_overview.html",
        "GENERAL_BACKGROUND",
        "https://www.noaa.gov/what-is-harmful-algal-bloom",
    ),
]

# Phase 12: Additional scientific documents
SOURCES.extend([
    # HEALTH IMPACTS
    (
        "epa_cylindrospermopsin_health.pdf",
        "HEALTH_IMPACTS",
        "https://www.epa.gov/sites/default/files/2017-06/documents/cylindrospermopsin-support-report-2015.pdf",
    ),
    (
        "cdc_freshwater_clinical.html",
        "HEALTH_IMPACTS",
        "https://www.cdc.gov/harmful-algal-blooms/hcp/clinical-signs/symptoms-freshwater-harmful-algal-blooms.html",
    ),
    (
        "cdc_saltwater_clinical.html",
        "HEALTH_IMPACTS",
        "https://www.cdc.gov/harmful-algal-blooms/hcp/clinical-signs/symptoms-saltwater-harmful-algal-blooms.html",
    ),

    # MITIGATION AND POLICY
    (
        "epa_cyanotoxin_response_toolkit.pdf",
        "MITIGATION_POLICY",
        "https://www.epa.gov/sites/default/files/2021-05/documents/cyanotoxins-preparedeness-response-toolkit-2021.pdf",
    ),
    (
        "epa_recreational_water_criteria.pdf",
        "MITIGATION_POLICY",
        "https://www.epa.gov/system/files/documents/2021-08/final-tsd-implement-2019-rwqc.pdf.pdf",
    ),
    (
        "cdc_hab_prevention.html",
        "MITIGATION_POLICY",
        "https://www.cdc.gov/harmful-algal-blooms/prevention/",
    ),

    # GENERAL BACKGROUND
    (
        "cdc_recognize_hab.html",
        "GENERAL_BACKGROUND",
        "https://www.cdc.gov/harmful-algal-blooms/about/how-to-recognize-a-harmful-algal-bloom.html",
    ),
    (
        "epa_additional_cyanotoxin_information.html",
        "GENERAL_BACKGROUND",
        "https://www.epa.gov/ground-water-and-drinking-water/additional-information-about-cyanotoxins-drinking-water",
    ),
])

# Batch 2: USGS scientific documents
SOURCES.extend([
    (
        "usgs_climate_change_hab.pdf",
        "CAUSES_DRIVERS",
        "https://pubs.usgs.gov/of/2025/1004/ofr20251004.pdf",
    ),
    (
        "usgs_blue_mesa_hab.pdf",
        "CAUSES_DRIVERS",
        "https://pubs.usgs.gov/sir/2025/5109/sir20255109.pdf",
    ),
    (
        "usgs_lake_anna_drivers.html",
        "CAUSES_DRIVERS",
        "https://pubs.usgs.gov/publication/70279654",
    ),
    (
        "usgs_hab_science_vision.pdf",
        "GENERAL_BACKGROUND",
        "https://pubs.usgs.gov/circ/1520/cir1520.pdf",
    ),
    (
        "usgs_midwest_hab.pdf",
        "GENERAL_BACKGROUND",
        "https://pubs.usgs.gov/fs/2022/3011/fs20223011.pdf",
    ),
    (
        "usgs_new_york_hab.html",
        "GENERAL_BACKGROUND",
        "https://pubs.usgs.gov/publication/70227470",
    ),
    (
        "usgs_finger_lakes_sensors.html",
        "MONITORING_FORECASTING",
        "https://pubs.usgs.gov/publication/sir20245010/full",
    ),
    (
        "usgs_texas_monitoring.html",
        "MONITORING_FORECASTING",
        "https://pubs.usgs.gov/publication/fs20083009",
    ),
    (
        "usgs_hab_management.html",
        "MITIGATION_POLICY",
        "https://pubs.usgs.gov/publication/gip215",
    ),
    (
        "usgs_lake_okeechobee_management.html",
        "MITIGATION_POLICY",
        "https://pubs.usgs.gov/publication/sir20245091",
    ),
    (
        "usgs_raritan_cyanotoxins.html",
        "WATER_QUALITY",
        "https://pubs.usgs.gov/publication/sir20265128",
    ),
])

# Temporarily exclude blocked websites
BLOCKED_FILES = {
    "noaa_nutrient_drivers.html",
    "cdc_freshwater_health.html",
    "noaa_hab_overview.html",
    "cdc_freshwater_clinical.html",
    "cdc_saltwater_clinical.html",
    "cdc_hab_prevention.html",
    "cdc_recognize_hab.html",
}

SOURCES = [
    source for source in SOURCES
    if source[0] not in BLOCKED_FILES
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
        headers={"User-Agent": "AquaTrace-NLP Academic Research"},
    )
    response.raise_for_status()

    content = response.content

    # Prevent duplicate documents using content hashes
    content_hash = hashlib.sha256(content).hexdigest()

    if MANIFEST.exists():
        with MANIFEST.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as file:
            for row in csv.DictReader(file):
                existing_path = ROOT / row["source_path"]

                if (
                    row["sha256"] == content_hash
                    and existing_path.exists()
                ):
                    print(
                        f"DUPLICATE: {filename} "
                        f"matches {row['source_path']}"
                    )
                    return None

    content_type = response.headers.get("Content-Type", "").lower()

    if extension == ".pdf":
        if not content.startswith(b"%PDF-"):
            raise ValueError("Response is not a valid PDF")

    elif extension == ".html":
        if "html" not in content_type:
            raise ValueError("Response is not HTML")

        soup = BeautifulSoup(content, "html.parser")
        title = soup.title.get_text(strip=True) if soup.title else ""
        print("Page title:", title)

        if len(soup.get_text(strip=True)) < 300:
            raise ValueError("HTML contains insufficient text")

    destination.write_bytes(content)
    print(f"DOWNLOADED: {filename}")

    return {
        "source_path": destination.relative_to(ROOT).as_posix(),
        "source_url": url,
        "final_url": response.url,
        "suggested_category": category,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "sha256": content_hash,
        "size_bytes": len(content),
    }


def discover_epa_documents():
    page_url = (
        "https://www.epa.gov/ground-water-and-drinking-water/"
        "drinking-water-health-advisory-documents-cyanobacterial-toxins"
    )

    response = requests.get(page_url, timeout=60)
    response.raise_for_status()

    soup = BeautifulSoup(
        response.content,
        "html.parser",
    )

    documents = []
    seen = set()

    for link in soup.find_all("a", href=True):
        url = urljoin(page_url, link["href"])
        parsed = urlparse(url)

        if parsed.hostname != "www.epa.gov":
            continue

        if not parsed.path.lower().endswith(".pdf"):
            continue

        if url in seen:
            continue

        seen.add(url)

        filename = "epa_" + Path(parsed.path).name

        documents.append((
            filename,
            "HEALTH_IMPACTS",
            url,
        ))

    print("Discovered PDFs:", len(documents))

    return documents


def main():
    try:
        SOURCES.extend(discover_epa_documents())
    except requests.RequestException as error:
        print("EPA discovery failed:", error)

    MANIFEST.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fields = [
        "source_path",
        "source_url",
        "final_url",
        "suggested_category",
        "downloaded_at",
        "sha256",
        "size_bytes",
    ]

    successful = 0
    failed = 0

    with MANIFEST.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)

        if file.tell() == 0:
            writer.writeheader()

        for filename, category, url in SOURCES:
            try:
                result = download_document(filename, category, url)

                if result:
                    writer.writerow(result)
                    file.flush()
                    successful += 1

            except Exception as error:
                print(f"FAILED: {filename}: {error}")
                failed += 1

            time.sleep(1)

    print("\nDownload summary")
    print("New downloads:", successful)
    print("Failed:", failed)


if __name__ == "__main__":
    main()