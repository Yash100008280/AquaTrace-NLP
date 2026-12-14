import csv
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MANIFEST = ROOT / "data/provenance/paper_download_manifest.csv"
OUTPUT = ROOT / "docs/SCIENTIFIC_SOURCES.md"


def main():
    with MANIFEST.open(encoding="utf-8-sig") as file:
        papers = list(csv.DictReader(file))

    lines = [
        "# Scientific Dataset Sources",
        "",
        "Scientific passages were extracted from the following articles.",
        "",
        "The recorded article licenses are CC BY 4.0.",
        "",
        "Modifications include XML extraction, whitespace normalization, "
        "chunking, deduplication and AI-assisted classification.",
        "",
        "The original authors do not endorse the generated annotations.",
        "",
    ]

    missing = []

    for index, paper in enumerate(papers, start=1):
        path = ROOT / paper["source_path"]

        authors = []
        copyright_text = []

        if path.exists():
            root = ET.parse(path).getroot()

            for element in root.iter():
                element.tag = element.tag.split("}")[-1]

            for author in root.findall("./front/article-meta//contrib"):
                role = author.get("contrib-type")

                if role not in (None, "author"):
                    continue

                name_element = author.find(".//name")

                if name_element is not None:
                    given = name_element.findtext("given-names", "")
                    surname = name_element.findtext("surname", "")
                    name = f"{given} {surname}".strip()
                else:
                    name = ""

                if not name:
                    for tag in [
                        "string-name",
                        "collab",
                    ]:
                        element = author.find(f".//{tag}")

                        if element is not None:
                            name = " ".join(element.itertext()).strip()

                            if name:
                                break

                if name and name not in authors:
                    authors.append(name)

            for item in root.findall(
                "./front/article-meta/permissions/copyright-statement"
            ):
                copyright_text.append("".join(item.itertext()).strip())

        if not authors:
            missing.append(paper["pmcid"])

        lines.extend([
            f"## {index}. {paper['title']}",
            "",
            f"- Authors: {', '.join(authors) or 'See original article'}",
            f"- PMCID: {paper['pmcid']}",
            f"- DOI: {paper['doi']}",
            f"- Source: {paper['source_url']}",
            f"- License: {paper['license']}",
            f"- Copyright: {'; '.join(copyright_text) or 'See original article'}",
            "",
        ])

    OUTPUT.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print(f"Articles documented: {len(papers)}")
    print(f"Missing author metadata: {len(missing)}")
    print(f"Missing IDs: {missing}")
    print(f"Saved to: {OUTPUT}")


if __name__ == "__main__":
    main()