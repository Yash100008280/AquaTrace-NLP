import csv
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/raw/xml"
MANIFEST = ROOT / "data/paper_download_manifest.csv"
OUTPUT = ROOT / "data/processed/scientific_sections.jsonl"


def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def get_text(element):
    return clean_text("".join(element.itertext()))


def remove_namespaces(root):
    for element in root.iter():
        element.tag = element.tag.split("}")[-1]
    return root


EXCLUDED_SECTIONS = {
    "references",
    "acknowledgments",
    "acknowledgements",
    "funding",
    "author contributions",
    "conflict of interest",
    "conflicts of interest",
    "supplementary materials",
    "data availability",
    "ethics statement",
}

EXCLUDED_SECTIONS.update({
    "funding statement",
    "funding information",
    "data availability statement",
    "author contributions",
    "author information",
    "competing interests",
    "institutional review board statement",
    "informed consent statement",
    "supplementary information",
    "supplementary materials",
    "publisher's note",
    "abbreviations",
})


def extract_sections(element, parent_title="Body"):
    title_element = element.find("title")
    title = (
        get_text(title_element)
        if title_element is not None
        else parent_title
    )

    normalized_title = re.sub(
        r"^\s*\d+(?:\.\d+)*\.?\s*",
        "",
        title.lower(),
    ).strip()

    if normalized_title in EXCLUDED_SECTIONS:
        return []

    paragraphs = []
    for paragraph in element.findall("p"):
        text = get_text(paragraph)
        if len(text.split()) >= 20:
            paragraphs.append(text)

    sections = []
    if paragraphs:
        sections.append({
            "section": title,
            "text": "\n\n".join(paragraphs),
        })

    for subsection in element.findall("sec"):
        sections.extend(
            extract_sections(
                subsection,
                parent_title=title,
            )
        )

    return sections


def extract_paper(metadata):
    pmcid = metadata["pmcid"]
    path = INPUT / f"{pmcid}.xml"

    root = ET.parse(path).getroot()
    root = remove_namespaces(root)

    records = []

    abstract = root.find("./front/article-meta/abstract")

    if abstract is not None:
        paragraphs = [
            get_text(p)
            for p in abstract.findall(".//p")
        ]

        text = clean_text(" ".join(paragraphs))

        if not text:
            text = get_text(abstract)
            text = re.sub(
                r"^Abstract\s*",
                "",
                text,
                flags=re.IGNORECASE,
            )

        # Remove appended keywords
        text = re.split(
            r"\bKeywords\s*:",
            text,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip()

        if len(text.split()) >= 20:
            records.append({
                "section": "Abstract",
                "text": text,
            })

    body = root.find("./body")
    if body is not None:
        records.extend(extract_sections(body))

    results = []
    for index, record in enumerate(records):
        results.append({
            "document_id": pmcid,
            "section_id": f"{pmcid}_{index}",
            "title": metadata["title"],
            "section": record["section"],
            "text": record["text"],
            "source_path": metadata["source_path"],
            "source_url": metadata["source_url"],
            "doi": metadata["doi"],
            "license": metadata["license"],
            "suggested_category": metadata["suggested_category"],
            "word_count": len(record["text"].split()),
        })

    return results


def main():
    with MANIFEST.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        papers = list(csv.DictReader(file))

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    total_sections = 0
    total_words = 0
    successful = 0
    failed = 0

    with OUTPUT.open(
        "w",
        encoding="utf-8",
    ) as file:
        for paper in papers:
            try:
                records = extract_paper(paper)

                for record in records:
                    file.write(
                        json.dumps(
                            record,
                            ensure_ascii=False,
                        ) + "\n"
                    )
                    total_words += record["word_count"]

                total_sections += len(records)
                successful += 1

                print(
                    paper["pmcid"],
                    "Sections:",
                    len(records),
                )

            except Exception as error:
                failed += 1
                print(
                    "FAILED:",
                    paper["pmcid"],
                    error,
                )

    print("\nExtraction summary")
    print("Papers processed:", successful)
    print("Failed papers:", failed)
    print("Total sections:", total_sections)
    print("Total words:", total_words)
    print("Saved to:", OUTPUT)


if __name__ == "__main__":
    main()