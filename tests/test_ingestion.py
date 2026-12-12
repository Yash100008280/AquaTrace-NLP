
import pytest
import pymupdf

from src.ingestion.loader import load_document


def test_pdf_parser(tmp_path):

    path = tmp_path / "sample.pdf"

    with pymupdf.open() as pdf:

        page = pdf.new_page()

        page.insert_text(
            (72, 72),
            "Phosphorus contributes to algal growth."
        )

        pdf.save(path)

    documents = load_document(str(path))

    assert len(documents) == 1

    assert "Phosphorus" in documents[0].text

    assert documents[0].locator == "page:1"


def test_html_parser(tmp_path):

    path = tmp_path / "sample.html"

    path.write_text(
        """
        <html>
            <nav>Unwanted menu</nav>
            <main>
                <p>Lake Erie water quality</p>
            </main>
        </html>
        """,
        encoding="utf-8"
    )

    documents = load_document(str(path))

    assert len(documents) == 1

    assert "Lake Erie" in documents[0].text

    assert "Unwanted menu" not in documents[0].text


def test_csv_parser(tmp_path):

    path = tmp_path / "sample.csv"

    path.write_text(
        "lake,parameter,value,unit\n"
        "Lake Erie,Phosphorus,0.08,mg/L\n",
        encoding="utf-8"
    )

    documents = load_document(str(path))

    assert len(documents) == 1

    assert "Phosphorus" in documents[0].text

    assert (
        documents[0].metadata["original_record"]["value"]
        == "0.08"
    )


def test_exact_duplicate_identity(tmp_path):

    first = tmp_path / "first.html"
    second = tmp_path / "second.html"

    content = "<main>Water quality</main>"

    first.write_text(content, encoding="utf-8")
    second.write_text(content, encoding="utf-8")

    doc1 = load_document(str(first))[0]
    doc2 = load_document(str(second))[0]

    assert doc1.document_id == doc2.document_id


def test_unsupported_format(tmp_path):

    path = tmp_path / "sample.txt"

    path.write_text("Test", encoding="utf-8")

    with pytest.raises(ValueError):

        load_document(str(path))
