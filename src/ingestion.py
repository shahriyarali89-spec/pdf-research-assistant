from pathlib import Path

import pymupdf
from langchain_core.documents import Document


PDF_PATH = Path("data/pdfs/attention_is_all_you_need.pdf")


def load_pdf(pdf_path: Path) -> list[Document]:
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    documents = []

    with pymupdf.open(pdf_path) as pdf:
        for page_index, page in enumerate(pdf):
            text = page.get_text("text").strip()

            if not text:
                continue

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": pdf_path.name,
                        "page": page_index + 1,
                        "page_label": f"Page {page_index + 1}",
                        "content_type": "text",
                    },
                )
            )

    return documents


if __name__ == "__main__":
    docs = load_pdf(PDF_PATH)

    print(f"Documents created: {len(docs)}")

    for doc in docs[:3]:
        print("\nPage:", doc.metadata["page"])
        print("Characters:", len(doc.page_content))
        print(doc.page_content[:250])
