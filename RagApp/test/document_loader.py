
from pypdf import PdfReader
from pathlib import Path


def load_pdf(file_path):

    # Check whether the PDF exists
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    # Open the PDF
    reader = PdfReader(path)

    # Store extracted text
    extracted_text = ""

    # Read every page
    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text()

        if text:
            extracted_text += text + "\n"

        print(f"Processed page: {page_number}")

    return extracted_text


# Test the function
if __name__ == "__main__":

    pdf_text = load_pdf("documents/Employee-Handbook.pdf")

    print("\n========== EXTRACTED TEXT ==========\n")

    print(pdf_text)
