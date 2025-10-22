import pdfplumber

def extract_pdf_content(pdf_path: str):
    """
    Extracts all text (including tables) from the PDF in one continuous flow.
    Tables are read as plain text inline, preserving reading order naturally.
    """
    full_text = ""

    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            # Extract everything visible on the page (text + table cells)
            text = page.extract_text(x_tolerance=1, y_tolerance=1)
            if text:
                full_text += text.strip() + "\n\n"

    # Save as plain text
    # with open(output_txt, "w", encoding="utf-8") as f:
    #     f.write(full_text.strip())

    print(f"✅ Extracted all PDF text (with tables inline)")
    return full_text




    # Preview first 800 characters
    