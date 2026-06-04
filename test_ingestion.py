from ingestion.pdf_parser import PDFParser
import os

def test_extraction():
    data_dir = "data"
    patient_pdf = os.path.join(data_dir, "patient 2.pdf")
    
    parser = PDFParser()
    print(f"Opening {patient_pdf}...")
    
    # Extract text from all pages
    doc = parser.extract_all_text(patient_pdf)
    for i in sorted(doc.keys())[:5]:
        print(f"--- Page {i+1} ---")
        print(doc[i][:500] + "...")
        print("-" * 20)

if __name__ == "__main__":
    test_extraction()
