"""
PDF Parser -- text-first extraction with vision fallback.

Strategy:
1. Try PyMuPDF text extraction (fast, free, no API call)
2. If text < MIN_CHARS (page is likely a scan/image), fall back to base64 image
   so the LLM can do vision-based extraction.
3. Classify each page by keywords to help the planner.
"""
import fitz  # PyMuPDF
import os
import base64
import io
from typing import Dict, List, Tuple, Optional


# If a page yields fewer than this many non-whitespace chars, treat it as image-only
MIN_TEXT_CHARS = 80

# Page type classification keywords
PAGE_TYPE_KEYWORDS: Dict[str, List[str]] = {
    "admission": [
        "admission", "admit", "history", "presenting complaint", "chief complaint",
        "hpi", "past medical history", "pmh", "review of systems", "ros",
        "social history", "family history", "allergies"
    ],
    "progress_note": [
        "progress note", "daily note", "soap note", "subjective", "objective",
        "assessment", "plan", "attending note", "resident note"
    ],
    "discharge": [
        "discharge summary", "discharge note", "discharge diagnosis",
        "discharge medications", "discharge instructions", "discharge condition",
        "follow up", "follow-up", "aftercare"
    ],
    "medications": [
        "medication", "medications", "drug", "pharmacy", "prescription",
        "dose", "dosage", "mg", "tablet", "capsule", "infusion",
        "admission medication", "discharge medication", "med reconciliation"
    ],
    "labs": [
        "laboratory", "lab result", "blood test", "serum", "plasma",
        "wbc", "rbc", "hemoglobin", "hematocrit", "platelet",
        "sodium", "potassium", "creatinine", "glucose", "troponin",
        "pending", "resulted", "reference range"
    ],
    "radiology": [
        "radiology", "imaging", "x-ray", "ct scan", "mri", "ultrasound",
        "echocardiogram", "echo", "impression", "finding"
    ],
    "operative": [
        "operative report", "procedure note", "surgical", "operation",
        "anesthesia", "intraoperative", "postoperative"
    ],
}


class PDFParser:
    def __init__(self, output_dir: str = "data/extracted"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self._text_cache: Dict[str, Dict[int, str]] = {}  # pdf_path -> {page: text}
        self._info_cache: Dict[str, Dict] = {}

    # ------------------------------------------------------------------
    # Core extraction
    # ------------------------------------------------------------------

    def get_document_info(self, pdf_path: str) -> Dict:
        """Returns total pages and metadata. Cached."""
        if pdf_path in self._info_cache:
            return self._info_cache[pdf_path]

        for attempt in range(3):
            try:
                doc = fitz.open(pdf_path)
                info = {
                    "total_pages": len(doc),
                    "metadata": doc.metadata,
                    "pdf_path": pdf_path,
                }
                doc.close()
                self._info_cache[pdf_path] = info
                return info
            except Exception as e:
                print(f"  [Parser] get_document_info attempt {attempt+1} failed: {e}")
                if attempt == 2:
                    return {"total_pages": 0, "metadata": {}, "pdf_path": pdf_path}

    def extract_text(self, pdf_path: str, page_num: int) -> str:
        """
        Extract text from a single page using PyMuPDF.
        Returns empty string on failure. Caches results.
        """
        # Check cache
        if pdf_path in self._text_cache and page_num in self._text_cache[pdf_path]:
            return self._text_cache[pdf_path][page_num]

        for attempt in range(3):
            try:
                doc = fitz.open(pdf_path)
                if page_num >= len(doc):
                    doc.close()
                    return ""
                page = doc.load_page(page_num)
                text = page.get_text("text")  # plain text
                doc.close()

                # Cache it
                if pdf_path not in self._text_cache:
                    self._text_cache[pdf_path] = {}
                self._text_cache[pdf_path][page_num] = text
                return text

            except Exception as e:
                print(f"  [Parser] extract_text page {page_num} attempt {attempt+1} failed: {e}")
                if attempt == 2:
                    return ""

    def extract_all_text(self, pdf_path: str) -> Dict[int, str]:
        """
        Extract text from ALL pages at once. Much more efficient for the agent
        since it can scan the whole document without repeated file opens.
        Returns dict: page_number -> text
        """
        if pdf_path in self._text_cache:
            # Already cached
            return self._text_cache[pdf_path]

        for attempt in range(3):
            try:
                doc = fitz.open(pdf_path)
                texts = {}
                for i in range(len(doc)):
                    page = doc.load_page(i)
                    texts[i] = page.get_text("text")
                doc.close()
                self._text_cache[pdf_path] = texts
                print(f"  [Parser] Extracted text from {len(texts)} pages.")
                return texts
            except Exception as e:
                print(f"  [Parser] extract_all_text attempt {attempt+1} failed: {e}")
                if attempt == 2:
                    return {}

    def extract_page_as_image(self, pdf_path: str, page_num: int,
                               dpi_scale: float = 2.0) -> str:
        """
        Extract a page as a base64 PNG for vision-based LLM extraction.
        Falls back to lower resolution on memory error.
        Returns empty string on complete failure.
        """
        scales_to_try = [dpi_scale, 1.5, 1.0]

        for scale in scales_to_try:
            for attempt in range(2):
                try:
                    doc = fitz.open(pdf_path)
                    if page_num >= len(doc):
                        doc.close()
                        return ""
                    page = doc.load_page(page_num)
                    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale))
                    img_data = pix.tobytes("png")
                    doc.close()
                    return base64.b64encode(img_data).decode("utf-8")
                except MemoryError:
                    print(f"  [Parser] MemoryError at scale {scale}, trying lower DPI...")
                    break  # Try next scale
                except Exception as e:
                    print(f"  [Parser] extract_page_as_image page {page_num} "
                          f"scale {scale} attempt {attempt+1}: {e}")
                    if attempt == 1:
                        continue  # next scale

        print(f"  [Parser] WARN: Could not extract page {page_num} as image after all attempts.")
        return ""

    def is_image_only(self, text: str) -> bool:
        """Heuristic: is this page a scanned image rather than text?"""
        return len(text.strip().replace("\n", "")) < MIN_TEXT_CHARS

    # ------------------------------------------------------------------
    # Page classification
    # ------------------------------------------------------------------

    def classify_page(self, text: str) -> str:
        """
        Classify a page type based on keyword matching.
        Returns one of: admission, progress_note, discharge, medications,
                        labs, radiology, operative, unknown
        """
        text_lower = text.lower()
        scores: Dict[str, int] = {}

        for page_type, keywords in PAGE_TYPE_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in text_lower)
            if score > 0:
                scores[page_type] = score

        if not scores:
            return "unknown"
        return max(scores, key=lambda k: scores[k])

    def classify_all_pages(self, pdf_path: str) -> Dict[int, str]:
        """
        Classify every page and return page_number -> page_type.
        """
        all_text = self.extract_all_text(pdf_path)
        classifications = {}
        for page_num, text in all_text.items():
            classifications[page_num] = self.classify_page(text)
        return classifications

    def get_pages_by_type(self, pdf_path: str) -> Dict[str, List[int]]:
        """
        Returns a dict mapping page types to list of page numbers.
        Useful for the planner to know where to look.
        """
        classifications = self.classify_all_pages(pdf_path)
        result: Dict[str, List[int]] = {}
        for page_num, page_type in classifications.items():
            result.setdefault(page_type, []).append(page_num)
        return result
