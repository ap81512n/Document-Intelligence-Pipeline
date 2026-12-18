"""Smoke-test native PDF, OCR, and multimodal parsers on selected PDFs.

Examples:
    uv run python scripts/check_parsers.py path/to/contract.pdf
    uv run python scripts/check_parsers.py --cuad --limit 2 --mode native
    uv run python scripts/check_parsers.py --cuad --category Distributor --mode all

OCR and vision calls are opt-in because their providers may require optional
dependencies, local runtimes, credentials, or billable external services.
"""

# PyMuPDF's runtime API is not fully typed.
# mypy: disable-error-code="no-untyped-call"

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

import pymupdf  # noqa: E402

from document_intelligence.config import get_settings  # noqa: E402
from document_intelligence.extraction import (  # noqa: E402
    DocumentClassifier,
    ExtractionMethod,
    PDFParser,
)
from document_intelligence.models.vision_adapter import (  # noqa: E402
    OpenAIVisionAdapter,
    VisionAdapterConfig,
    VisionImage,
)
from document_intelligence.parsers.multimodal_parser import MultimodalParser  # noqa: E402
from document_intelligence.parsers.ocr import (  # noqa: E402
    OCRPageImage,
    PaddleOCREngine,
    TesseractOCREngine,
    recognize_pending_pages,
)

DEFAULT_CUAD_ROOT = REPOSITORY_ROOT / "data" / "cuad" / "raw" / "contracts" / "full_contract_pdf"


def _arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdfs", nargs="*", type=Path, help="PDF files to inspect")
    parser.add_argument(
        "--cuad",
        action="store_true",
        help="select PDFs from the repository's raw CUAD contract tree",
    )
    parser.add_argument(
        "--cuad-root",
        type=Path,
        default=DEFAULT_CUAD_ROOT,
        help="CUAD PDF root used with --cuad",
    )
    parser.add_argument(
        "--category",
        help="case-insensitive substring filter on a CUAD PDF's relative path",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1,
        help="maximum sorted CUAD PDFs to process (default: 1)",
    )
    parser.add_argument(
        "--mode",
        choices=("native", "ocr", "multimodal", "all"),
        default="native",
        help="processing path(s); multimodal/all can make external model calls",
    )
    parser.add_argument(
        "--ocr-engine",
        choices=("tesseract", "paddle"),
        default="tesseract",
        help="optional local OCR provider (default: tesseract)",
    )
    parser.add_argument(
        "--ocr-all-pages",
        action="store_true",
        help="run OCR on every page, including pages not routed to OCR",
    )
    parser.add_argument("--dpi", type=int, default=120, help="PDF rasterization DPI (36-300)")
    parser.add_argument("--model", default="gpt-4o-mini", help="vision model name")
    args = parser.parse_args(argv)

    if args.cuad and args.pdfs:
        parser.error("pass PDF paths or --cuad, not both")
    if not args.cuad and (args.category or args.limit != 1):
        parser.error("--category and --limit are only valid with --cuad")
    if args.cuad and args.limit < 1:
        parser.error("--limit must be positive")
    if not args.cuad and not args.pdfs:
        parser.error("provide at least one PDF path or use --cuad")
    if not 36 <= args.dpi <= 300:
        parser.error("--dpi must be between 36 and 300")
    return args


def _selected_pdfs(args: argparse.Namespace) -> list[Path]:
    if not args.cuad:
        return [path.expanduser().resolve() for path in args.pdfs]

    root = args.cuad_root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"CUAD PDF directory does not exist: {root}")
    candidates = sorted(path for path in root.rglob("*.pdf") if path.is_file())
    if args.category:
        term = args.category.casefold()
        candidates = [
            path for path in candidates if term in path.relative_to(root).as_posix().casefold()
        ]
    return candidates[: args.limit]


def _render_pages(
    source: Path,
    page_numbers: tuple[int, ...],
    dpi: int,
) -> dict[int, tuple[bytes, int, int]]:
    rendered: dict[int, tuple[bytes, int, int]] = {}
    scale = dpi / 72
    with pymupdf.open(source, filetype="pdf") as pdf:
        for page_number in page_numbers:
            page = pdf.load_page(page_number - 1)
            pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
            rendered[page_number] = (pixmap.tobytes("png"), pixmap.width, pixmap.height)
    return rendered


def _ocr_engine(name: str) -> TesseractOCREngine | PaddleOCREngine:
    if name == "paddle":
        return PaddleOCREngine()
    return TesseractOCREngine()


def _vision_parser(model_name: str) -> MultimodalParser:
    settings = get_settings()
    configured_key = (
        settings.openai_api_key.get_secret_value() if settings.openai_api_key is not None else None
    )
    api_key = os.getenv("OPENAI_API_KEY") or configured_key
    adapter = OpenAIVisionAdapter(
        config=VisionAdapterConfig(model=model_name),
        api_key=api_key,
    )
    return MultimodalParser(adapter)


def _check_pdf(source: Path, args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    errors: list[dict[str, str | int]] = []
    report: dict[str, Any] = {
        "source": str(source),
        "status": "ok",
        "processing_time_seconds": 0.0,
        "page_count": None,
        "classification": None,
        "route": None,
        "routing_decisions": [],
        "extraction_methods": [],
        "method_page_counts": {},
        "empty_pages": [],
        "processing_errors": errors,
    }

    try:
        classifier = DocumentClassifier()
        classification = classifier.classify_document(source)
        parsed = PDFParser(classifier=classifier).parse(source)
        report.update(
            {
                "page_count": parsed.page_count,
                "classification": parsed.classification.value,
                "route": parsed.route.value,
                "routing_decisions": [
                    {
                        "page": page.page_number,
                        "classification": page.classification.value,
                        "route": page.route.value,
                    }
                    for page in classification.pages
                ],
            }
        )
        output_text = {page.page_number: page.text for page in parsed.pages}
        method_counts: Counter[str] = Counter(page.extraction_method.value for page in parsed.pages)

        run_ocr = args.mode in {"ocr", "all"}
        if run_ocr:
            ocr_page_numbers = (
                tuple(page.page_number for page in parsed.pages)
                if args.ocr_all_pages or args.mode == "all"
                else parsed.pending_ocr_pages
            )
            if ocr_page_numbers:
                rendered = _render_pages(source, ocr_page_numbers, args.dpi)
                images = tuple(
                    OCRPageImage(
                        page_number=number,
                        image_bytes=image_bytes,
                        width=width,
                        height=height,
                    )
                    for number, (image_bytes, width, height) in rendered.items()
                )
                if args.ocr_all_pages or args.mode == "all":
                    engine = _ocr_engine(args.ocr_engine)
                    for image in images:
                        try:
                            result = engine.recognize(image)
                            if result.page_number != image.page_number:
                                raise ValueError(
                                    f"OCR engine returned page {result.page_number} for "
                                    f"input page {image.page_number}"
                                )
                            output_text[result.page_number] = result.text
                            method_counts[ExtractionMethod.OCR.value] += 1
                        except Exception as exc:
                            errors.append(
                                {
                                    "stage": "ocr",
                                    "page": image.page_number,
                                    "error": f"{type(exc).__name__}: {exc}",
                                }
                            )
                else:
                    ocr_results = recognize_pending_pages(
                        parsed,
                        images,
                        _ocr_engine(args.ocr_engine),
                    )
                    for result in ocr_results:
                        output_text[result.page_number] = result.text
                        method_counts[ExtractionMethod.OCR.value] += 1
            elif args.mode == "ocr":
                report["ocr_note"] = (
                    "No pages were routed to OCR; use --ocr-all-pages to force a smoke test."
                )

        if args.mode in {"multimodal", "all"}:
            vision = _vision_parser(args.model)
            page_numbers = tuple(page.page_number for page in parsed.pages)
            rendered = _render_pages(source, page_numbers, args.dpi)
            parsed_pages = {page.page_number: page for page in parsed.pages}
            for page_number, (image_bytes, width, height) in rendered.items():
                page = parsed_pages[page_number]
                try:
                    vision_page = vision.parse_page(
                        VisionImage(
                            page_number=page_number,
                            image_bytes=image_bytes,
                            width=width,
                            height=height,
                            source_path=source,
                        ),
                        classification=page.classification,
                        text_statistics=page.text_statistics,
                        image_statistics=page.image_statistics,
                    )
                    output_text[page_number] = vision_page.text
                    method_counts[ExtractionMethod.VISION.value] += 1
                except Exception as exc:
                    errors.append(
                        {
                            "stage": "multimodal",
                            "page": page_number,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )

        report["method_page_counts"] = dict(sorted(method_counts.items()))
        report["extraction_methods"] = sorted(method_counts)
        report["empty_pages"] = sorted(
            page_number for page_number, text in output_text.items() if not text.strip()
        )
    except Exception as exc:
        errors.append({"stage": "document", "error": f"{type(exc).__name__}: {exc}"})

    report["processing_time_seconds"] = round(time.perf_counter() - started, 3)
    if errors:
        report["status"] = "error"
    return report


def main(argv: list[str] | None = None) -> int:
    args = _arguments(argv)
    try:
        sources = _selected_pdfs(args)
    except OSError as exc:
        print(json.dumps({"status": "error", "processing_errors": [str(exc)]}))
        return 2
    if not sources:
        print(json.dumps({"status": "error", "processing_errors": ["No PDFs matched selection"]}))
        return 2

    reports = [_check_pdf(source, args) for source in sources]
    for report in reports:
        print(json.dumps(report, sort_keys=True))
    return 1 if any(report["status"] == "error" for report in reports) else 0


if __name__ == "__main__":
    sys.exit(main())
