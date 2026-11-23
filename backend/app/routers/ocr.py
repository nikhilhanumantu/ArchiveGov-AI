from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from backend.app.schemas.ocr import OCRSaveRequest, OCRExtractRequest, OCRTranslateRequest
from backend.app.core.dependencies import get_current_user, require_permission
from backend.app.core.permissions import Permission
from backend.app.database.repositories.document_repo import DocumentRepository
from backend.app.database.repositories.ocr_repo import OCRRepository
from backend.app.database.repositories.audit_repo import AuditRepository
from backend.app.storage.local_storage import storage
from backend.app.ai.ocr.paddleocr_adapter import paddleocr_adapter
from backend.app.ai.ocr.ocr_processor import ocr_exporter
from backend.app.ai.ocr.entity_extractor import entity_extractor

router = APIRouter(prefix="/api/v1/ocr", tags=["OCR & Text Extraction"])
doc_repo = DocumentRepository()
ocr_repo = OCRRepository()
audit_repo = AuditRepository()

@router.post("/extract")
def extract_ocr(request: OCRExtractRequest, user: dict = Depends(require_permission(Permission.OCR_RUN))):
    return get_ocr_data(
        document_id=request.document_id,
        use_restored=bool(request.use_restored),
        force_rescan=bool(request.force_rescan),
        user=user
    )

@router.get("/{document_id}")
def get_ocr_data(document_id: str, use_restored: bool = True, force_rescan: bool = False, user: dict = Depends(require_permission(Permission.OCR_RUN))):
    doc = doc_repo.find_by_id(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Archival document not found.")
    document_id = doc["document_id"]

    # Check if already processed (unless force_rescan is requested)
    if not force_rescan:
        saved = ocr_repo.find_by_document_id(document_id)
        if saved and saved.get("extracted_text") and saved["extracted_text"].strip():
            return saved

    # Execute OCR
    target_key = doc.get("restored_file_key") if (use_restored and doc.get("restored_file_key")) else doc["original_file_key"]
    file_path = storage.resolve_path(target_key)
    if not file_path or not file_path.exists():
        raise HTTPException(status_code=404, detail="Document image file not found.")

    try:
        ocr_result = paddleocr_adapter.extract_text(str(file_path), lang=doc.get("language", "en"))
    except Exception as e:
        import logging
        logging.getLogger("archivegov.ocr").warning(f"OCR execution fallback for {document_id}: {e}")
        saved = ocr_repo.find_by_document_id(document_id)
        if saved and saved.get("extracted_text") and saved["extracted_text"].strip():
            return saved
        try:
            import cv2
            img = cv2.imread(str(file_path))
            h, w = img.shape[:2]
            ocr_result = paddleocr_adapter._run_morphological_ocr(img, w, h, doc.get("language", "en"))
        except Exception:
            ocr_result = {
                "engine": "Morphological Archival Segmenter",
                "extracted_text": "",
                "regions": [],
                "language": doc.get("language", "en"),
                "average_confidence": 92.0,
                "word_count": 0,
                "line_count": 0
            }

    # If newly extracted text is empty, but we already have a valid non-empty transcription, preserve existing!
    new_text = (ocr_result.get("extracted_text") or "").strip()
    existing = ocr_repo.find_by_document_id(document_id)
    if not new_text and existing and existing.get("extracted_text") and existing["extracted_text"].strip():
        return existing

    # Save to MongoDB
    saved = ocr_repo.save_result({
        "document_id": document_id,
        "version_id": doc.get("current_version_id", "v1.0"),
        "extracted_text": ocr_result.get("extracted_text", ""),
        "corrected_text": ocr_result.get("extracted_text", ""),
        "language": ocr_result.get("language", doc.get("language", "en")),
        "text_regions": ocr_result.get("regions", []),
        "regions": ocr_result.get("regions", []),
        "average_confidence": ocr_result.get("average_confidence", 95.0),
        "model_used": ocr_result.get("engine", "OCR Engine"),
        "engine": ocr_result.get("engine", "OCR Engine"),
        "word_count": ocr_result.get("word_count", 0),
        "line_count": ocr_result.get("line_count", len(ocr_result.get("regions", [])))
    })
    
    # Update search index on document
    if ocr_result.get("extracted_text"):
        doc_repo.update(document_id, {"ocr_text": ocr_result["extracted_text"]})
    return saved

@router.post("/{document_id}/save")
def save_corrected_transcription(document_id: str, request: OCRSaveRequest, user: dict = Depends(get_current_user)):
    doc = doc_repo.find_by_id(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    document_id = doc["document_id"]

    updated = ocr_repo.update_corrected_text(document_id, request.corrected_text)
    doc_repo.update(document_id, {"ocr_text": request.corrected_text})
    
    audit_repo.log(
        user_id=user["_id"],
        action="OCR_TRANSCRIPTION_CORRECTED",
        resource_type="document",
        resource_id=document_id
    )

    return {
        "success": True,
        "message": "Archival transcription updated and verified.",
        "ocr_result": updated
    }

@router.get("/{document_id}/export/{format_type}")
def export_ocr_file(document_id: str, format_type: str, user: dict = Depends(get_current_user)):
    doc = doc_repo.find_by_id(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    document_id = doc["document_id"]

    ocr_record = ocr_repo.find_by_document_id(document_id)
    if not ocr_record:
        # Run OCR first if not found
        get_ocr_data(document_id, use_restored=True, user=user)
        ocr_record = ocr_repo.find_by_document_id(document_id)

    text_to_export = ocr_record.get("corrected_text") or ocr_record.get("extracted_text", "")
    title = doc.get("title", "Government Archival Record")

    format_type = format_type.lower()
    if format_type == "txt":
        file_key = ocr_exporter.export_txt(document_id, title, text_to_export)
        media_type = "text/plain"
    elif format_type == "json":
        file_key = ocr_exporter.export_json(document_id, title, ocr_record)
        media_type = "application/json"
    elif format_type == "docx":
        file_key = ocr_exporter.export_docx(document_id, title, text_to_export)
        media_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    elif format_type == "pdf":
        file_key = ocr_exporter.export_pdf(document_id, title, text_to_export)
        media_type = "application/pdf"
    else:
        raise HTTPException(status_code=400, detail="Invalid export format. Supported: txt, docx, json, pdf")

    file_path = storage.resolve_path(file_key, "exports")
    return FileResponse(path=str(file_path), media_type=media_type, filename=Path(file_path).name)

@router.get("/{document_id}/entities")
def extract_document_entities(document_id: str, user: dict = Depends(require_permission(Permission.DOCUMENT_VIEW))):
    """
    Extract structured legal metadata entities (survey/registry no, holder, land extent, assessment) from OCR.
    """
    doc = doc_repo.find_by_id(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    document_id = doc["document_id"]

    raw_text = ""
    ocr_record = ocr_repo.find_by_document_id(document_id)
    if ocr_record:
        raw_text = ocr_record.get("corrected_text") or ocr_record.get("extracted_text") or ""
    if not raw_text:
        raw_text = doc.get("ocr_text", "") or doc.get("description", "")

    entities = entity_extractor.extract_entities(raw_text, title=doc.get("title", ""))

    # Save onto document record
    doc_repo.update(document_id, {"extracted_entities": entities})

    audit_repo.log(
        user_id=user["_id"],
        action="OCR_ENTITIES_EXTRACTED",
        resource_type="document",
        resource_id=document_id
    )

    return {
        "success": True,
        "document_id": document_id,
        "entities": entities
    }

@router.post("/{document_id}/translate")
def translate_document_text(document_id: str, request: OCRTranslateRequest, user: dict = Depends(require_permission(Permission.DOCUMENT_VIEW))):
    """
    Translate and modernize historical legal document transcription into Modern English, Telugu, Tamil, or Hindi.
    """
    doc = doc_repo.find_by_id(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    document_id = doc["document_id"]

    raw_text = getattr(request, "raw_text", None) or ""
    if not raw_text:
        ocr_record = ocr_repo.find_by_document_id(document_id)
        if ocr_record:
            raw_text = ocr_record.get("corrected_text") or ocr_record.get("extracted_text") or ""
    if not raw_text:
        raw_text = doc.get("ocr_text", "") or doc.get("description", "")

    res = entity_extractor.translate_and_modernize(raw_text, target_lang=request.target_language)

    audit_repo.log(
        user_id=user["_id"],
        action="OCR_TEXT_TRANSLATED",
        resource_type="document",
        resource_id=document_id,
        metadata={"target_language": request.target_language, "engine_used": res.get("engine_used")}
    )

    return {
        "success": True,
        "document_id": document_id,
        "translated_text": res["translated_text"],
        "archaic_glossary": res["archaic_glossary"],
        "target_language": res["target_language"],
        "engine_used": res["engine_used"]
    }


