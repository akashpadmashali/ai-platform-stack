"""
title: Stirling PDF Tools
author: ai-platform
description: Extract PDF text, reformat with custom HTML/CSS fonts (like Helvetica) via html_to_pdf, or watermark, redact, merge, split, compress, OCR, protect, and convert PDFs via local Stirling-PDF server.
required_open_webui_version: 0.6.0
version: 1.1.0
"""

import asyncio
import hashlib
import io
import uuid

import requests
from pydantic import BaseModel, Field
from pypdf import PdfReader

from open_webui.models.files import FileForm, Files
from open_webui.storage.provider import Storage
from open_webui.tools.builtin import _get_accessible_chat_files


class Tools:
    class Valves(BaseModel):
        STIRLING_URL: str = Field(
            default="http://stirling-pdf.ai-platform.svc.cluster.local:8080",
            description="Base URL of the internal Stirling-PDF service.",
        )
        REQUEST_TIMEOUT: int = Field(
            default=120,
            description="HTTP timeout in seconds for Stirling-PDF operations.",
        )

    def __init__(self):
        self.valves = self.Valves()

    async def _resolve_pdfs(
        self, __files__: list = None, __user__: dict = None, file_id: str = ""
    ) -> list:
        pairs = await _get_accessible_chat_files(__files__, __user__, file_id or None)
        out = []
        for item, f in pairs:
            path = Storage.get_file(f.path)
            out.append((f.id, f.filename or item.get("name") or "document.pdf", path))
        return out

    async def _save_output_file(
        self, content: bytes, out_name: str, content_type: str, __user__: dict
    ) -> str:
        uid = (__user__ or {}).get("id", "")
        fid = str(uuid.uuid4())
        stored_name = f"{fid}_{out_name}"
        tags = {
            "OpenWebUI-User-Id": uid,
            "OpenWebUI-File-Id": fid,
        }
        contents, file_path = await asyncio.to_thread(
            Storage.upload_file, io.BytesIO(content), stored_name, tags
        )
        file_hash = hashlib.sha256(contents).hexdigest()
        await Files.insert_new_file(
            uid,
            FileForm(
                id=fid,
                filename=out_name,
                path=file_path,
                data={},
                meta={
                    "name": out_name,
                    "content_type": content_type,
                    "size": len(contents),
                    "file_hash": file_hash,
                    "data": {},
                },
            ),
        )
        return f"/api/v1/files/{fid}/content"

    async def _call_stirling(
        self,
        endpoint: str,
        files_list: list,
        data: dict,
        out_name: str,
        out_mime: str,
        __user__: dict,
    ) -> str:
        url = f"{self.valves.STIRLING_URL.rstrip('/')}{endpoint}"

        def _post():
            opened = []
            multipart = []
            try:
                for field_name, fname, fpath, mime in files_list:
                    fh = open(fpath, "rb")
                    opened.append(fh)
                    multipart.append((field_name, (fname, fh, mime)))
                return requests.post(
                    url,
                    files=multipart,
                    data=data,
                    timeout=self.valves.REQUEST_TIMEOUT,
                )
            finally:
                for fh in opened:
                    fh.close()

        resp = await asyncio.to_thread(_post)
        if resp.status_code != 200:
            return f"Stirling-PDF error ({resp.status_code}): {resp.text[:500]}"
        dl_url = await self._save_output_file(resp.content, out_name, out_mime, __user__)
        size_kb = round(len(resp.content) / 1024, 1)
        return f"Done ({size_kb} KB). Download here: [{out_name}]({dl_url})"

    async def list_chat_pdfs(
        self,
        __files__: list = None,
        __user__: dict = None,
    ) -> str:
        """
        List files attached to this chat along with their file_id values.
        """
        files = await self._resolve_pdfs(__files__, __user__)
        if not files:
            return "No files are currently attached to this chat."
        return "\n".join(f"- file_id: {fid} | filename: {fname}" for fid, fname, _ in files)

    async def extract_pdf_text(
        self,
        file_id: str = "",
        __files__: list = None,
        __user__: dict = None,
    ) -> str:
        """
        Extract full text page-by-page from an attached PDF so you can inspect, edit, or reformat it into a new PDF with html_to_pdf.
        :param file_id: Optional Open WebUI file ID if multiple files are attached.
        """
        files = await self._resolve_pdfs(__files__, __user__, file_id)
        if not files:
            return "Please attach a PDF file to the chat first."
        fid, fname, fpath = files[0]

        def _read():
            reader = PdfReader(fpath)
            pages = []
            for idx, page in enumerate(reader.pages, 1):
                pages.append(f"--- Page {idx} ---\n{page.extract_text() or ''}")
            return "\n\n".join(pages)

        return await asyncio.to_thread(_read)

    async def html_to_pdf(
        self,
        html_content: str,
        output_filename: str = "edited_document.pdf",
        __user__: dict = None,
    ) -> str:
        """
        Render a complete HTML/CSS document into a downloadable PDF using Stirling-PDF. Use this whenever editing, restyling, or changing fonts (e.g. font-family: Helvetica, Arial, sans-serif) of a cover letter or document.
        :param html_content: Complete HTML document string starting with <!DOCTYPE html> including inline <style> CSS.
        :param output_filename: Desired output filename ending in .pdf.
        """
        if not output_filename.lower().endswith(".pdf"):
            output_filename = f"{output_filename}.pdf"
        url = f"{self.valves.STIRLING_URL.rstrip('/')}/api/v1/convert/html/pdf"

        def _post():
            return requests.post(
                url,
                files=[("fileInput", ("document.html", html_content.encode("utf-8"), "text/html"))],
                data={"zoom": "1"},
                timeout=self.valves.REQUEST_TIMEOUT,
            )

        resp = await asyncio.to_thread(_post)
        if resp.status_code != 200:
            return f"Stirling-PDF error ({resp.status_code}): {resp.text[:500]}"
        dl_url = await self._save_output_file(resp.content, output_filename, "application/pdf", __user__)
        return f"Done ({round(len(resp.content)/1024, 1)} KB). Download here: [{output_filename}]({dl_url})"

    async def markdown_to_pdf(
        self,
        markdown_content: str,
        output_filename: str = "document.pdf",
        __user__: dict = None,
    ) -> str:
        """
        Convert Markdown text into a formatted PDF file and return a download link.
        :param markdown_content: Full Markdown document text.
        :param output_filename: Desired output filename ending in .pdf.
        """
        if not output_filename.lower().endswith(".pdf"):
            output_filename = f"{output_filename}.pdf"
        url = f"{self.valves.STIRLING_URL.rstrip('/')}/api/v1/convert/markdown/pdf"

        def _post():
            return requests.post(
                url,
                files=[("fileInput", ("document.md", markdown_content.encode("utf-8"), "text/markdown"))],
                timeout=self.valves.REQUEST_TIMEOUT,
            )

        resp = await asyncio.to_thread(_post)
        if resp.status_code != 200:
            return f"Stirling-PDF error ({resp.status_code}): {resp.text[:500]}"
        dl_url = await self._save_output_file(resp.content, output_filename, "application/pdf", __user__)
        return f"Done ({round(len(resp.content)/1024, 1)} KB). Download here: [{output_filename}]({dl_url})"

    async def compress_pdf(
        self,
        optimize_level: int = 5,
        grayscale: bool = False,
        file_id: str = "",
        __files__: list = None,
        __user__: dict = None,
    ) -> str:
        """
        Compress an attached PDF file to reduce size.
        :param optimize_level: Compression level from 1 (least) to 9 (most). Default 5.
        :param grayscale: Convert pages to grayscale for smaller output.
        :param file_id: Optional Open WebUI file ID if multiple files are attached.
        """
        files = await self._resolve_pdfs(__files__, __user__, file_id)
        if not files:
            return "Please attach a PDF file to the chat first."
        fid, fname, fpath = files[0]
        base = fname.rsplit(".", 1)[0]
        return await self._call_stirling(
            "/api/v1/misc/compress-pdf",
            [("fileInput", fname, fpath, "application/pdf")],
            {
                "optimizeLevel": str(max(1, min(9, int(optimize_level)))),
                "linearize": "false",
                "normalize": "false",
                "grayscale": str(bool(grayscale)).lower(),
            },
            f"{base}_compressed.pdf",
            "application/pdf",
            __user__,
        )

    async def rotate_pdf(
        self,
        angle: int = 90,
        file_id: str = "",
        __files__: list = None,
        __user__: dict = None,
    ) -> str:
        """
        Rotate all pages of an attached PDF by 90, 180, or 270 degrees clockwise.
        :param angle: Rotation angle (90, 180, or 270).
        :param file_id: Optional Open WebUI file ID.
        """
        files = await self._resolve_pdfs(__files__, __user__, file_id)
        if not files:
            return "Please attach a PDF file to the chat first."
        fid, fname, fpath = files[0]
        base = fname.rsplit(".", 1)[0]
        return await self._call_stirling(
            "/api/v1/general/rotate-pdf",
            [("fileInput", fname, fpath, "application/pdf")],
            {"angle": str(angle)},
            f"{base}_rotated.pdf",
            "application/pdf",
            __user__,
        )

    async def remove_pdf_pages(
        self,
        page_numbers: str,
        file_id: str = "",
        __files__: list = None,
        __user__: dict = None,
    ) -> str:
        """
        Remove specified pages from an attached PDF (e.g. "2" or "1,3-5").
        :param page_numbers: Comma-separated pages or ranges to delete (1-indexed).
        :param file_id: Optional Open WebUI file ID.
        """
        files = await self._resolve_pdfs(__files__, __user__, file_id)
        if not files:
            return "Please attach a PDF file to the chat first."
        fid, fname, fpath = files[0]
        base = fname.rsplit(".", 1)[0]
        return await self._call_stirling(
            "/api/v1/general/remove-pages",
            [("fileInput", fname, fpath, "application/pdf")],
            {"pageNumbers": page_numbers},
            f"{base}_trimmed.pdf",
            "application/pdf",
            __user__,
        )

    async def split_pdf_pages(
        self,
        page_numbers: str = "all",
        file_id: str = "",
        __files__: list = None,
        __user__: dict = None,
    ) -> str:
        """
        Split or extract pages from an attached PDF (returns PDF or ZIP if multiple splits).
        :param page_numbers: Page list/ranges like "1-3" or "all".
        :param file_id: Optional Open WebUI file ID.
        """
        files = await self._resolve_pdfs(__files__, __user__, file_id)
        if not files:
            return "Please attach a PDF file to the chat first."
        fid, fname, fpath = files[0]
        base = fname.rsplit(".", 1)[0]
        url = f"{self.valves.STIRLING_URL.rstrip('/')}/api/v1/general/split-pages"

        def _post():
            with open(fpath, "rb") as fh:
                return requests.post(
                    url,
                    files=[("fileInput", (fname, fh, "application/pdf"))],
                    data={"pageNumbers": page_numbers},
                    timeout=self.valves.REQUEST_TIMEOUT,
                )

        resp = await asyncio.to_thread(_post)
        if resp.status_code != 200:
            return f"Stirling-PDF error ({resp.status_code}): {resp.text[:500]}"
        ctype = resp.headers.get("Content-Type", "application/pdf")
        ext = "zip" if "zip" in ctype.lower() else "pdf"
        out_name = f"{base}_split.{ext}"
        dl_url = await self._save_output_file(resp.content, out_name, ctype, __user__)
        return f"Done ({round(len(resp.content)/1024, 1)} KB). Download here: [{out_name}]({dl_url})"

    async def merge_attached_pdfs(
        self,
        __files__: list = None,
        __user__: dict = None,
    ) -> str:
        """
        Merge all PDF files attached to the current chat in the order provided.
        """
        files = await self._resolve_pdfs(__files__, __user__)
        if len(files) < 2:
            return "Please attach at least 2 PDF files to merge."
        file_list = [("fileInput", fname, fpath, "application/pdf") for _, fname, fpath in files]
        return await self._call_stirling(
            "/api/v1/general/merge-pdfs",
            file_list,
            {"sortType": "orderProvided", "removeCertSign": "true"},
            "merged.pdf",
            "application/pdf",
            __user__,
        )

    async def add_pdf_watermark(
        self,
        watermark_text: str,
        font_size: int = 30,
        rotation: int = 45,
        opacity: float = 0.4,
        file_id: str = "",
        __files__: list = None,
        __user__: dict = None,
    ) -> str:
        """
        Add a text watermark across all pages of an attached PDF.
        :param watermark_text: Text to stamp across each page (e.g. "CONFIDENTIAL").
        :param font_size: Font size in pt (default 30).
        :param rotation: Angle in degrees (default 45).
        :param opacity: Opacity from 0.1 to 1.0 (default 0.4).
        :param file_id: Optional Open WebUI file ID.
        """
        files = await self._resolve_pdfs(__files__, __user__, file_id)
        if not files:
            return "Please attach a PDF file to the chat first."
        fid, fname, fpath = files[0]
        base = fname.rsplit(".", 1)[0]
        return await self._call_stirling(
            "/api/v1/security/add-watermark",
            [("fileInput", fname, fpath, "application/pdf")],
            {
                "watermarkType": "text",
                "watermarkText": watermark_text,
                "alphabet": "roman",
                "fontSize": str(font_size),
                "rotation": str(rotation),
                "opacity": str(opacity),
                "customColor": "#888888",
                "convertPDFToImage": "false",
                "widthSpacer": "50",
                "heightSpacer": "50",
            },
            f"{base}_watermarked.pdf",
            "application/pdf",
            __user__,
        )

    async def redact_pdf_text(
        self,
        text_to_redact: str,
        use_regex: bool = False,
        file_id: str = "",
        __files__: list = None,
        __user__: dict = None,
    ) -> str:
        """
        Automatically redact/black-out specified strings or regex patterns in an attached PDF.
        :param text_to_redact: Newline-separated strings (or regexes) to redact.
        :param use_regex: Set true if text_to_redact contains regex patterns.
        :param file_id: Optional Open WebUI file ID.
        """
        files = await self._resolve_pdfs(__files__, __user__, file_id)
        if not files:
            return "Please attach a PDF file to the chat first."
        fid, fname, fpath = files[0]
        base = fname.rsplit(".", 1)[0]
        return await self._call_stirling(
            "/api/v1/security/auto-redact",
            [("fileInput", fname, fpath, "application/pdf")],
            {
                "listOfText": text_to_redact,
                "useRegex": str(bool(use_regex)).lower(),
                "wholeWordSearch": "false",
                "caseSensitive": "false",
                "redactColor": "#000000",
                "customPadding": "0",
                "convertPDFToImage": "true",
            },
            f"{base}_redacted.pdf",
            "application/pdf",
            __user__,
        )

    async def add_pdf_password(
        self,
        password: str,
        file_id: str = "",
        __files__: list = None,
        __user__: dict = None,
    ) -> str:
        """
        Encrypt an attached PDF with a user password (AES-256).
        :param password: Password required to open the output PDF.
        :param file_id: Optional Open WebUI file ID.
        """
        files = await self._resolve_pdfs(__files__, __user__, file_id)
        if not files:
            return "Please attach a PDF file to the chat first."
        fid, fname, fpath = files[0]
        base = fname.rsplit(".", 1)[0]
        return await self._call_stirling(
            "/api/v1/security/add-password",
            [("fileInput", fname, fpath, "application/pdf")],
            {"password": password, "ownerPassword": password, "keyLength": "256"},
            f"{base}_protected.pdf",
            "application/pdf",
            __user__,
        )

    async def ocr_pdf(
        self,
        languages: str = "eng",
        file_id: str = "",
        __files__: list = None,
        __user__: dict = None,
    ) -> str:
        """
        Run Tesseract OCR on a scanned PDF to make its text selectable and searchable.
        :param languages: Comma-separated Tesseract language codes (default "eng").
        :param file_id: Optional Open WebUI file ID.
        """
        files = await self._resolve_pdfs(__files__, __user__, file_id)
        if not files:
            return "Please attach a PDF file to the chat first."
        fid, fname, fpath = files[0]
        base = fname.rsplit(".", 1)[0]
        return await self._call_stirling(
            "/api/v1/misc/ocr-pdf",
            [("fileInput", fname, fpath, "application/pdf")],
            {
                "languages": languages,
                "ocrType": "skip-text",
                "ocrRenderType": "hocr",
                "deskew": "true",
            },
            f"{base}_ocr.pdf",
            "application/pdf",
            __user__,
        )

    async def pdf_to_word(
        self,
        file_id: str = "",
        __files__: list = None,
        __user__: dict = None,
    ) -> str:
        """
        Convert an attached PDF into an editable Word (.docx) document.
        :param file_id: Optional Open WebUI file ID.
        """
        files = await self._resolve_pdfs(__files__, __user__, file_id)
        if not files:
            return "Please attach a PDF file to the chat first."
        fid, fname, fpath = files[0]
        base = fname.rsplit(".", 1)[0]
        return await self._call_stirling(
            "/api/v1/convert/pdf/word",
            [("fileInput", fname, fpath, "application/pdf")],
            {"outputFormat": "docx"},
            f"{base}.docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            __user__,
        )

