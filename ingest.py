import re
import json
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional

import pandas as pd
import docx2txt
import pytesseract
from PIL import Image
from bs4 import BeautifulSoup
from tqdm import tqdm
from pypdf import errors as pypdf_errors

# ATUALIZADO: Importação corrigida para o novo local
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma

import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from rag_core import (
    BASE_DIR,
    DOCUMENTS_DIR,
    DB_DIR,
    COLLECTION_NAME,
    get_embeddings,
)


MANIFEST_FILE = BASE_DIR / "manifest.json"


SUPPORTED_EXTENSIONS = {
    ".txt",
    ".md",
    ".pdf",
    ".docx",
    ".csv",
    ".xlsx",
    ".xls",
    ".html",
    ".htm",
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".tif",
    ".tiff",
}


WHATSAPP_PATTERN_1 = re.compile(
    r"^(\d{1,2}/\d{1,2}/\d{2,4}),?\s+(\d{1,2}:\d{2})(?:\s?[APMapm\.]{2,4})?\s+-\s+([^:]+):\s+(.*)$"
)

WHATSAPP_PATTERN_2 = re.compile(
    r"^\[(\d{1,2}/\d{1,2}/\d{2,4}),?\s+(\d{1,2}:\d{2}(?::\d{2})?)\]\s+([^:]+):\s+(.*)$"
)


def file_hash(path: Path) -> str:
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(block)
    return sha256.hexdigest()


def load_manifest() -> Dict[str, Any]:
    if not MANIFEST_FILE.exists():
        return {}

    try:
        with open(MANIFEST_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_manifest(manifest: Dict[str, Any]):
    with open(MANIFEST_FILE, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)


def common_metadata(path: Path) -> Dict[str, Any]:
    rel_path = path.relative_to(BASE_DIR).as_posix()
    return {
        "source": rel_path,
        "file_name": path.name,
        "file_type": path.suffix.lower(),
        "sha256": file_hash(path),
    }


def parse_whatsapp_text(text: str, base_meta: Dict[str, Any]) -> List[Document]:
    """
    Tenta transformar exportações WhatsApp em documentos por mensagem.
    Também lida com mensagens de múltiplas linhas.
    """
    docs = []
    current = None

    lines = text.splitlines()

    for line in lines:
        line = line.strip("\ufeff").rstrip()

        match = WHATSAPP_PATTERN_1.match(line) or WHATSAPP_PATTERN_2.match(line)

        if match:
            if current:
                docs.append(current)

            date, time, sender, message = match.groups()

            meta = dict(base_meta)
            meta.update({
                "doc_kind": "whatsapp_message",
                "whatsapp_date": date,
                "whatsapp_time": time,
                "whatsapp_sender": sender.strip(),
            })

            content = (
                f"Data: {date}\n"
                f"Hora: {time}\n"
                f"Remetente: {sender.strip()}\n"
                f"Mensagem: {message.strip()}"
            )

            current = Document(page_content=content, metadata=meta)

        else:
            if current:
                current.page_content += "\n" + line
            elif line.strip():
                meta = dict(base_meta)
                meta.update({"doc_kind": "text"})
                current = Document(page_content=line, metadata=meta)

    if current:
        docs.append(current)

    return docs


def load_txt_or_md(path: Path) -> List[Document]:
    base_meta = common_metadata(path)

    encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]

    text = None
    for enc in encodings:
        try:
            text = path.read_text(encoding=enc)
            break
        except UnicodeDecodeError:
            continue

    if text is None:
        text = path.read_text(errors="ignore")

    # Se parecer WhatsApp, parseia por mensagem.
    whatsapp_docs = parse_whatsapp_text(text, base_meta)

    if len(whatsapp_docs) >= 3:
        return whatsapp_docs

    return [
        Document(
            page_content=text,
            metadata={**base_meta, "doc_kind": "text"}
        )
    ]


def load_pdf(path: Path) -> List[Document]:
    base_meta = common_metadata(path)
    
    try:
        loader = PyPDFLoader(str(path))
        docs = loader.load()
    except pypdf_errors.FileNotDecryptedError:
        error_message = (
            "[ERRO DE LEITURA] O arquivo PDF está protegido por senha (criptografado) "
            "e não pôde ser lido. Por favor, forneça uma versão descriptografada."
        )
        print(f"AVISO: Arquivo PDF com senha ignorado: {path.name}")
        return [
            Document(
                page_content=error_message,
                metadata={**base_meta, "doc_kind": "pdf_encrypted"}
            )
        ]

    output = []
    for doc in docs:
        meta = dict(base_meta)
        meta.update(doc.metadata or {})
        meta["doc_kind"] = "pdf_page"
        output.append(Document(page_content=doc.page_content, metadata=meta))

    return output


def load_docx(path: Path) -> List[Document]:
    base_meta = common_metadata(path)
    text = docx2txt.process(str(path))

    return [
        Document(
            page_content=text,
            metadata={**base_meta, "doc_kind": "docx"}
        )
    ]


def load_csv(path: Path) -> List[Document]:
    base_meta = common_metadata(path)
    docs = []

    try:
        df = pd.read_csv(path)
    except Exception:
        df = pd.read_csv(path, sep=";", encoding="latin-1")

    for idx, row in df.iterrows():
        content = "\n".join([f"{col}: {row[col]}" for col in df.columns])
        meta = dict(base_meta)
        meta.update({
            "doc_kind": "csv_row",
            "row": int(idx) + 1
        })
        docs.append(Document(page_content=content, metadata=meta))

    return docs


def load_excel(path: Path) -> List[Document]:
    base_meta = common_metadata(path)
    docs = []

    xls = pd.ExcelFile(path)

    for sheet_name in xls.sheet_names:
        df = pd.read_excel(path, sheet_name=sheet_name)

        for idx, row in df.iterrows():
            content = f"Aba: {sheet_name}\n"
            content += "\n".join([f"{col}: {row[col]}" for col in df.columns])

            meta = dict(base_meta)
            meta.update({
                "doc_kind": "excel_row",
                "sheet": sheet_name,
                "row": int(idx) + 1
            })

            docs.append(Document(page_content=content, metadata=meta))

    return docs


def load_html(path: Path) -> List[Document]:
    base_meta = common_metadata(path)
    html = path.read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text(separator="\n")

    return [
        Document(
            page_content=text,
            metadata={**base_meta, "doc_kind": "html"}
        )
    ]


def load_image(path: Path) -> List[Document]:
    base_meta = common_metadata(path)

    try:
        image = Image.open(path)
        text = pytesseract.image_to_string(image, lang="por")
    except Exception as e:
        text = f"[ERRO OCR] Não foi possível extrair texto da imagem: {e}"

    return [
        Document(
            page_content=text,
            metadata={**base_meta, "doc_kind": "image_ocr"}
        )
    ]


def load_file(path: Path) -> List[Document]:
    suffix = path.suffix.lower()

    if suffix in [".txt", ".md"]:
        return load_txt_or_md(path)

    if suffix == ".pdf":
        return load_pdf(path)

    if suffix == ".docx":
        return load_docx(path)

    if suffix == ".csv":
        return load_csv(path)

    if suffix in [".xlsx", ".xls"]:
        return load_excel(path)

    if suffix in [".html", ".htm"]:
        return load_html(path)

    if suffix in [".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"]:
        return load_image(path)

    return []


def split_documents(docs: List[Document]) -> List[Document]:
    """
    Configuração pensada para documentos jurídicos e WhatsApp.

    WhatsApp já vem por mensagem, então podemos agrupar com split menor.
    PDFs e DOCX usam chunks maiores.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=500,
        separators=[
            "\n\n",
            "\n",
            ". ",
            "; ",
            ", ",
            " ",
            ""
        ]
    )

    return splitter.split_documents(docs)


def should_process(path: Path, manifest: Dict[str, Any], force: bool = False) -> bool:
    if force:
        return True

    rel = path.relative_to(BASE_DIR).as_posix()
    current_hash = file_hash(path)

    old = manifest.get(rel)

    if not old:
        return True

    return old.get("sha256") != current_hash


def discover_files() -> List[Path]:
    files = []

    for path in DOCUMENTS_DIR.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(path)

    return files


def ingest(force: bool = False):
    if not DOCUMENTS_DIR.exists():
        print(f"Pasta de documentos não encontrada: {DOCUMENTS_DIR}")
        return

    DB_DIR.mkdir(exist_ok=True)
    manifest = load_manifest()
    all_files = discover_files()

    if not all_files:
        print("Nenhum arquivo suportado encontrado.")
        return

    files_to_process = [
        p for p in all_files
        if should_process(p, manifest, force=force)
    ]

    print(f"Arquivos encontrados: {len(all_files)}")
    print(f"Arquivos a processar: {len(files_to_process)}")

    if not files_to_process:
        print("Nada novo para indexar.")
        return

    embeddings = get_embeddings()
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(DB_DIR),
        embedding_function=embeddings
    )

    total_chunks = 0

    for path in tqdm(files_to_process, desc="Indexando arquivos"):
        rel = path.relative_to(BASE_DIR).as_posix()

        try:
            docs = load_file(path)
            chunks = split_documents(docs)

            h = file_hash(path)
            ids = [
                hashlib.sha256(f"{rel}:{h}:{i}".encode("utf-8")).hexdigest()
                for i in range(len(chunks))
            ]

            if chunks:
                vectorstore.add_documents(chunks, ids=ids)
                total_chunks += len(chunks)

            manifest[rel] = {
                "sha256": h,
                "chunks": len(chunks),
                "status": "indexed"
            }

        except Exception as e:
            manifest[rel] = {
                "sha256": file_hash(path),
                "chunks": 0,
                "status": "error",
                "error": str(e)
            }
            print(f"Erro ao processar {rel}: {e}")

    save_manifest(manifest)

    print(f"Indexação concluída. Chunks adicionados: {total_chunks}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reindexa todos os arquivos, mesmo sem alteração."
    )

    args = parser.parse_args()
    ingest(force=args.force)
