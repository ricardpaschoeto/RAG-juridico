import os
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional

import docx2txt
from dotenv import load_dotenv

# ATUALIZADO: Importação corrigida para o novo local
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma


load_dotenv()


BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR / "documentos"
CONTEXT_DIR = BASE_DIR / "contexto"
DB_DIR = BASE_DIR / "db"

CONTEXT_FILE = CONTEXT_DIR / "contexto_llm.docx"

EMBEDDINGS_MODEL = "intfloat/multilingual-e5-base"
COLLECTION_NAME = "caso_juridico"


def get_embeddings():
    """
    Modelo multilíngue bom para português.
    Roda localmente.
    """
    return HuggingFaceEmbeddings(
        model_name=EMBEDDINGS_MODEL,
        encode_kwargs={"normalize_embeddings": True}
    )


def get_vectorstore():
    embeddings = get_embeddings()
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(DB_DIR),
        embedding_function=embeddings
    )


def load_global_context() -> str:
    """
    Lê o arquivo Word com:
    - contexto do caso;
    - orientações dos advogados;
    - formatos de resposta;
    - teses defensivas;
    - cuidados de linguagem.
    Esse contexto será usado em todas as perguntas.
    """
    if not CONTEXT_FILE.exists():
        return (
            "Nenhum arquivo de contexto foi encontrado. "
            "Responder de forma técnica, cautelosa, sempre citando evidências."
        )

    try:
        text = docx2txt.process(str(CONTEXT_FILE))
        text = text.strip()
        if not text:
            return (
                "O arquivo de contexto existe, mas está vazio. "
                "Responder de forma técnica, cautelosa, sempre citando evidências."
            )
        return text
    except Exception as e:
        return f"Erro ao ler o arquivo de contexto: {e}"


def format_docs_for_prompt(docs: List[Document]) -> str:
    """
    Prepara os trechos recuperados para entrada do LLM.
    """
    formatted = []

    for idx, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "N/A")
        file_name = doc.metadata.get("file_name", "N/A")
        file_type = doc.metadata.get("file_type", "N/A")
        page = doc.metadata.get("page", None)
        row = doc.metadata.get("row", None)
        whatsapp_date = doc.metadata.get("whatsapp_date", None)
        whatsapp_time = doc.metadata.get("whatsapp_time", None)
        whatsapp_sender = doc.metadata.get("whatsapp_sender", None)

        meta_lines = [
            f"Evidência {idx}",
            f"Fonte: {source}",
            f"Arquivo: {file_name}",
            f"Tipo: {file_type}",
        ]

        if page is not None:
            meta_lines.append(f"Página: {page}")

        if row is not None:
            meta_lines.append(f"Linha/registro: {row}")

        if whatsapp_date:
            meta_lines.append(f"Data WhatsApp: {whatsapp_date}")

        if whatsapp_time:
            meta_lines.append(f"Hora WhatsApp: {whatsapp_time}")

        if whatsapp_sender:
            meta_lines.append(f"Remetente WhatsApp: {whatsapp_sender}")

        meta = "\n".join(meta_lines)

        formatted.append(
            f"{meta}\n"
            f"Trecho:\n"
            f"\"\"\"\n{doc.page_content}\n\"\"\""
        )

    return "\n\n---\n\n".join(formatted)


def build_legal_prompt(
    question: str,
    docs: List[Document],
    global_context: str,
    answer_style: str = "resposta_juridica_com_evidencias"
) -> str:
    evidence_text = format_docs_for_prompt(docs)

    prompt = f"""
Você é um assistente de análise documental para apoio à defesa em um processo judicial envolvendo pedido de anulação de contrato de compra e venda.

IMPORTANTE:
- Você não substitui advogado.
- Não invente fatos.
- Não afirme que algo está provado se os documentos apenas sugerem.
- Sempre diferencie: fato documental, inferência possível e ponto que depende de validação jurídica.
- Sempre cite as evidências recuperadas.
- Se não houver evidência suficiente, diga claramente.
- Dê preferência a trechos literais.
- Preserve datas, horários, remetentes, arquivos de origem e páginas quando disponíveis.
- Considere que as evidências serão revisadas por advogados.

CONTEXTO FIXO DO CASO E INSTRUÇÕES DOS ADVOGADOS:
\"\"\"
{global_context}
\"\"\"

TIPO/FORMATO DE RESPOSTA SOLICITADO:
{answer_style}

PERGUNTA DOS ADVOGADOS OU DO USUÁRIO:
\"\"\"
{question}
\"\"\"

EVIDÊNCIAS RECUPERADAS DO ACERVO:
\"\"\"
{evidence_text}
\"\"\"

Elabore a resposta no seguinte formato:

# Resposta à pergunta

## 1. Síntese objetiva
Responda de forma direta e cautelosa.

## 2. Evidências localizadas
Liste as evidências em tabela com:
- Nº
- Fonte/arquivo
- Data/hora, se houver
- Remetente, se houver
- Trecho literal relevante
- Relevância para a defesa

## 3. Análise
Explique como as evidências podem ajudar a responder à pergunta.
Separe fatos documentais de inferências.

## 4. Pontos de atenção para os advogados
Liste riscos, lacunas, necessidade de confirmação, eventual necessidade de ata notarial, perícia ou conferência do documento original.

## 5. Sugestão de uso na defesa
Sugira, com cautela, como os advogados poderiam avaliar o uso dessas evidências.

## 6. Evidências insuficientes ou ausentes
Informe se a busca não encontrou documentos suficientes para alguma parte da resposta.
"""
    return prompt


def retrieve_evidence(
    question: str,
    k: int = 10,
    fetch_k: int = 40
) -> List[Document]:
    """
    Recupera evidências relevantes.
    Usa MMR para reduzir repetição e trazer variedade.
    """
    vectorstore = get_vectorstore()

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k,
            "fetch_k": fetch_k,
            "lambda_mult": 0.65
        }
    )

    docs = retriever.invoke(question)
    return docs


def answer_question(
    question: str,
    k: int = 10,
    model: str = "gpt-4o-mini",
    temperature: float = 0.1,
    answer_style: str = "resposta_juridica_com_evidencias"
) -> Dict[str, Any]:
    """
    Busca evidências e gera resposta final com LLM.
    """
    global_context = load_global_context()
    docs = retrieve_evidence(question=question, k=k)

    if not docs:
        return {
            "answer": "Nenhuma evidência relevante foi encontrada na base indexada.",
            "docs": []
        }

    prompt = build_legal_prompt(
        question=question,
        docs=docs,
        global_context=global_context,
        answer_style=answer_style
    )

    llm = ChatOpenAI(
        model=model,
        temperature=temperature
    )

    response = llm.invoke(prompt)

    return {
        "answer": response.content,
        "docs": docs
    }


def evidence_only(question: str, k: int = 10) -> Dict[str, Any]:
    """
    Apenas busca e retorna trechos, sem chamar LLM.
    Útil para auditoria e conferência.
    """
    docs = retrieve_evidence(question=question, k=k)

    return {
        "answer": format_docs_for_prompt(docs),
        "docs": docs
    }


def calculate_file_hash(file_path: Path) -> str:
    """
    Calcula SHA-256 do arquivo.
    Útil para cadeia de custódia/integridade.
    """
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(block)

    return sha256.hexdigest()
