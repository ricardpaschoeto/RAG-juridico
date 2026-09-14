import os
from datetime import datetime
from pathlib import Path

import streamlit as st

from rag_core import (
    answer_question,
    evidence_only,
    load_global_context,
    BASE_DIR
)


EXPORTS_DIR = BASE_DIR / "exports"
EXPORTS_DIR.mkdir(exist_ok=True)


st.set_page_config(
    page_title="RAG Jurídico - Anulação de Contrato",
    page_icon="⚖️",
    layout="wide"
)


st.title("⚖️ RAG Jurídico Local")
st.subheader("Busca de evidências em documentos, WhatsApp e arquivos do processo")


with st.sidebar:
    st.header("Configurações")

    mode = st.radio(
        "Modo",
        [
            "Gerar resposta com LLM",
            "Buscar apenas evidências"
        ]
    )

    k = st.slider(
        "Quantidade de evidências recuperadas",
        min_value=3,
        max_value=30,
        value=10,
        step=1
    )

    model = st.selectbox(
        "Modelo LLM",
        [
            "gpt-4o-mini",
            "gpt-4o",
            "gpt-4.1-mini",
            "gpt-4.1"
        ],
        index=0
    )

    temperature = st.slider(
        "Temperatura",
        min_value=0.0,
        max_value=1.0,
        value=0.1,
        step=0.05
    )

    answer_style = st.selectbox(
        "Tipo/formato de resposta",
        [
            "resposta_juridica_com_evidencias",
            "linha_do_tempo",
            "contradicoes",
            "provas_de_concordancia",
            "provas_de_pagamento",
            "provas_de_ciencia_previa",
            "resumo_para_advogado",
            "quadro_comparativo"
        ],
        index=0
    )

    st.divider()

    if st.button("Ver contexto fixo carregado"):
        st.session_state["show_context"] = True


if st.session_state.get("show_context"):
    with st.expander("Contexto fixo do arquivo Word", expanded=True):
        st.text(load_global_context())


st.markdown("""
Digite uma pergunta dos advogados ou uma questão de busca, por exemplo:

- A parte autora demonstrou ciência das condições do contrato?
- Existem mensagens mostrando concordância com o preço?
- Há contradição entre a petição inicial e as mensagens de WhatsApp?
- Monte uma linha do tempo dos fatos relacionados ao pagamento.
- Quais evidências mostram que a negociação foi livre e consciente?
""")


question = st.text_area(
    "Pergunta",
    height=140,
    placeholder="Digite aqui a pergunta..."
)


col1, col2 = st.columns([1, 1])

with col1:
    run = st.button("Executar busca", type="primary")

with col2:
    clear = st.button("Limpar")

if clear:
    st.session_state.clear()
    st.rerun()


if run:
    if not question.strip():
        st.warning("Digite uma pergunta.")
    else:
        with st.spinner("Buscando evidências e preparando resposta..."):
            try:
                if mode == "Gerar resposta com LLM":
                    result = answer_question(
                        question=question,
                        k=k,
                        model=model,
                        temperature=temperature,
                        answer_style=answer_style
                    )
                else:
                    result = evidence_only(
                        question=question,
                        k=k
                    )

                st.session_state["last_result"] = result
                st.session_state["last_question"] = question

            except Exception as e:
                st.error(f"Erro ao executar: {e}")


if "last_result" in st.session_state:
    result = st.session_state["last_result"]

    st.divider()
    st.header("Resposta")

    st.markdown(result["answer"])

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    export_text = f"""# Pergunta

{st.session_state.get("last_question", "")}

# Resposta

{result["answer"]}
"""

    file_name = f"resposta_{timestamp}.md"
    file_path = EXPORTS_DIR / file_name
    file_path.write_text(export_text, encoding="utf-8")

    st.download_button(
        label="Baixar resposta em Markdown",
        data=export_text,
        file_name=file_name,
        mime="text/markdown"
    )

    st.divider()
    st.header("Evidências recuperadas")

    docs = result.get("docs", [])

    for idx, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "N/A")
        file_name = doc.metadata.get("file_name", "N/A")
        file_type = doc.metadata.get("file_type", "N/A")
        sha256 = doc.metadata.get("sha256", "N/A")

        title = f"Evidência {idx} - {file_name}"

        with st.expander(title):
            st.write("**Fonte:**", source)
            st.write("**Tipo:**", file_type)
            st.write("**SHA-256:**", sha256)

            if doc.metadata.get("page") is not None:
                st.write("**Página:**", doc.metadata.get("page"))

            if doc.metadata.get("whatsapp_date"):
                st.write("**Data WhatsApp:**", doc.metadata.get("whatsapp_date"))

            if doc.metadata.get("whatsapp_time"):
                st.write("**Hora WhatsApp:**", doc.metadata.get("whatsapp_time"))

            if doc.metadata.get("whatsapp_sender"):
                st.write("**Remetente WhatsApp:**", doc.metadata.get("whatsapp_sender"))

            st.text_area(
                label="Trecho",
                value=doc.page_content,
                height=180,
                key=f"doc_{idx}"
            )
