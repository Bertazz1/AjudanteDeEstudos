import streamlit as st
import os
from dotenv import load_dotenv 

load_dotenv()

from backend import process_pdf_and_get_qa_chain

st.set_page_config(page_title="StudyBuddy", page_icon="📚")
st.title("StudyBuddy : Seu Ajudante de Estudos")

with st.sidebar:
    st.header("Upload do Material")
    st.write("Carregue seu PDF (artigo, capítulo de livro, etc.)")
    uploaded_file = st.file_uploader("Escolha um arquivo PDF", type=["pdf"])
    
    if not os.getenv("GROQ_API_KEY"):
         st.error("⚠️ Erro: Chave da GROQ não encontrada. Verifique o arquivo .env")
         st.stop() 

if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None

if uploaded_file is not None and st.session_state.qa_chain is None:
    with st.spinner("Processando o PDF... (Isso pode levar alguns segundos)"):
        try:
            st.session_state.qa_chain = process_pdf_and_get_qa_chain(uploaded_file)
            st.success("PDF processado! Agora você pode fazer perguntas à direita ->")
        except Exception as e:
            st.error(f"Ocorreu um erro ao processar o PDF: {e}")


st.subheader("Tire suas dúvidas sobre o documento")

if st.session_state.qa_chain is None:
    st.info("👈 Por favor, faça o upload de um PDF na barra lateral para começar.")
else:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Pergunte algo sobre o texto..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Pensando..."):
                try:
                    response = st.session_state.qa_chain.invoke({"query": prompt})
                    answer = response["result"]
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                except Exception as e:
                    st.error(f"Erro ao gerar resposta: {e}")

if st.sidebar.button("Limpar Conversa e Arquivo"):
    st.session_state.qa_chain = None
    st.session_state.messages = []
    st.rerun()