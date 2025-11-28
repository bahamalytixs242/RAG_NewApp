import streamlit as st
from langchain.llms import OpenAI
from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.chains import RetrievalQA

# ---------- Session state ----------
if "answers" not in st.session_state:
    st.session_state.answers = []

# ---------- Page layout ----------
st.set_page_config(page_title="🦜🔗 Ask the Doc App")
st.title("🦜🔗 Ask the Doc App")

uploaded_file = st.file_uploader("Upload an article", type="txt")
query_text = st.text_input(
    "Enter your question:",
    placeholder="Please provide a short summary.",
    disabled=not uploaded_file,
)

# ---------- Helper functions ----------
def build_qa_chain(file_bytes: bytes, api_key: str, query: str) -> str:
    # 1️⃣ Decode once
    raw_text = file_bytes.decode()

    # 2️⃣ Chunk
    splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    docs = splitter.create_documents([raw_text])

    # 3️⃣ Vectorstore (cached)
    @st.cache_resource(show_spinner=False)
    def _make_store(docs, key):
        emb = OpenAIEmbeddings(openai_api_key=key)
        return Chroma.from_documents(docs, emb)

    store = _make_store(tuple(docs), api_key)   # tuple makes it hashable
    retriever = store.as_retriever()

    # 4️⃣ QA chain
    qa = RetrievalQA.from_chain_type(
        llm=OpenAI(openai_api_key=api_key),
        chain_type="stuff",
        retriever=retriever,
    )
    return qa.run(query)


# ---------- Form ----------
with st.form("qa_form", clear_on_submit=True):
    api_key = st.text_input("OpenAI API Key", type="password",
                            disabled=not (uploaded_file and query_text))
    submit = st.form_submit_button(
        "Submit",
        disabled=not (uploaded_file and query_text and api_key.startswith("sk-")),
    )

    if submit:
        with st.spinner("Calculating…"):
            # Read bytes once, then pass them downstream
            file_bytes = uploaded_file.getvalue()
            answer = build_qa_chain(file_bytes, api_key, query_text)
            st.session_state.answers.append(answer)

# ---------- Show results ----------
if st.session_state.answers:
    for i, ans in enumerate(st.session_state.answers, 1):
        st.info(f"**Answer {i}:**\n{ans}")
