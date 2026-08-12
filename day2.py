import os
import re
import streamlit as st
import chromadb

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from PyPDF2 import PdfReader


# ============================================================
# STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Career Guidance Chatbot",
    page_icon="🎓",
    layout="wide"
)


# ============================================================
# PAGE TITLE
# ============================================================

st.title("🎓 Career Guidance Chatbot")

st.write(
    """
    Upload your resume or career-related PDF and ask questions
    about your skills, projects, education, career options,
    skill gaps, and learning roadmap.
    """
)


# ============================================================
# GROQ API KEY
# ============================================================
#
# IMPORTANT:
# Do NOT put your real API key directly in this file.
#
# Set it in the terminal before running Streamlit:
#
# PowerShell:
# $env:GROQ_API_KEY="YOUR_NEW_API_KEY"
#
# ============================================================

GROQ_API_KEY = os.getenv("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")


def get_llm():
    """
    Create the Groq LLM only when it is actually needed.
    This prevents an API-key problem from making the
    entire Streamlit page blank.
    """

    if not GROQ_API_KEY:
        return None

    try:
        llm = ChatGroq(
            api_key=GROQ_API_KEY,
            temperature=0,
            model_name="llama-3.1-8b-instant"
        )

        return llm

    except Exception as e:
        st.error(f"❌ Could not initialize Groq AI: {e}")
        return None


# ============================================================
# PDF UPLOADER
# ============================================================

uploaded_file = st.file_uploader(
    "📄 Upload your Resume / Career Document",
    type=["pdf"]
)


# ============================================================
# PDF TEXT EXTRACTION
# ============================================================

def extract_pdf_text(uploaded_file):

    try:

        reader = PdfReader(uploaded_file)

        text = ""

        for page in reader.pages:

            page_text = page.extract_text()

            if page_text:
                text += page_text + "\n"

        return text

    except Exception as e:

        st.error(f"❌ Error reading PDF: {e}")

        return ""


# ============================================================
# TEXT SPLITTING
# ============================================================

def split_document(text):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = text_splitter.split_text(text)

    return chunks


# ============================================================
# KEYWORD SEARCH
# ============================================================

def keyword_search(query, documents, top_k=5):

    query_words = re.findall(
        r"\b[a-zA-Z0-9]+\b",
        query.lower()
    )

    stop_words = {
        "the",
        "is",
        "am",
        "are",
        "a",
        "an",
        "and",
        "or",
        "to",
        "of",
        "in",
        "on",
        "for",
        "with",
        "what",
        "how",
        "can",
        "i",
        "my",
        "me",
        "should",
        "do",
        "does",
        "about",
        "tell",
        "please"
    }

    query_words = [
        word
        for word in query_words
        if word not in stop_words
    ]

    scored_documents = []

    for document in documents:

        document_lower = document.lower()

        score = 0

        for word in query_words:

            if word in document_lower:
                score += 1

        if score > 0:

            scored_documents.append(
                (score, document)
            )

    scored_documents.sort(
        key=lambda x: x[0],
        reverse=True
    )

    return [
        document
        for score, document
        in scored_documents[:top_k]
    ]


# ============================================================
# VECTOR SEARCH
# ============================================================

def vector_search(collection, query, top_k=5):

    try:

        results = collection.query(
            query_texts=[query],
            n_results=top_k
        )

        documents = results.get(
            "documents",
            [[]]
        )[0]

        return documents

    except Exception as e:

        # Vector search can fail if Chroma's embedding
        # dependencies are not available.
        # We will fall back to keyword search.

        return []


# ============================================================
# HYBRID SEARCH
# ============================================================

def hybrid_search(
    collection,
    query,
    documents,
    top_k=5
):

    # --------------------------------------------------------
    # Vector Search
    # --------------------------------------------------------

    vector_docs = vector_search(
        collection,
        query,
        top_k
    )


    # --------------------------------------------------------
    # Keyword Search
    # --------------------------------------------------------

    keyword_docs = keyword_search(
        query,
        documents,
        top_k
    )


    # --------------------------------------------------------
    # Combine Results
    # --------------------------------------------------------

    hybrid_docs = []

    for document in vector_docs:

        if document not in hybrid_docs:

            hybrid_docs.append(document)


    for document in keyword_docs:

        if document not in hybrid_docs:

            hybrid_docs.append(document)


    return hybrid_docs[:top_k]


# ============================================================
# RERANKING PROMPT
# ============================================================

rerank_prompt = PromptTemplate.from_template(
    """
You are a document reranking system for a career
guidance chatbot.

User Question:

{query}

Retrieved Documents:

{documents}

Your task is to rank the documents from MOST relevant
to LEAST relevant for answering the user's question.

Return ONLY the document numbers separated by commas.

Example:

2, 1, 3
"""
)


# ============================================================
# RERANK DOCUMENTS
# ============================================================

def rerank_documents(query, documents):

    if not documents:

        return []


    # --------------------------------------------------------
    # Get LLM
    # --------------------------------------------------------

    llm = get_llm()


    # If Groq is not configured,
    # return the documents without reranking.

    if llm is None:

        return documents


    # --------------------------------------------------------
    # Number Documents
    # --------------------------------------------------------

    numbered_documents = ""

    for i, document in enumerate(documents):

        numbered_documents += (
            f"\nDocument {i + 1}:\n"
            f"{document}\n"
        )


    try:

        # ----------------------------------------------------
        # Create Chain
        # ----------------------------------------------------

        rerank_chain = rerank_prompt | llm


        # ----------------------------------------------------
        # Ask LLM to Rank
        # ----------------------------------------------------

        result = rerank_chain.invoke(
            {
                "query": query,
                "documents": numbered_documents
            }
        )


        ranking = result.content.strip()


        # ----------------------------------------------------
        # Extract Numbers
        # ----------------------------------------------------

        numbers = re.findall(
            r"\d+",
            ranking
        )


        reranked_documents = []


        for number in numbers:

            index = int(number) - 1

            if 0 <= index < len(documents):

                document = documents[index]

                if document not in reranked_documents:

                    reranked_documents.append(document)


        # ----------------------------------------------------
        # If Ranking Failed
        # ----------------------------------------------------

        if not reranked_documents:

            return documents


        return reranked_documents


    except Exception:

        return documents


# ============================================================
# FINAL ANSWER PROMPT
# ============================================================

final_prompt = PromptTemplate.from_template(
    """
You are an intelligent Career Guidance AI assistant.

You help users understand their career profile,
skills, education, projects, experience and career
opportunities.

Use the uploaded document as the primary source.

Rules:

1. Answer questions using the provided document context.

2. Do not invent skills, education, projects,
certifications, experience or achievements.

3. If the answer is available in the document,
answer directly.

4. If the document does not contain enough information,
clearly say that the uploaded document does not
contain enough information.

5. For career advice questions, you may provide
general career guidance based on the user's profile.

6. Clearly distinguish between information found
in the document and general career advice.

7. Give practical and actionable suggestions.

8. Keep the answer clear and easy to understand.

Uploaded Document Context:

{context}

User Question:

{query}

Now provide the best possible career guidance answer.
"""
)


# ============================================================
# GENERATE ANSWER
# ============================================================

def generate_answer(query, documents):

    if not documents:

        return (
            "I could not find relevant information "
            "in the uploaded document."
        )


    # --------------------------------------------------------
    # Get Groq LLM
    # --------------------------------------------------------

    llm = get_llm()


    if llm is None:

        return (
            "⚠️ Groq AI is not configured.\n\n"
            "Please set the GROQ_API_KEY environment "
            "variable and restart the application."
        )


    # --------------------------------------------------------
    # Prepare Context
    # --------------------------------------------------------

    context = "\n\n".join(documents)


    try:

        # ----------------------------------------------------
        # Create RAG Chain
        # ----------------------------------------------------

        rag_chain = final_prompt | llm


        # ----------------------------------------------------
        # Generate Response
        # ----------------------------------------------------

        response = rag_chain.invoke(
            {
                "context": context,
                "query": query
            }
        )


        return response.content


    except Exception as e:

        return (
            "❌ Error while generating the AI response.\n\n"
            f"Error: {e}"
        )


# ============================================================
# PROCESS UPLOADED PDF
# ============================================================

if uploaded_file is not None:

    current_file = uploaded_file.name


    # --------------------------------------------------------
    # Process only if a new file is uploaded
    # --------------------------------------------------------

    if (
        "file_name" not in st.session_state
        or st.session_state.file_name != current_file
    ):

        with st.spinner(
            "📖 Reading your document..."
        ):

            # ------------------------------------------------
            # Extract Text
            # ------------------------------------------------

            document_text = extract_pdf_text(
                uploaded_file
            )


            if not document_text.strip():

                st.error(
                    "❌ Could not extract text from this PDF."
                )

                st.stop()


            # ------------------------------------------------
            # Split Text
            # ------------------------------------------------

            chunks = split_document(
                document_text
            )


            # ------------------------------------------------
            # Create ChromaDB Client
            # ------------------------------------------------

            try:

                client = chromadb.Client()

                collection_name = (
                    "career_guidance_"
                    + str(abs(hash(current_file)))
                )

                collection = client.get_or_create_collection(
                    name=collection_name
                )


                # --------------------------------------------
                # Add Chunks
                # --------------------------------------------

                ids = [
                    f"chunk_{i}"
                    for i in range(len(chunks))
                ]


                if collection.count() == 0:

                    collection.add(
                        documents=chunks,
                        ids=ids
                    )


            except Exception as e:

                st.warning(
                    "⚠️ ChromaDB vector search could not "
                    "be initialized. Keyword search will "
                    "still be available."
                )

                collection = None


            # ------------------------------------------------
            # Store in Session State
            # ------------------------------------------------

            st.session_state.file_name = current_file

            st.session_state.document_text = (
                document_text
            )

            st.session_state.chunks = chunks

            st.session_state.collection = collection

            st.session_state.messages = []


        # ----------------------------------------------------
        # Success Messages
        # ----------------------------------------------------

        st.success(
            f"✅ Successfully processed: {current_file}"
        )

        st.info(
            f"📑 Document divided into "
            f"{len(chunks)} chunks."
        )


# ============================================================
# DOCUMENT INFORMATION
# ============================================================

if "document_text" in st.session_state:

    with st.expander(
        "📄 View Document Information"
    ):

        st.write(
            f"**File:** "
            f"{st.session_state.file_name}"
        )

        st.write(
            f"**Characters:** "
            f"{len(st.session_state.document_text)}"
        )

        st.write(
            f"**Text Chunks:** "
            f"{len(st.session_state.chunks)}"
        )


# ============================================================
# SEPARATOR
# ============================================================

st.markdown("---")


# ============================================================
# CHAT SECTION
# ============================================================

st.header("💬 Ask Your Career Question")


# ============================================================
# INITIALIZE CHAT HISTORY
# ============================================================

if "messages" not in st.session_state:

    st.session_state.messages = []


# ============================================================
# DISPLAY PREVIOUS MESSAGES
# ============================================================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.write(
            message["content"]
        )


# ============================================================
# CHAT INPUT
# ============================================================

query = st.chat_input(
    "Ask something about your career..."
)


# ============================================================
# PROCESS USER QUESTION
# ============================================================

if query:

    # --------------------------------------------------------
    # Check Document
    # --------------------------------------------------------

    if "collection" not in st.session_state:

        st.warning(
            "⚠️ Please upload a PDF first."
        )

        st.stop()


    # --------------------------------------------------------
    # Display User Question
    # --------------------------------------------------------

    with st.chat_message("user"):

        st.write(query)


    st.session_state.messages.append(
        {
            "role": "user",
            "content": query
        }
    )


    # --------------------------------------------------------
    # Hybrid Search
    # --------------------------------------------------------

    with st.spinner(
        "🔍 Searching your document..."
    ):

        collection = st.session_state.collection

        if collection is not None:

            hybrid_docs = hybrid_search(
                collection,
                query,
                st.session_state.chunks,
                top_k=5
            )

        else:

            hybrid_docs = keyword_search(
                query,
                st.session_state.chunks,
                top_k=5
            )


    # --------------------------------------------------------
    # Check Search Results
    # --------------------------------------------------------

    if not hybrid_docs:

        answer = (
            "I could not find relevant information "
            "in the uploaded document for this question."
        )

        with st.chat_message("assistant"):

            st.write(answer)


        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )

        st.stop()


    # --------------------------------------------------------
    # Reranking
    # --------------------------------------------------------

    with st.spinner(
        "🧠 Finding the most relevant information..."
    ):

        reranked_docs = rerank_documents(
            query,
            hybrid_docs
        )


    # --------------------------------------------------------
    # Select Top Documents
    # --------------------------------------------------------

    final_documents = reranked_docs[:5]


    # --------------------------------------------------------
    # Generate Final Answer
    # --------------------------------------------------------

    with st.spinner(
        "💡 Generating career guidance..."
    ):

        answer = generate_answer(
            query,
            final_documents
        )


    # --------------------------------------------------------
    # Display Answer
    # --------------------------------------------------------

    with st.chat_message("assistant"):

        st.write(answer)


    # --------------------------------------------------------
    # Save Answer
    # --------------------------------------------------------

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )


    # --------------------------------------------------------
    # Display Retrieved Sources
    # --------------------------------------------------------

    with st.expander(
        "🔎 View Retrieved Information"
    ):

        for i, document in enumerate(
            final_documents,
            start=1
        ):

            st.markdown(
                f"### Source {i}"
            )

            st.write(document)

            st.markdown("---")