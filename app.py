
import streamlit as st
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEndpointEmbeddings, ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage
import os
from dotenv import load_dotenv
HUGGINGFACE_TOKEN = os.getenv("HUGGINGFACE_TOKEN")
os.environ["HUGGINGFACEHUB_API_TOKEN"] = HUGGINGFACE_TOKEN
load_dotenv()

from urllib.parse import urlparse, parse_qs
import re

def extract_video_id(url_or_id: str) -> str:
    # Parse the URL
    try:
        parsed_url = urlparse(url_or_id)
        if parsed_url.hostname in ["www.youtube.com", "youtube.com"]:
            query = parse_qs(parsed_url.query)
            if "v" in query:
                return query["v"][0]
        elif parsed_url.hostname in ["youtu.be"]:
            return parsed_url.path.lstrip("/")
        elif "embed" in parsed_url.path:
            return parsed_url.path.split("/")[-1]
    except Exception:
        pass

    return None


# Initialize HuggingFace embeddings and model
embeddings = HuggingFaceEndpointEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")
llm = HuggingFaceEndpoint(repo_id = "deepseek-ai/DeepSeek-R1-0528",
                          huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN"),
                          temperature=0.2)
chat_model = ChatHuggingFace(llm = llm)

st.title("🎥 YouTube Transcript Q&A with HuggingFace + LangChain")

video_url = st.text_input("Enter YouTube Video url")

video_id = extract_video_id(video_url)

if video_id:
    try:
        transcript_data = YouTubeTranscriptApi.get_transcript(video_id, languages=["en"])
        transcript = " ".join(chunk["text"] for chunk in transcript_data)
        st.success("Transcript fetched successfully.")
        st.text_area("Transcript Preview", transcript, height=300)

        # Split transcript
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_text(transcript)

        # Build FAISS vector store
        vectorstore = FAISS.from_texts(chunks, embedding=embeddings)
        retriever = vectorstore.as_retriever()

        query = st.text_input("Ask a question about the video:")
        if query:
            docs = retriever.get_relevant_documents(query)
            context = "\n\n".join([doc.page_content for doc in docs[:3]])
            prompt = PromptTemplate(
                        template="""
                        You are a helpful assistant.
                        Answer ONLY from the provided transcript context.
                        If the context is insufficient, just say you don't know.
                        IMPORTANT: Provide your answer directly without any thinking process or reasoning tags. Do not use <think> tags or similar markup. Do not include question in answer.
                        {context}
                        Question: {question}
                        """,
                        input_variables = ['context', 'question']
                    )
            final_prompt = prompt.invoke({"context": context, "question": query})
            with st.spinner("💬 Thinking... Generating your answer..."):
                result = chat_model.invoke([HumanMessage(content=final_prompt.text)])
            st.markdown("### 💬 Answer:")
            st.write(result.content)

    except TranscriptsDisabled:
        st.error("No captions available for this video.")
    except Exception as e:
        st.error(f"Error: {e}")
