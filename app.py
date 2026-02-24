
import os
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
import streamlit as st

GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def extract_video_id(url):
    if "v=" in url:
        return url.split("v=")[1].split("&")[0]
    return url

def format_docs(retreived_docs):
    return "\n".join([doc.page_content for doc in retreived_docs])

def answer_question(video_url, question):
    try:
        video_id = extract_video_id(video_url)
        api = YouTubeTranscriptApi()
        fetched_transcript = api.fetch(video_id, languages=["en"])
        transcript = " ".join(chunk.text for chunk in fetched_transcript)
    except Exception as e:
        return f"Transcript fetch failed: {str(e)}"

    try:
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.create_documents([transcript])
        vectorstore = FAISS.from_documents(chunks, embeddings_model)
        retreiver = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})

        prompt = PromptTemplate(
            template = """youre an helpful assistant
answer only from the provided transcript context ONLY
if the answer isnt present in the context just say : I dont know

{context}
Question: {question}""",
            input_variables = ["context", "question"]
        )

        parallel_chain = RunnableParallel({
            "context": retreiver | RunnableLambda(format_docs),
            "question": RunnablePassthrough()
        })

        parser = StrOutputParser()
        main_chain = parallel_chain | prompt | model | parser
        return main_chain.invoke(question)
    except Exception as e:
        return f"Processing failed: {str(e)}"

st.title("YouTube Video Q&A")
st.write("Enter a YouTube video URL and ask any question about its transcript.")

video_url = st.text_input("YouTube Video URL")
question = st.text_input("Your Question")

if st.button("Submit"):
    if video_url and question:
        answer = answer_question(video_url, question)
        st.write("Answer:", answer)
    else:
        st.warning("Please enter both a video URL and a question.")
