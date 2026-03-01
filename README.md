# YouTube Video QnA Assistant

This project is a specialized tool designed to perform Question Answering on YouTube video transcripts using Retrieval Augmented Generation (RAG). It leverages Google Gemini for natural language generation and FAISS for efficient vector similarity search.

## Core Functionalities

* **Transcript Extraction**
The system uses the YouTube Transcript API to retrieve text data based on the video ID extracted from the provided URL.
* **Document Processing**
Transcripts are processed using a Recursive Character Text Splitter with a chunk size of 1000 characters and a 200 character overlap to maintain semantic context.
* **Vector Space Management**
Text chunks are converted into numerical representations using HuggingFace all-MiniLM-L6-v2 embeddings and stored in a FAISS vector database.
* **Contextual Retrieval**
A similarity search identifies the top three most relevant segments of the transcript relative to the user query.
* **Response Generation**
The system utilizes the Gemini 2.5 Flash model to generate answers strictly based on the retrieved context. If the information is missing from the transcript the model is instructed to state it does not know the answer.

## Technical Requirements

The following libraries are required to run the application:

1. streamlit
2. youtube-transcript-api
3. langchain
4. langchain-community
5. langchain-google-genai
6. langchain-huggingface
7. faiss-cpu

## Installation and Usage

1. Clone the repository to your local environment.
2. Install dependencies using the provided requirements file.
3. Configure the GOOGLE_API_KEY as an environment variable in your system.
4. Execute the application using the streamlit run command.

## Limitations

1. The application requires videos to have English transcripts enabled.
2. Accuracy depends on the quality of the automated or manual captions provided by YouTube.
