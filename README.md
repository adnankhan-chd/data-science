 SummaFlow AI

A clean, three-in-one Streamlit + Google AI Studio (Gemini) web application built to handle large videos, long-form writing, and interactive studying.

Features

🎬 Large Video Summarizer

Upload large video files (.mp4, .mov, .avi, .mkv, .webm, .mpeg) streamed in 8 MB chunks to the Gemini Files API (automatic processing polling & cleanup).

Or paste any public YouTube URL.

Choose between Executive Summary, Timestamped Chapters ([MM:SS]), Deep Study Notes, or Action Items.

Download summaries as Markdown (.md).

📄 Large Writing Summarizer

Paste long articles, essays, notes, or transcripts — or upload .txt, .md, .pdf, or .docx files.

Shows live word & character counts before summarizing.

Supports multiple styles (TL;DR, Section-by-Section, Plain-Language, Critical Insights) and lengths (Short / Medium / Detailed).

Download summaries as Markdown (.md).

🧠 Study, Quiz & Q&A Studio

Automatically loads the video or writing you just summarized.

1-click generators for a 5-question multiple-choice quiz, 8 flashcards, and a LinkedIn/blog post.

Built-in multi-turn Ask Anything chat grounded in your loaded content.

Project Structure

summaflow-ai/
├── app.py
├── requirements.txt
└── README.md

Quick Start (Local)

Clone the repository

git clone https://github.com/<your-username>/summaflow-ai.git
cd summaflow-ai

Install dependencies

pip install -r requirements.txt

Add your Google AI Studio API Key

Get a key from Google AI Studio.

Option A: Set it in your terminal:

export GEMINI_API_KEY="your_api_key_here"

(Windows PowerShell: $env:GEMINI_API_KEY="your_api_key_here")

Option B: Paste it directly inside the app's sidebar.

Run the app

streamlit run app.py

Deploy Free on Streamlit Community Cloud

Push app.py, requirements.txt, and README.md to a public (or private) GitHub repository.

Go to share.streamlit.io and sign in with GitHub.

Click New app, pick your repository, branch (main), and set Main file path to app.py.

Open Advanced settings → Secrets and add:

GEMINI_API_KEY = "your_api_key_here"

Click Deploy — your live web app URL will be ready in a minute!

Security Note

Never commit your GEMINI_API_KEY or .streamlit/secrets.toml directly to GitHub. Always store secrets in environment variables or Streamlit Community Cloud Secrets.
