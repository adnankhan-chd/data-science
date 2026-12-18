import io
import os
import tempfile
import time
from typing import Optional

import streamlit as st
from google import genai
from google.genai import types

# Optional document parsers
try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    import docx
except ImportError:
    docx = None

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SummaFlow AI — Video, Writing & Study Studio",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-header {
            font-size: 2rem;
            font-weight: 700;
            margin-bottom: 0.25rem;
        }
        .sub-header {
            color: #6b7280;
            font-size: 1rem;
            margin-bottom: 1.5rem;
        }
        .stat-box {
            padding: 0.65rem 1rem;
            border-radius: 0.5rem;
            background-color: rgba(128, 128, 128, 0.08);
            border: 1px solid rgba(128, 128, 128, 0.18);
            font-size: 0.9rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
DEFAULT_STATE = {
    "video_summary": "",
    "video_label": "",
    "writing_summary": "",
    "writing_label": "",
    "active_source_text": "",
    "active_source_label": "",
    "studio_output": "",
    "studio_output_label": "",
    "qa_messages": [],
}
for key, default_val in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = default_val


# ---------------------------------------------------------------------------
# Helpers: API Key, Gemini Client & File Utilities
# ---------------------------------------------------------------------------
def resolve_api_key(sidebar_key: str) -> Optional[str]:
    """Check Streamlit secrets -> environment variable -> sidebar input."""
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        pass

    env_key = os.environ.get("GEMINI_API_KEY")
    if env_key:
        return env_key.strip()

    if sidebar_key and sidebar_key.strip():
        return sidebar_key.strip()

    return None


def get_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def save_uploaded_file_chunked(uploaded_file, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Stream an uploaded Streamlit file to a temporary disk path in 8 MB chunks."""
    suffix = os.path.splitext(uploaded_file.name)[1] or ".bin"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        uploaded_file.seek(0)
        while True:
            chunk = uploaded_file.read(chunk_size)
            if not chunk:
                break
            tmp.write(chunk)
        return tmp.name


def wait_for_file_active(client: genai.Client, file_obj, status_placeholder):
    """Poll Gemini Files API until the uploaded video finishes processing."""
    current = file_obj
    elapsed = 0
    while getattr(current, "state", None) and str(current.state).endswith("PROCESSING"):
        status_placeholder.info(
            f"⏳ Processing video on Gemini servers... ({elapsed}s elapsed)"
        )
        time.sleep(3)
        elapsed += 3
        current = client.files.get(name=current.name)

    state_str = str(getattr(current, "state", ""))
    if state_str.endswith("FAILED"):
        raise RuntimeError("Gemini failed to process the uploaded video file.")
    return current


def extract_text_from_document(uploaded_file) -> str:
    """Extract plain text from .txt, .md, .pdf, or .docx uploads."""
    ext = os.path.splitext(uploaded_file.name)[1].lower()
    raw_bytes = uploaded_file.getvalue()

    if ext in {".txt", ".md", ".csv", ".log"}:
        try:
            return raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return raw_bytes.decode("latin-1", errors="replace")

    if ext == ".pdf":
        if PdfReader is None:
            raise ImportError(
                "pypdf is not installed. Run `pip install pypdf` or add it to requirements.txt."
            )
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages).strip()

    if ext == ".docx":
        if docx is None:
            raise ImportError(
                "python-docx is not installed. Run `pip install python-docx`."
            )
        document = docx.Document(io.BytesIO(raw_bytes))
        return "\n".join(p.text for p in document.paragraphs if p.text.strip()).strip()

    raise ValueError(f"Unsupported file format: {ext}")


def is_valid_youtube_url(url: str) -> bool:
    lowered = url.strip().lower()
    return (
        lowered.startswith("https://www.youtube.com/watch")
        or lowered.startswith("https://youtube.com/watch")
        or lowered.startswith("https://youtu.be/")
        or lowered.startswith("http://www.youtube.com/watch")
        or lowered.startswith("http://youtu.be/")
    )


def build_video_prompt(style: str, language: str, extra_notes: str) -> str:
    style_instructions = {
        "Executive Summary & Highlights": (
            "Provide a clear executive summary, followed by 5–8 bulleted key takeaways "
            "and a short closing conclusion."
        ),
        "Timestamped Chapters ([MM:SS])": (
            "Break the video down into chronological chapters using [MM:SS] timestamps. "
            "For each chapter, add a bold title and 2–3 concise bullet points covering "
            "what happens or is explained."
        ),
        "Deep Study Notes": (
            "Create structured study notes with main concepts, definitions, step-by-step "
            "explanations, examples mentioned in the video, and key facts to remember."
        ),
        "Action Items & Key Takeaways": (
            "List every practical insight, recommendation, decision, and actionable step "
            "mentioned in the video, grouped cleanly by topic."
        ),
    }

    prompt = (
        f"You are an expert video analyst. Analyze this video carefully.\n"
        f"Task: {style_instructions[style]}\n"
        f"Output language: {language}.\n"
        f"Format cleanly in Markdown with headings and bullet points."
    )
    if extra_notes.strip():
        prompt += f"\nAdditional user focus: {extra_notes.strip()}"
    return prompt


def build_writing_prompt(style: str, length: str, language: str, extra_notes: str) -> str:
    style_instructions = {
        "TL;DR + Key Bullet Points": (
            "Start with a 2–3 sentence TL;DR, then list the most important points "
            "in clear, scannable bullet points."
        ),
        "Structured Section-by-Section": (
            "Organize the summary into clear themed sections matching the structure "
            "of the original writing, preserving core arguments and evidence."
        ),
        "Simple Plain-Language Explanation": (
            "Explain the entire text in simple, everyday language so a beginner can "
            "easily understand it. Define any difficult terms briefly."
        ),
        "Critical Insights & Themes": (
            "Identify the central thesis, major supporting arguments, notable statistics "
            "or facts, and any limitations or open questions."
        ),
    }
    length_instructions = {
        "Short (Quick Read)": "Keep the response concise (around 150–250 words).",
        "Medium (Balanced)": "Aim for a thorough yet focused summary (around 350–550 words).",
        "Detailed (Comprehensive)": "Provide a comprehensive breakdown (around 700–1000 words) without losing nuance.",
    }

    prompt = (
        f"You are an expert editor and summarizer. Summarize the writing below.\n"
        f"Style: {style_instructions[style]}\n"
        f"Length target: {length_instructions[length]}\n"
        f"Output language: {language}.\n"
        f"Rely only on the provided text. Format cleanly in Markdown."
    )
    if extra_notes.strip():
        prompt += f"\nAdditional user focus: {extra_notes.strip()}"
    return prompt


def set_active_context(text: str, label: str):
    """Save the latest summary/content so Tab 3 (Study & Q&A Studio) can reuse it."""
    st.session_state["active_source_text"] = text
    st.session_state["active_source_label"] = label
    st.session_state["qa_messages"] = []


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Settings")

    sidebar_api_input = st.text_input(
        "Google AI Studio API Key",
        type="password",
        placeholder="Paste GEMINI_API_KEY here...",
        help="Optional if GEMINI_API_KEY is already set in Streamlit Secrets or your environment.",
    )
    api_key = resolve_api_key(sidebar_api_input)

    if api_key:
        st.success("✅ API key connected")
    else:
        st.warning("⚠️ Enter your Google AI Studio API key to run summaries.")
        st.caption("[Get a free key in Google AI Studio](https://aistudio.google.com/apikey)")

    st.divider()

    model_name = st.selectbox(
        "Gemini Model",
        options=["gemini-4-hydrogen", "gemini-3.5-flash-lite"],
        index=0,
        help="gemini-4-hydrogen offers high accuracy for long videos & documents. gemini-3.5-flash-lite is fastest & lowest cost.",
    )

    output_language = st.selectbox(
        "Output Language",
        options=["English", "Urdu", "Pashto", "Arabic", "Hindi", "Spanish", "French"],
        index=0,
    )

    st.divider()
    st.caption(
        "**Tip:** Anything you summarize in Tab 1 or Tab 2 is automatically sent to "
        "**Tab 3 (Study, Quiz & Q&A Studio)** for quizzes, flashcards, and chat."
    )


# ---------------------------------------------------------------------------
# Main Header & Tabs
# ---------------------------------------------------------------------------
st.markdown('<div class="main-header">✨ SummaFlow AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">'
    "Summarize large videos, condense long writing, and turn anything into quizzes, flashcards & interactive Q&A."
    "</div>",
    unsafe_allow_html=True,
)

tab_video, tab_writing, tab_studio = st.tabs(
    [
        "🎬 Large Video Summarizer",
        "📄 Large Writing Summarizer",
        "🧠 Study, Quiz & Q&A Studio",
    ]
)


# ---------------------------------------------------------------------------
# Tab 1: Large Video Summarizer
# ---------------------------------------------------------------------------
with tab_video:
    st.subheader("Summarize Large Videos or YouTube Links")
    st.caption(
        "Upload large video files (streamed safely via the Gemini Files API — up to 2 GB on free tier) "
        "or paste any public YouTube URL."
    )

    video_mode = st.radio(
        "Video input source",
        options=["Upload Video File", "Public YouTube URL"],
        horizontal=True,
    )

    uploaded_video = None
    youtube_url = ""

    if video_mode == "Upload Video File":
        uploaded_video = st.file_uploader(
            "Choose a video file",
            type=["mp4", "mov", "avi", "mkv", "webm", "mpeg"],
            help="Large files are streamed in 8 MB chunks to a temp file and processed with the Gemini Files API.",
        )
        if uploaded_video:
            size_mb = uploaded_video.size / (1024 * 1024)
            st.markdown(
                f'<div class="stat-box">Selected: <b>{uploaded_video.name}</b> — {size_mb:.1f} MB</div>',
                unsafe_allow_html=True,
            )
    else:
        youtube_url = st.text_input(
            "Paste a public YouTube URL",
            placeholder="https://www.youtube.com/watch?v=...",
        )

    col_v1, col_v2 = st.columns([2, 3])
    with col_v1:
        video_style = st.selectbox(
            "Summary format",
            options=[
                "Executive Summary & Highlights",
                "Timestamped Chapters ([MM:SS])",
                "Deep Study Notes",
                "Action Items & Key Takeaways",
            ],
        )
    with col_v2:
        video_focus = st.text_input(
            "Optional focus or question",
            placeholder="e.g., Focus on coding examples, key formulas, or pricing tips...",
        )

    if st.button("🚀 Summarize Video", type="primary", use_container_width=True):
        if not api_key:
            st.error("Please add your Google AI Studio API key in the sidebar first.")
        elif video_mode == "Upload Video File" and uploaded_video is None:
            st.warning("Please upload a video file first.")
        elif video_mode == "Public YouTube URL" and not is_valid_youtube_url(youtube_url):
            st.warning("Please enter a valid public YouTube URL (youtube.com/watch or youtu.be/...).")
        else:
            client = get_client(api_key)
            prompt = build_video_prompt(video_style, output_language, video_focus)
            temp_path = None
            remote_file = None
            status_box = st.empty()

            try:
                if video_mode == "Upload Video File":
                    status_box.info("📦 Saving video to temporary buffer in 8 MB chunks...")
                    temp_path = save_uploaded_file_chunked(uploaded_video)

                    status_box.info("☁️ Uploading video to Gemini Files API...")
                    remote_file = client.files.upload(file=temp_path)
                    remote_file = wait_for_file_active(client, remote_file, status_box)

                    status_box.info(f"🤖 Generating summary with `{model_name}`...")
                    response = client.models.generate_content(
                        model=model_name,
                        contents=[remote_file, prompt],
                    )
                    label = f"Video: {uploaded_video.name}"
                else:
                    status_box.info(f"🤖 Analyzing YouTube video with `{model_name}`...")
                    video_part = types.Part.from_uri(
                        file_uri=youtube_url.strip(),
                        mime_type="video/*",
                    )
                    response = client.models.generate_content(
                        model=model_name,
                        contents=[video_part, prompt],
                    )
                    label = f"YouTube: {youtube_url.strip()}"

                summary_text = response.text or "No summary text returned."
                st.session_state["video_summary"] = summary_text
                st.session_state["video_label"] = label
                set_active_context(summary_text, label)
                status_box.success("✅ Video summary complete! Also sent to Tab 3 (Study & Q&A Studio).")

            except Exception as exc:
                status_box.empty()
                st.error(f"Error while summarizing video: {exc}")
            finally:
                # Always remove local temporary file
                if temp_path and os.path.exists(temp_path):
                    try:
                        os.remove(temp_path)
                    except OSError:
                        pass
                # Clean up remote Gemini File to save quota
                if remote_file is not None:
                    try:
                        client.files.delete(name=remote_file.name)
                    except Exception:
                        pass

    if st.session_state["video_summary"]:
        st.divider()
        st.markdown(f"### Summary — {st.session_state['video_label']}")
        st.markdown(st.session_state["video_summary"])
        st.download_button(
            "⬇️ Download Video Summary (.md)",
            data=st.session_state["video_summary"],
            file_name="video_summary.md",
            mime="text/markdown",
        )


# ---------------------------------------------------------------------------
# Tab 2: Large Writing Summarizer
# ---------------------------------------------------------------------------
with tab_writing:
    st.subheader("Summarize Long Articles, Essays, PDFs, or Books")
    st.caption(
        "Paste thousands of words directly or upload `.txt`, `.md`, `.pdf`, or `.docx` documents."
    )

    writing_mode = st.radio(
        "Writing input source",
        options=["Paste Large Text", "Upload Document"],
        horizontal=True,
    )

    source_writing = ""
    source_name = "Pasted text"

    if writing_mode == "Paste Large Text":
        source_writing = st.text_area(
            "Paste your long text here",
            height=240,
            placeholder="Paste an article, report, research paper, chapter, or long notes...",
        )
    else:
        uploaded_doc = st.file_uploader(
            "Upload a document",
            type=["txt", "md", "pdf", "docx"],
        )
        if uploaded_doc:
            source_name = uploaded_doc.name
            try:
                source_writing = extract_text_from_document(uploaded_doc)
            except Exception as exc:
                st.error(f"Could not read document: {exc}")

    if source_writing.strip():
        word_count = len(source_writing.split())
        char_count = len(source_writing)
        st.markdown(
            f'<div class="stat-box">Loaded: <b>{source_name}</b> — '
            f"<b>{word_count:,}</b> words | <b>{char_count:,}</b> characters</div>",
            unsafe_allow_html=True,
        )

    col_w1, col_w2 = st.columns(2)
    with col_w1:
        writing_style = st.selectbox(
            "Summary style",
            options=[
                "TL;DR + Key Bullet Points",
                "Structured Section-by-Section",
                "Simple Plain-Language Explanation",
                "Critical Insights & Themes",
            ],
        )
    with col_w2:
        writing_length = st.selectbox(
            "Summary length",
            options=[
                "Short (Quick Read)",
                "Medium (Balanced)",
                "Detailed (Comprehensive)",
            ],
            index=1,
        )

    writing_focus = st.text_input(
        "Optional focus area",
        placeholder="e.g., Extract dates and statistics, or highlight recommendations...",
    )

    if st.button("📝 Summarize Writing", type="primary", use_container_width=True):
        if not api_key:
            st.error("Please add your Google AI Studio API key in the sidebar first.")
        elif not source_writing.strip():
            st.warning("Please paste some text or upload a document first.")
        else:
            client = get_client(api_key)
            prompt = build_writing_prompt(
                writing_style, writing_length, output_language, writing_focus
            )
            full_prompt = f"{prompt}\n\n---\n\n{source_writing}"

            try:
                with st.spinner(f"Summarizing with `{model_name}`..."):
                    response = client.models.generate_content(
                        model=model_name,
                        contents=full_prompt,
                    )
                summary_text = response.text or "No summary text returned."
                label = f"Writing: {source_name}"
                st.session_state["writing_summary"] = summary_text
                st.session_state["writing_label"] = label
                # Keep original writing excerpt (up to 40k chars) for richer Q&A in Tab 3
                set_active_context(source_writing[:40000], label)
                st.success("✅ Writing summary complete! Full context loaded into Tab 3 (Study & Q&A Studio).")
            except Exception as exc:
                st.error(f"Error while summarizing writing: {exc}")

    if st.session_state["writing_summary"]:
        st.divider()
        st.markdown(f"### Summary — {st.session_state['writing_label']}")
        st.markdown(st.session_state["writing_summary"])
        st.download_button(
            "⬇️ Download Writing Summary (.md)",
            data=st.session_state["writing_summary"],
            file_name="writing_summary.md",
            mime="text/markdown",
        )


# ---------------------------------------------------------------------------
# Tab 3: Study, Quiz & Q&A Studio (Added 3rd Feature)
# ---------------------------------------------------------------------------
with tab_studio:
    st.subheader("Study, Quiz & Interactive Q&A Studio")
    st.caption(
        "Turn your latest video or writing summary into practice quizzes, flashcards, "
        "repurposed social posts, or ask follow-up questions in chat."
    )

    if st.session_state["active_source_label"]:
        st.info(f"📚 Active source loaded: **{st.session_state['active_source_label']}**")
    else:
        st.info("Paste custom text below, or run a summary in Tab 1 / Tab 2 to load it automatically.")

    with st.expander("Replace or paste custom source text", expanded=not bool(st.session_state["active_source_text"])):
        custom_text = st.text_area(
            "Source material for quizzes, flashcards & Q&A",
            value="",
            height=150,
            placeholder="Paste notes, a summary, or a transcript here...",
        )
        if st.button("Load Custom Text"):
            if custom_text.strip():
                set_active_context(custom_text.strip(), "Custom Pasted Notes")
                st.rerun()
            else:
                st.warning("Please enter some text before loading.")

    st.markdown("#### 1-Click Learning & Content Generators")
    btn_col1, btn_col2, btn_col3 = st.columns(3)

    studio_task = None
    with btn_col1:
        if st.button("📝 Generate 5-Question Quiz", use_container_width=True):
            studio_task = (
                "Quiz",
                "Create a 5-question multiple-choice quiz based strictly on the source material. "
                "List options A–D for each question, and put a clearly separated Answer Key with "
                "brief explanations at the end.",
            )
    with btn_col2:
        if st.button("🗂️ Create 8 Flashcards", use_container_width=True):
            studio_task = (
                "Flashcards",
                "Create 8 concise study flashcards from the source material formatted in Markdown "
                "with **Front:** (question/term) and **Back:** (clear answer/definition).",
            )
    with btn_col3:
        if st.button("📱 Draft LinkedIn / Blog Post", use_container_width=True):
            studio_task = (
                "Social Post",
                "Turn the key ideas from the source material into one engaging, ready-to-publish "
                "LinkedIn post with a strong hook, short scannable paragraphs, and 3–5 relevant hashtags.",
            )

    if studio_task:
        task_label, task_instruction = studio_task
        if not api_key:
            st.error("Please add your Google AI Studio API key in the sidebar first.")
        elif not st.session_state["active_source_text"].strip():
            st.warning("Load some source text first (via Tab 1, Tab 2, or the box above).")
        else:
            client = get_client(api_key)
            prompt = (
                f"{task_instruction}\n"
                f"Output language: {output_language}.\n\n"
                f"SOURCE MATERIAL:\n{st.session_state['active_source_text']}"
            )
            try:
                with st.spinner(f"Generating {task_label.lower()} with `{model_name}`..."):
                    response = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                    )
                st.session_state["studio_output"] = response.text or ""
                st.session_state["studio_output_label"] = task_label
            except Exception as exc:
                st.error(f"Error generating {task_label}: {exc}")

    if st.session_state["studio_output"]:
        st.markdown(f"#### Result: {st.session_state['studio_output_label']}")
        st.markdown(st.session_state["studio_output"])
        st.download_button(
            f"⬇️ Download {st.session_state['studio_output_label']} (.md)",
            data=st.session_state["studio_output"],
            file_name=f"{st.session_state['studio_output_label'].lower().replace(' ', '_')}.md",
            mime="text/markdown",
        )

    st.divider()
    st.markdown("#### Ask Anything About Your Content")

    for msg in st.session_state["qa_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_question = st.chat_input("Ask a question about the loaded video or writing...")
    if user_question:
        if not api_key:
            st.error("Please add your Google AI Studio API key in the sidebar first.")
        elif not st.session_state["active_source_text"].strip():
            st.warning("Summarize a video or document first, or paste custom text above.")
        else:
            st.session_state["qa_messages"].append({"role": "user", "content": user_question})
            with st.chat_message("user"):
                st.markdown(user_question)

            history_text = "\n".join(
                f"{m['role'].capitalize()}: {m['content']}"
                for m in st.session_state["qa_messages"][-6:]
            )
            qa_prompt = (
                "You are a helpful study assistant. Answer the user's question accurately "
                "using the source material below. If the answer isn't in the source material, "
                "say so clearly.\n"
                f"Output language: {output_language}.\n\n"
                f"SOURCE MATERIAL:\n{st.session_state['active_source_text']}\n\n"
                f"CONVERSATION:\n{history_text}\n\n"
                "Assistant:"
            )

            try:
                client = get_client(api_key)
                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        response = client.models.generate_content(
                            model=model_name,
                            contents=qa_prompt,
                        )
                    answer = response.text or "I couldn't generate an answer."
                    st.markdown(answer)
                st.session_state["qa_messages"].append({"role": "assistant", "content": answer})
            except Exception as exc:
                st.error(f"Error answering question: {exc}")
