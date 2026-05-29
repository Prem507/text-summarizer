"""
Project 3: Text Summarization App (Prompt-Based)
Tools: Python, OpenAI API, Streamlit
"""

import os
import streamlit as st
from openai import OpenAI
import re

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Text Summarizer", page_icon="✂️", layout="wide")
st.title("✂️ Text Summarization App")
st.caption("Paste any text and control summary length, tone, and format using prompt engineering.")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    api_key    = st.text_input("OpenAI API Key", type="password",
                               value=os.getenv("OPENAI_API_KEY", ""))
    model_name = st.selectbox("Model", ["gpt-3.5-turbo", "gpt-4o"])

    st.divider()
    st.subheader("Summary controls")

    length_labels = ["Very short (1-2 sentences)", "Short (1 paragraph)",
                     "Medium (2-3 paragraphs)", "Detailed (4-5 paragraphs)",
                     "Comprehensive"]
    length_idx = st.select_slider("Length", options=range(5),
                                  format_func=lambda i: length_labels[i], value=2)

    tone = st.selectbox("Tone", [
        "Neutral", "Formal", "Casual / conversational",
        "Technical", "Executive (C-suite)", "Journalistic",
    ])

    fmt = st.selectbox("Format", [
        "Flowing paragraph(s)",
        "Bullet points",
        "Numbered list",
        "One-sentence TL;DR",
        "Headline + bullets",
        "Question & Answer",
    ])

    focus = st.text_input("Optional focus area", placeholder="e.g. financial impact, risks")
    language = st.selectbox("Output language", ["English", "Spanish", "French",
                                                 "German", "Hindi", "Tamil"])

# ── Prompt builder ─────────────────────────────────────────────────────────────
LENGTH_INSTRUCTIONS = [
    "Summarize in exactly 1-2 sentences. Be maximally concise.",
    "Summarize in one concise paragraph (4-6 sentences).",
    "Summarize in 2-3 paragraphs, covering all key points.",
    "Provide a detailed summary in 4-5 paragraphs preserving nuance.",
    "Provide a comprehensive summary that retains all important details, arguments, and evidence.",
]

def build_prompt(text: str) -> str:
    parts = [LENGTH_INSTRUCTIONS[length_idx]]
    parts.append(f"Use a {tone} tone.")
    parts.append(f"Format the output as: {fmt}.")
    if focus.strip():
        parts.append(f"Pay special attention to: {focus.strip()}.")
    if language != "English":
        parts.append(f"Write the summary in {language}.")
    parts.append(f"\nText to summarize:\n\n{text}")
    return "\n".join(parts)

# ── Session state ─────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []   # list of {input, summary, settings}

# ── Main layout ───────────────────────────────────────────────────────────────
col_in, col_out = st.columns(2)

with col_in:
    st.subheader("Input text")
    input_text = st.text_area("Paste your text here", height=380,
                               placeholder="Article, report, email, legal doc…")
    word_count = len(input_text.split()) if input_text.strip() else 0
    st.caption(f"{word_count:,} words")

    go = st.button("Summarize ✂️", type="primary", disabled=not api_key or not input_text.strip())

with col_out:
    st.subheader("Summary")
    summary_placeholder = st.empty()
    stats_placeholder   = st.empty()

# ── Summarize ─────────────────────────────────────────────────────────────────
if go and input_text.strip() and api_key:
    prompt = build_prompt(input_text.strip())

    with summary_placeholder.container():
        with st.spinner("Summarizing…"):
            client   = OpenAI(api_key=api_key)
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system",
                     "content": "You are an expert summarization assistant. Follow all instructions precisely."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
                max_tokens=1200,
            )
            summary = response.choices[0].message.content

        st.markdown(summary)

    out_words  = len(summary.split())
    reduction  = round((1 - out_words / word_count) * 100) if word_count else 0
    tokens_in  = response.usage.prompt_tokens
    tokens_out = response.usage.completion_tokens

    with stats_placeholder.container():
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Input words",  f"{word_count:,}")
        c2.metric("Output words", f"{out_words:,}")
        c3.metric("Reduction",    f"{reduction}%")
        c4.metric("Tokens used",  f"{tokens_in + tokens_out:,}")

    # Save to history
    st.session_state.history.insert(0, {
        "input_preview": input_text[:80] + "…",
        "summary": summary,
        "length": length_labels[length_idx],
        "tone": tone,
        "format": fmt,
        "reduction": reduction,
    })

# ── History ───────────────────────────────────────────────────────────────────
if st.session_state.history:
    st.divider()
    st.subheader("History")
    for i, h in enumerate(st.session_state.history[:5]):
        with st.expander(f"[{h['length']} · {h['tone']} · {h['reduction']}% shorter] {h['input_preview']}"):
            st.markdown(h["summary"])
            st.caption(f"Format: {h['format']}")

if not api_key:
    st.info("Add your OpenAI API key in the sidebar to get started.")
