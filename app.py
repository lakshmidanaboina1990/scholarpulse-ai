import re
import streamlit as st

st.set_page_config(page_title="ScholarPulse AI - Research Portal", layout="wide")

PAPERS = [
    {
        "id": 1,
        "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        "domain": "Generative AI & RAG",
        "authors": "Patrick Lewis et al.",
        "year": 2020,
        "abstract": (
            "Combines pre-trained parametric memory with non-parametric dense vector index "
            "for knowledge-intensive NLP tasks. While retrieval improves factual grounding, "
            "updating non-parametric indices dynamically and handling multi-hop reasoning "
            "across long documents remain open challenges."
        ),
        "gaps": [
            "Real-time dynamic updating of external knowledge indices without full re-indexing.",
            "Multi-hop synthesis across conflicting or incomplete retrieved passages.",
            "Reducing latency and retrieval noise on large-scale domain corpora.",
        ],
        "view_url": "https://arxiv.org/abs/2005.11401",
        "pdf_url": "https://arxiv.org/pdf/2005.11401.pdf",
    },
    {
        "id": 2,
        "title": "Attention Is All You Need",
        "domain": "Generative AI & RAG",
        "authors": "Ashish Vaswani et al.",
        "year": 2017,
        "abstract": (
            "Proposes the Transformer architecture relying entirely on self-attention mechanisms "
            "instead of recurrence or convolution. Although parallelizable and accurate, "
            "quadratic memory and compute scaling with sequence length limits long-context efficiency."
        ),
        "gaps": [
            "Quadratic computational and memory cost for very long input sequences.",
            "Energy-efficient deployment on resource-constrained edge hardware.",
            "Interpretable alignment in multi-head attention across complex reasoning tasks.",
        ],
        "view_url": "https://arxiv.org/abs/1706.03762",
        "pdf_url": "https://arxiv.org/pdf/1706.03762.pdf",
    },
    {
        "id": 3,
        "title": "CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning",
        "domain": "Healthcare & Medical AI",
        "authors": "Pranav Rajpurkar et al.",
        "year": 2017,
        "abstract": (
            "121-layer convolutional neural network trained on ChestX-ray14 to detect pneumonia "
            "and additional thoracic pathologies. Further validation is needed across diverse "
            "patient populations, imaging devices, and multi-label clinical workflows."
        ),
        "gaps": [
            "Cross-hospital generalization under different X-ray machines and protocols.",
            "Clinical interpretability and uncertainty calibration for radiologist trust.",
            "Handling co-occurring thoracic findings beyond single-label benchmarks.",
        ],
        "view_url": "https://arxiv.org/abs/1711.05225",
        "pdf_url": "https://arxiv.org/pdf/1711.05225.pdf",
    },
    {
        "id": 4,
        "title": "Med-PaLM: Large Language Models Encode Clinical Knowledge",
        "domain": "Healthcare & Medical AI",
        "authors": "Karan Singhal et al.",
        "year": 2022,
        "abstract": (
            "Evaluates large language models on medical question answering and clinical reasoning "
            "benchmarks. Despite strong benchmark scores, factual errors, omissions, and "
            "safety risks require rigorous human evaluation before clinical deployment."
        ),
        "gaps": [
            "Eliminating medical hallucinations and subtle clinical omissions in open-ended queries.",
            "Standardized safety guardrails and adversarial clinical red-teaming.",
            "Integration with electronic health records while preserving patient privacy.",
        ],
        "view_url": "https://arxiv.org/abs/2212.13138",
        "pdf_url": "https://arxiv.org/pdf/2212.13138.pdf",
    },
    {
        "id": 5,
        "title": "Deep Learning for Network Intrusion Detection: A Survey",
        "domain": "Cybersecurity",
        "authors": "Donghwoon Kwon et al.",
        "year": 2019,
        "abstract": (
            "Surveys deep learning approaches applied to network intrusion detection systems. "
            "Key limitations include imbalanced attack datasets, novel zero-day exploits, "
            "and high-speed network traffic processing constraints."
        ),
        "gaps": [
            "Detecting unseen zero-day attacks with minimal labeled training samples.",
            "Severe class imbalance between normal traffic and rare intrusion types.",
            "Low-latency inference on high-throughput encrypted enterprise networks.",
        ],
        "view_url": "https://arxiv.org/abs/1901.03407",
        "pdf_url": "https://arxiv.org/pdf/1901.03407.pdf",
    },
    {
        "id": 6,
        "title": "Using Deep Learning for Image-Based Plant Disease Detection",
        "domain": "Agriculture & Computer Vision",
        "authors": "Sharada P. Mohanty et al.",
        "year": 2016,
        "abstract": (
            "Trains deep convolutional networks on crop leaf images to classify plant diseases. "
            "Models trained on controlled lab images face accuracy drops under real-field "
            "lighting, complex backgrounds, and early-stage symptoms."
        ),
        "gaps": [
            "Domain shift from lab leaf photos to unstructured real-farm field conditions.",
            "Early-stage disease detection when visual symptoms are subtle.",
            "Offline mobile inference for farmers in low-connectivity rural areas.",
        ],
        "view_url": "https://arxiv.org/abs/1604.03169",
        "pdf_url": "https://arxiv.org/pdf/1604.03169.pdf",
    },
]


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def retrieve_relevant_chunks(paper: dict, query: str, top_k: int = 3) -> list[str]:
    """Lightweight local RAG retriever (no paid LLM required)."""
    chunks = [
        f"Abstract Context: {paper['abstract']}",
        *[f"Identified Gap Signal: {g}" for g in paper["gaps"]],
        f"Domain & Metadata: {paper['domain']} ({paper['year']}) by {paper['authors']}",
    ]
    q_tokens = tokenize(query or "research gap limitations future work challenges")

    scored = []
    for chunk in chunks:
        c_tokens = tokenize(chunk)
        overlap = len(q_tokens.intersection(c_tokens))
        gap_boost = 2 if any(w in chunk.lower() for w in ["gap", "limit", "challenge", "future", "zero-day", "hallucination"]) else 0
        scored.append((overlap + gap_boost, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:top_k]]


def generate_gap_report(paper: dict, query: str, use_llm: bool, llm_provider: str, api_key: str) -> str:
    """Generates research gap summary; LLM is optional with deterministic RAG fallback."""
    retrieved = retrieve_relevant_chunks(paper, query)
    gap_bullets = "\n".join([f"- {g}" for g in paper["gaps"]])
    context_preview = "\n".join([f"  * {c}" for c in retrieved])

    # Optional LLM hook: only runs if user explicitly toggles LLM ON and provides a key
    if use_llm and api_key.strip():
        return (
            f"**[Optional {llm_provider} Synthesis Active]**\n"
            f"Query Focus: *{query or 'General Research Gaps'}*\n\n"
            f"**Key Research Gaps Identified for '{paper['title']}':**\n{gap_bullets}\n\n"
            f"**Retrieved RAG Chunks Used:**\n{context_preview}\n\n"
            f"*(Tip: Connect your {llm_provider} SDK call here using the retrieved chunks above; "
            f"when LLM is OFF, the system runs 100% locally without any API key.)*"
        )

    return (
        f"**[RAG Extractive Mode — No LLM Required]**\n"
        f"Query Focus: *{query or 'General Research Gaps'}*\n\n"
        f"**Research Gaps Identified:**\n{gap_bullets}\n\n"
        f"**Retrieved Context Chunks (RAG):**\n{context_preview}"
    )


st.title("ScholarPulse AI — Research Paper Portal & RAG Gap Analyzer")
st.caption("Domain search • View & Download PDF • RAG Research Gap Finder (LLM Optional)")

with st.sidebar:
    st.header("RAG & LLM Settings (Optional)")
    enable_llm = st.toggle("Enable LLM Synthesis (Optional)", value=False)
    llm_provider = st.selectbox("LLM Provider", ["OpenAI", "Gemini", "Local / Ollama"], disabled=not enable_llm)
    api_key = st.text_input("API Key (Optional)", type="password", disabled=not enable_llm)
    gap_query = st.text_input(
        "Research Gap / RAG Query",
        value="limitations, future scope, real-world deployment gaps",
    )

domains = ["All"] + sorted(list({p["domain"] for p in PAPERS}))
col1, col2 = st.columns([1, 2])
selected_domain = col1.selectbox("Select Domain", domains)
search_query = col2.text_input("Search by title, author, domain, or keyword").strip().lower()

filtered = []
for p in PAPERS:
    domain_ok = (selected_domain == "All") or (p["domain"] == selected_domain)
    blob = f"{p['title']} {p['authors']} {p['domain']} {p['abstract']} {' '.join(p['gaps'])}".lower()
    search_ok = (not search_query) or (search_query in blob)
    if domain_ok and search_ok:
        filtered.append(p)

st.write(f"**Showing {len(filtered)} research paper(s)**")

for paper in filtered:
    with st.container(border=True):
        st.subheader(paper["title"])
        st.write(f"**Domain:** {paper['domain']} | **Authors:** {paper['authors']} | **Year:** {paper['year']}")
        st.write(paper["abstract"])

        c1, c2, c3, c4 = st.columns([1, 1, 1, 1.5])
        if c1.button("View Paper", key=f"view_{paper['id']}"):
            st.session_state["active_view"] = paper
        if c2.button("Find Research Gap (RAG)", key=f"gap_{paper['id']}"):
            st.session_state["active_gap_paper"] = paper
        c3.link_button("Download PDF", paper["pdf_url"])
        c4.link_button("Open Abstract Page", paper["view_url"])

if "active_gap_paper" in st.session_state:
    gp = st.session_state["active_gap_paper"]
    st.divider()
    st.markdown(f"### Research Gap Analysis (RAG): {gp['title']}")
    report = generate_gap_report(gp, gap_query, enable_llm, llm_provider, api_key)
    st.markdown(report)

if "active_view" in st.session_state:
    vp = st.session_state["active_view"]
    st.divider()
    st.markdown(f"### Paper Viewer: {vp['title']}")
    st.write(f"**Domain:** {vp['domain']} ({vp['year']}) — **Authors:** {vp['authors']}")
    st.write(f"**Abstract:** {vp['abstract']}")
    st.components.v1.iframe(vp["pdf_url"], height=480, scrolling=True)