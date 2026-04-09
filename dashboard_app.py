import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

try:
    import kagglehub
except ImportError:
    kagglehub = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None


BASE_DIR = Path(__file__).resolve().parent
NOTEBOOK_PATH = BASE_DIR / "honors_ITM_miniproject.ipynb"
PAPER_PATH = BASE_DIR / "Transformer_Resume_Screening_IEEE_Paper.md"
GUIDE_PATH = BASE_DIR / "Presentation_Preparation_Implementation_Guide.md"
FIGURE_PATH = BASE_DIR / "resume_matching_results_from_notebook.png"
MODEL_DIR = BASE_DIR

CACHE_DIR = BASE_DIR / ".dashboard_cache"
CACHE_DIR.mkdir(exist_ok=True)
JOBS_CACHE_CSV = CACHE_DIR / "job_corpus_cache.csv"
EMBEDDINGS_CACHE_NPY = CACHE_DIR / "job_embeddings_bge_small.npy"

JOB_DATASET_ID = "PromptCloudHQ/us-technology-jobs-on-dicecom"


def load_notebook():
    with NOTEBOOK_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_text(path: Path) -> str:
    if path.exists():
        return path.read_text(encoding="utf-8")
    return ""


def clean_text(text: str) -> str:
    text = text or ""
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text.lower().strip()


def extract_eval_metrics(nb):
    lines = nb["cells"][9]["outputs"][0]["text"]
    metrics = {}
    for line in lines:
        line = line.strip()
        if ":" in line and "===" not in line:
            key, value = line.split(":", 1)
            metrics[key.strip()] = value.strip()
    return metrics


def tfidf_matches():
    return pd.DataFrame(
        [
            ["43752620.pdf", "Software Application/Database Developer", 0.424831],
            ["12472574.pdf", "Quality Assurance Analyst", 0.423670],
            ["37335325.pdf", "Lead Test Engineer", 0.403739],
            ["56691064.pdf", "GIS Analyst", 0.374374],
            ["28831378.pdf", "Electrical Engineer", 0.368923],
            ["17103000.pdf", "Electrical Engineer", 0.364446],
            ["96029688.pdf", "Maximo Developer", 0.348190],
            ["18753367.pdf", "Project Manager (Aircraft Design)", 0.345794],
            ["17043822.pdf", "Field Service Imaging Engineer Level 3", 0.335975],
            ["22605864.pdf", "SCOM Administrator", 0.327458],
        ],
        columns=["Resume Filename", "Matched Job Title", "Similarity Score"],
    )


def transformer_matches():
    return pd.DataFrame(
        [
            ["35651876.pdf", "Director of Engineering", 0.744179],
            ["32985311.pdf", "Sr. Java Fullstack Developer with Javascript, Ajax", 0.746631],
            ["44624796.pdf", "Engineering Manager", 0.805784],
            ["21847415.pdf", "Hardware Test Engineer-II", 0.759747],
            ["31677347.pdf", "Manager, Software Engineering (Java)", 0.780989],
            ["19124258.pdf", "Project Manager / Manufacturing Engineer", 0.770967],
            ["23438227.pdf", "Associate Engineer-System Performance", 0.771285],
            ["20882041.pdf", "Engineering Manager", 0.789662],
            ["25608963.pdf", "Sr. Software Engineer", 0.802990],
            ["28078163.pdf", "Sr. Software Development Manager (Video/OOP)", 0.781570],
        ],
        columns=["Resume Filename", "Top-1 Transformer Match", "Similarity Score"],
    )


def metric_num(value: str) -> float:
    return float(value.replace("%", "").strip())


@st.cache_resource(show_spinner=False)
def load_local_model():
    if SentenceTransformer is None:
        return None
    return SentenceTransformer(str(MODEL_DIR))


@st.cache_data(show_spinner=False)
def load_job_corpus():
    if JOBS_CACHE_CSV.exists():
        return pd.read_csv(JOBS_CACHE_CSV)

    if kagglehub is None:
        raise RuntimeError("kagglehub is not installed, so the job dataset cannot be loaded automatically.")

    dataset_path = Path(kagglehub.dataset_download(JOB_DATASET_ID))
    csv_path = dataset_path / "dice_com-job_us_sample.csv"
    if not csv_path.exists():
        raise FileNotFoundError("Could not find dice_com-job_us_sample.csv in the downloaded dataset.")

    df = pd.read_csv(csv_path)
    job_df = pd.DataFrame(
        {
            "jobtitle": df["jobtitle"].fillna(""),
            "company": df.get("company", pd.Series([""] * len(df))).fillna(""),
            "joblocation_address": df.get("joblocation_address", pd.Series([""] * len(df))).fillna(""),
            "jobdescription": df["jobdescription"].fillna(""),
        }
    )
    job_df["clean_jobdescription"] = job_df["jobdescription"].apply(clean_text)
    job_df.to_csv(JOBS_CACHE_CSV, index=False)
    return job_df


@st.cache_resource(show_spinner=False)
def load_job_embeddings():
    model = load_local_model()
    jobs = load_job_corpus()

    if model is None:
        return None, jobs

    if EMBEDDINGS_CACHE_NPY.exists():
        embeddings = np.load(EMBEDDINGS_CACHE_NPY)
        if embeddings.shape[0] == len(jobs):
            return embeddings, jobs

    embeddings = model.encode(
        jobs["clean_jobdescription"].tolist(),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    np.save(EMBEDDINGS_CACHE_NPY, embeddings)
    return embeddings, jobs


def extract_resume_text(uploaded_file):
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix in {".txt", ".md"}:
        return uploaded_file.getvalue().decode("utf-8", errors="ignore")
    if suffix == ".pdf":
        if fitz is None:
            raise RuntimeError("PyMuPDF is not installed. PDF reading is unavailable.")
        pdf_bytes = uploaded_file.getvalue()
        text = []
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            for page in doc:
                text.append(page.get_text())
        return "\n".join(text)
    raise ValueError("Unsupported file type. Please upload a PDF, TXT, or MD file.")


def find_top_jobs_for_resume(resume_text: str, top_k: int = 5):
    model = load_local_model()
    job_embeddings, jobs = load_job_embeddings()
    if model is None or job_embeddings is None:
        raise RuntimeError("Local sentence-transformer model is not available.")

    cleaned_resume = clean_text(resume_text)
    if not cleaned_resume:
        raise ValueError("Resume text is empty after preprocessing.")

    resume_embedding = model.encode(
        [cleaned_resume],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0]

    scores = job_embeddings @ resume_embedding
    top_indices = np.argsort(scores)[-top_k:][::-1]

    result = jobs.iloc[top_indices][["jobtitle", "company", "joblocation_address", "jobdescription"]].copy()
    result.insert(0, "Rank", range(1, len(result) + 1))
    result["Similarity Score"] = scores[top_indices]
    result["Job Description Preview"] = result["jobdescription"].astype(str).str.slice(0, 220) + "..."
    return result[["Rank", "jobtitle", "company", "joblocation_address", "Similarity Score", "Job Description Preview"]]


st.set_page_config(
    page_title="Resume Screening Dashboard",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #f7f7f2 0%, #ffffff 35%, #f3f7fb 100%);
    }
    .hero {
        padding: 1.3rem 1.4rem;
        border-radius: 20px;
        background: linear-gradient(135deg, #13293d 0%, #1f4e5f 50%, #3e7c59 100%);
        color: #ffffff;
        box-shadow: 0 16px 40px rgba(19, 41, 61, 0.18);
        margin-bottom: 1.2rem;
    }
    .hero h1 {
        margin: 0;
        font-size: 2.1rem;
        line-height: 1.2;
    }
    .info-card {
        background: #ffffff;
        border: 1px solid rgba(19, 41, 61, 0.08);
        border-radius: 18px;
        padding: 1rem 1rem 0.8rem 1rem;
        box-shadow: 0 10px 25px rgba(19, 41, 61, 0.06);
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

nb = load_notebook()
metrics = extract_eval_metrics(nb)
paper_text = load_text(PAPER_PATH)
guide_text = load_text(GUIDE_PATH)

st.markdown(
    """
    <div class="hero">
        <h1>Transformer-Based Resume Screening and Job Matching System</h1>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Presentation Snapshot")
    st.write("Use this dashboard to present the updated notebook implementation quickly to your faculty.")
    st.markdown("**Notebook source:** `honors_ITM_miniproject.ipynb`")
    st.markdown("**Paper source:** `Transformer_Resume_Screening_IEEE_Paper.md`")
    st.markdown("**Approach:** TF-IDF baseline + transformer semantic retrieval")
    st.markdown("**Semantic model:** `BAAI/bge-small-en-v1.5`")
    st.divider()
    st.subheader("Updated Results")
    st.metric("Hits@1", metrics.get("Hits@1", "N/A"))
    st.metric("Hits@3", metrics.get("Hits@3", "N/A"))
    st.metric("Hits@5", metrics.get("Hits@5", "N/A"))
    st.metric("Avg. Similarity", metrics.get("Average Similarity Score", "N/A"))
    st.divider()
    st.caption("The upload feature uses the saved local model files. No model training is performed in the dashboard.")


top_col1, top_col2, top_col3, top_col4 = st.columns(4)
top_col1.metric("Resumes Evaluated", "24")
top_col2.metric("Job Descriptions", "22,000")
top_col3.metric("Top-K Retrieved", "5")
top_col4.metric("Embedding Model", "BGE Small v1.5")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Project Overview", "Implementation Flow", "Results", "Try Your Resume", "Research Summary"]
)

with tab1:
    left, right = st.columns([1.25, 1])

    with left:
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.markdown("### Problem Statement")
        st.write(
            "The goal of this project is to automatically match engineering resumes with relevant "
            "technology job descriptions using natural language processing. The notebook first "
            "implements a TF-IDF baseline and then a transformer-based semantic retrieval pipeline."
        )
        st.markdown("### Why This Project Matters")
        st.write(
            "Traditional resume screening often depends on exact keyword overlap. That approach can "
            "miss semantically similar roles. A transformer embedding model is better suited for "
            "capturing meaning, context, and related skill expressions."
        )
        st.markdown("### Core Pipeline")
        st.markdown(
            """
            - Download engineering resumes and technology job postings
            - Extract text from PDF resumes using PyMuPDF
            - Clean and normalize resume and job text
            - Build a TF-IDF baseline
            - Use `BAAI/bge-small-en-v1.5` for semantic embeddings
            - Compute cosine similarity and retrieve top-5 jobs
            - Evaluate using Hits@1, Hits@3, Hits@5, and average similarity
            """
        )
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.markdown("### Datasets Used")
        dataset_df = pd.DataFrame(
            [
                ["Resume Dataset", "Kaggle", "Engineering PDF resumes"],
                ["Dice Jobs Dataset", "Kaggle / Dice.com", "22,000 technology job descriptions"],
            ],
            columns=["Dataset", "Source", "Usage"],
        )
        st.dataframe(dataset_df, use_container_width=True, hide_index=True)
        st.markdown("### Key Technical Stack")
        st.markdown(
            """
            - `PyMuPDF` for PDF text extraction
            - `pandas` for data handling
            - `scikit-learn` for TF-IDF
            - `sentence-transformers` for semantic embeddings
            - `torch` for top-k retrieval
            - `matplotlib` for result visualization
            """
        )
        st.markdown('</div>', unsafe_allow_html=True)

with tab2:
    st.markdown("### Notebook Implementation Flow")
    steps = [
        ("1. Download datasets", "The notebook downloads the resume dataset and the Dice technology jobs dataset using `kagglehub`."),
        ("2. Select engineering resumes", "Only the `ENGINEERING` resume folder is used so the experiment stays aligned with technical job roles."),
        ("3. Extract resume text", "Each PDF resume is opened with PyMuPDF and all pages are converted into raw text."),
        ("4. Clean text", "Extra spaces are removed, special characters are stripped, and text is lowercased."),
        ("5. Load job descriptions", "The CSV file `dice_com-job_us_sample.csv` is loaded and the `jobdescription` field is prepared for matching."),
        ("6. Build TF-IDF baseline", "A sparse lexical baseline is created with `TfidfVectorizer`, then cosine similarity is used to get the best job per resume."),
        ("7. Load transformer model", "The updated notebook loads `SentenceTransformer('BAAI/bge-small-en-v1.5')` for semantic embeddings."),
        ("8. Encode jobs and resumes", "All job descriptions and held-out resumes are converted into dense vectors in the same embedding space."),
        ("9. Retrieve top-5 matches", "Cosine similarity is computed and the top-5 jobs are retrieved using `torch.topk()`."),
        ("10. Evaluate the system", "The notebook computes Hits@1, Hits@3, Hits@5, and average top-1 similarity using a title-keyword heuristic."),
        ("11. Save the local model", "The updated notebook saves the small BGE model locally so it can be reused later without retraining."),
    ]
    for title, desc in steps:
        with st.expander(title, expanded=False):
            st.write(desc)

    st.markdown("### Short Presentation Script")
    st.info(
        "First, I downloaded engineering resumes and technology jobs. Then I extracted text from PDFs, "
        "cleaned the text, created a TF-IDF baseline, and used a saved local transformer embedding model "
        "to perform semantic job matching. After retrieving the top 5 jobs for each resume, I evaluated "
        "the results using Hits@K and similarity scores."
    )

with tab3:
    st.markdown("### Final Evaluation Results")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Hits@1", metrics.get("Hits@1", "N/A"))
    c2.metric("Hits@3", metrics.get("Hits@3", "N/A"))
    c3.metric("Hits@5", metrics.get("Hits@5", "N/A"))
    c4.metric("Average Similarity", metrics.get("Average Similarity Score", "N/A"))

    chart_df = pd.DataFrame(
        {
            "Metric": ["Hits@1", "Hits@3", "Hits@5"],
            "Score": [
                metric_num(metrics.get("Hits@1", "0%")),
                metric_num(metrics.get("Hits@3", "0%")),
                metric_num(metrics.get("Hits@5", "0%")),
            ],
        }
    ).set_index("Metric")

    col_a, col_b = st.columns([1.05, 1.2])
    with col_a:
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.markdown("#### Hits@K Overview")
        st.bar_chart(chart_df)
        st.caption("The updated notebook shows much stronger shortlist quality than the earlier run.")
        st.markdown('</div>', unsafe_allow_html=True)

    with col_b:
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.markdown("#### Updated Notebook Figure")
        if FIGURE_PATH.exists():
            st.image(str(FIGURE_PATH), use_container_width=True)
        else:
            st.warning("Result image not found.")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("### TF-IDF Baseline Sample Matches")
    st.dataframe(tfidf_matches(), use_container_width=True, hide_index=True)

    st.markdown("### Updated Transformer Top-1 Sample Matches")
    st.dataframe(transformer_matches(), use_container_width=True, hide_index=True)

    st.markdown("### Interpretation")
    st.success(
        "The updated transformer run using `bge-small-en-v1.5` produced better semantic retrieval quality. "
        "The jump to 75.00% at Hits@5 shows the shortlist became much more reliable for resume-to-job matching."
    )

with tab5:
    left, right = st.columns([1, 1])

    with left:
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.markdown("### Research Paper Highlights")
        st.write(
            "The paper positions the work as a semantic retrieval problem instead of a simple keyword filter. "
            "It explains the resume extraction pipeline, the TF-IDF baseline, the transformer retrieval stage, "
            "the evaluation design, the observed results, and the limitations of weak-label validation."
        )
        st.markdown("### Honest Limitations")
        st.markdown(
            """
            - The transformer model is pretrained and not fine-tuned on recruitment pairs
            - The evaluation is heuristic rather than human-labeled ground truth
            - Only engineering resumes are used
            - The system uses mainly text similarity and does not explicitly model salary, location, or experience constraints
            """
        )
        st.markdown("### Future Work")
        st.markdown(
            """
            - Build labeled resume-job relevance pairs
            - Fine-tune on recruitment-specific data
            - Add structured skill extraction
            - Use hybrid scoring with dense + lexical features
            - Introduce fairness and explainability checks
            """
        )
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.markdown("### Faculty-Facing Summary")
        st.write(
            "This dashboard now demonstrates both the updated notebook results and a practical live demo. "
            "You can present the pipeline and then show how an uploaded resume is matched against the job corpus."
        )
        st.markdown("### What to Say in the Demo")
        st.markdown(
            """
            - This project automates resume screening using NLP
            - TF-IDF was used as a baseline to compare with semantic retrieval
            - BGE small embeddings were used for transformer-based job matching
            - The system returns top-5 job recommendations for each resume
            - The updated notebook significantly improved shortlist quality
            """
        )
        st.markdown('</div>', unsafe_allow_html=True)

    with st.expander("Preview Research Paper Markdown"):
        if paper_text:
            st.text_area("Paper Content", paper_text[:9000], height=420)
        else:
            st.warning("Paper markdown file not found.")

    with st.expander("Preview Presentation Preparation Notes"):
        if guide_text:
            st.text_area("Presentation Guide", guide_text[:9000], height=420)
        else:
            st.warning("Presentation guide markdown file not found.")

with tab4:
    st.markdown("### Try Your Own Resume")
    st.write(
        "Upload a `PDF`, `TXT`, or `MD` resume, or paste resume text below. "
        "The dashboard will use the saved local `bge-small-en-v1.5` model and return the top 5 matching jobs."
    )

    upload_col, text_col = st.columns([1, 1])
    uploaded_file = upload_col.file_uploader("Upload Resume File", type=["pdf", "txt", "md"])
    pasted_text = text_col.text_area("Or Paste Resume Text", height=220, placeholder="Paste resume text here...")

    if st.button("Find Top 5 Matching Jobs", type="primary"):
        try:
            resume_text = ""
            if uploaded_file is not None:
                with st.spinner("Extracting resume text..."):
                    resume_text = extract_resume_text(uploaded_file)
            elif pasted_text.strip():
                resume_text = pasted_text
            else:
                st.warning("Please upload a resume file or paste resume text first.")
                st.stop()

            with st.spinner("Loading the local model and matching against the job corpus..."):
                result_df = find_top_jobs_for_resume(resume_text, top_k=5)

            st.success("Top 5 jobs generated successfully.")
            st.dataframe(result_df, use_container_width=True, hide_index=True)

            with st.expander("Preview Extracted Resume Text"):
                st.text_area("Extracted Text", resume_text[:5000], height=280)

        except Exception as exc:
            st.error(f"Could not generate matches: {exc}")
            st.info(
                "If this is the first run, the dashboard may need a moment to load the saved model, "
                "download the job dataset through kagglehub, and build the cached job embeddings."
            )
