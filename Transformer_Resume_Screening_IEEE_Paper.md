# Transformer-Based Resume Screening and Job Matching System Using Semantic Embeddings and Retrieval-Based Ranking

**Author:** `[Your Name]`  
**Department:** `[Your Department, Institute Name]`  
**Email:** `[your-email@example.com]`  
**Course / Project:** Honors ITM Mini Project  

**Note:** This document is written in a Markdown structure that closely follows the section flow of an IEEE-style research paper. You can now copy it into an IEEE Word or LaTeX template for final submission. The content below is grounded in the notebook `honors_ITM_miniproject .ipynb`, its saved outputs, and a small set of primary technical references.

## Abstract

Automated resume screening and job matching have become increasingly important because modern recruitment pipelines frequently involve large applicant pools, heterogeneous resume formats, and the need for faster shortlisting. Traditional keyword-based filtering systems are efficient but often fail to capture semantic similarity between a candidate profile and a job requirement, especially when equivalent skills are expressed using different lexical forms. This paper presents a Transformer-Based Resume Screening and Job Matching System that combines practical document processing, classical information retrieval, and modern semantic embedding methods for candidate-job retrieval. The implemented system first acquires engineering resumes in PDF format and a large collection of U.S. technology job postings. Resume text is extracted from PDF documents using PyMuPDF, normalized through a lightweight text-cleaning pipeline, and then matched against job descriptions using two approaches: a TF-IDF cosine-similarity baseline and a transformer-based semantic retrieval model built with `BAAI/bge-large-en-v1.5` through the Sentence-Transformers framework. The transformer stage encodes job descriptions and held-out resumes into dense vector representations and performs similarity-based ranking to produce top-k job matches for each resume.

The notebook implementation evaluates the retrieval pipeline on 24 held-out resumes against 22,000 job descriptions and reports `Hits@1 = 41.67%`, `Hits@3 = 58.33%`, `Hits@5 = 62.50%`, with an average top-1 cosine similarity of `0.7612`. In addition to these quantitative results, the observed sample matches indicate that the semantic embedding model retrieves role-relevant jobs such as electrical engineering, quality assurance, engineering management, and imaging engineering positions for corresponding resume profiles. The paper also discusses implementation details, dataset preparation, evaluation design, limitations of weak-label validation, privacy and fairness concerns in AI recruitment, and concrete extensions for building a production-grade explainable talent-matching platform. The study demonstrates that transformer-based semantic retrieval is a strong practical direction for resume screening systems, while also highlighting that robust deployment requires better supervision, fairness auditing, explainability, and human oversight.

## Keywords

Resume screening, job matching, transformer, semantic search, information retrieval, Sentence-Transformers, BGE, candidate ranking, recruitment analytics, natural language processing

## I. Introduction

Recruitment is fundamentally an information matching problem. Employers describe required skills, experience, qualifications, domain knowledge, and role expectations in job descriptions, while candidates communicate their capabilities through resumes and supporting documents. In theory, the recruitment process should identify the strongest alignment between job requirements and candidate profiles. In practice, this alignment is difficult to measure because resumes and job posts are unstructured, noisy, inconsistent, and highly variable in writing style.

Conventional screening systems often depend on exact keyword overlap. Although such systems are computationally efficient, they are brittle in real-world use. A candidate may describe "embedded systems design" while a job description asks for "firmware engineering." A resume may highlight "test automation" while the posting uses "quality assurance engineering." Human reviewers can recognize such semantic similarity, but simple lexical filters frequently cannot. This mismatch motivates the use of transformer-based language models that can represent meaning beyond surface-level words.

The notebook associated with this project addresses the problem by building an end-to-end resume-to-job retrieval pipeline. It starts with PDF engineering resumes and a technology job dataset, converts documents into machine-readable text, applies preprocessing, constructs a TF-IDF baseline, and then implements transformer-based semantic retrieval using a large embedding model. Finally, it evaluates ranked matches using a top-k hit-based heuristic and visualizes the outcome.

This work is meaningful for three reasons. First, it frames recruitment as a semantic retrieval task rather than a pure classification task. Second, it demonstrates how modern transformer embeddings can be applied in a practical notebook workflow with commonly used Python tools. Third, it exposes the methodological gaps that must be addressed before such systems can be responsibly deployed in real hiring pipelines.

The main contributions of this project are:

1. An end-to-end implementation for extracting and cleaning resume text from PDF documents and matching it against job descriptions.
2. A two-stage comparative design consisting of a classical TF-IDF baseline and a transformer-based semantic retrieval model.
3. A ranked retrieval pipeline that returns the top-`k` job matches for each resume.
4. An empirical evaluation based on held-out resumes, similarity analysis, and top-k hit rates.
5. A research-oriented discussion of limitations, fairness, privacy, explainability, and future improvements for AI-assisted recruitment.

## II. Background and Related Work

### A. Transformers in NLP

The transformer architecture introduced by Vaswani et al. replaced recurrence and convolution with self-attention, enabling highly parallel sequence modeling and stronger representation learning for language tasks [1]. This architecture became the foundation for a large family of pretrained language models and embedding systems used across retrieval, classification, summarization, and generation tasks.

### B. BERT and Bidirectional Contextual Representations

BERT demonstrated that deep bidirectional pretraining over large unlabeled corpora can generate transferable language representations that substantially improve downstream NLP performance [2]. BERT-style encoders are particularly relevant to resume screening because resumes and job descriptions contain contextual cues whose meaning depends on surrounding language. For example, the phrase "lead engineer" differs semantically from "engineering lead for sales operations," even though both share overlapping tokens.

### C. Sentence Embeddings and Semantic Search

While BERT is powerful, directly comparing every resume-job pair with cross-input encoding is computationally expensive for large-scale search. Sentence-BERT (SBERT) addressed this issue by using siamese and triplet structures to derive embeddings that can be compared efficiently with cosine similarity [3]. This is important for candidate screening because recruitment often requires retrieval over thousands or millions of documents, not only pairwise scoring of one candidate at a time.

### D. Text Embedding Evaluation

Muennighoff et al. introduced the Massive Text Embedding Benchmark (MTEB) to evaluate embedding models across multiple task families, demonstrating that text embedding quality should be assessed beyond a single benchmark or task type [4]. This broader view matters in recruitment because a useful talent-matching model must support retrieval, semantic similarity, clustering, and classification-like behavior under real-world language variability.

### E. BGE Embeddings

The notebook uses `BAAI/bge-large-en-v1.5`, a large English embedding model from the BGE family. The model card reports a `1024`-dimensional embedding size, `512` token sequence length, and strong MTEB retrieval performance, while the broader BGE/C-Pack work describes a family of embedding resources that achieve state-of-the-art benchmark results [5], [6]. These properties make the model a practical choice for semantic retrieval tasks like resume-job matching.

### F. AI in Recruitment

AI-based recruitment systems promise scalability and consistency, but they also raise concerns around fairness, proxy discrimination, privacy, transparency, and accountability. Recent literature on fairness in AI-driven recruitment emphasizes that biased historical data, weak labels, and opaque ranking systems can amplify inequity if not carefully audited and controlled [7]. Therefore, any technically successful matching system must also be evaluated from an ethical and socio-technical perspective.

## III. Problem Statement

The specific problem addressed in this project is:

> Given a resume and a large collection of job descriptions, automatically retrieve and rank the most relevant jobs based on the semantic similarity between candidate qualifications and role requirements.

This problem includes several practical sub-problems:

1. Resumes exist as PDFs and must first be converted into text.
2. Resume and job documents contain noisy formatting, inconsistent capitalization, punctuation artifacts, and non-uniform terminology.
3. Lexical keyword overlap is insufficient because equivalent skills may be expressed in different language.
4. Recruitment data rarely comes with perfectly labeled ground-truth pairs between resumes and jobs.
5. Any automated matching system must remain understandable, fair, and safe enough for human-in-the-loop use.

The objectives of this research are therefore:

1. To implement a reproducible resume-job matching pipeline.
2. To compare lexical matching with semantic embedding retrieval.
3. To measure top-k retrieval quality on held-out resumes.
4. To analyze observed notebook results and system behavior.
5. To discuss how such a system can be improved into a stronger research or production framework.

## IV. Dataset Description

### A. Resume Dataset

The notebook downloads the Kaggle **Resume Dataset** by Snehaan Bhawal [8]. According to the dataset page, it contains `2400+` resumes in both string and PDF forms across multiple categories such as HR, IT, Engineering, Finance, Healthcare, Banking, and others. The notebook specifically selects the `ENGINEERING` folder and processes resume PDFs from that category only.

The code path used in the notebook is:

```python
path_to_engineering_resume = os.path.join(path, "data", "data", "ENGINEERING")
```

This indicates that the experimental corpus is the engineering subset rather than the entire resume collection.

The notebook does not print the exact engineering resume count explicitly. However, because the later transformer experiment evaluates `24` test resumes using `train_test_split(..., test_size=0.2)`, the working engineering subset is approximately `120` resumes if the split followed the standard expected rounding for an 80/20 partition. This subset size is therefore reported here as an **inference from notebook behavior**, not as a directly printed count.

### B. Job Dataset

The notebook also downloads the Kaggle **U.S. Technology Jobs on Dice.com** dataset by PromptCloud [9]. The saved dataframe metadata shown in the notebook indicates that the loaded CSV contains `22,000` job records. Important fields include:

- `jobdescription`
- `jobtitle`
- `company`
- `joblocation_address`
- `employmenttype_jobstatus`
- `skills`
- `uniq_id`

The notebook reads:

```python
job_df = pd.read_csv(os.path.join(path2, 'dice_com-job_us_sample.csv'))
```

The output preview confirms a large and diverse set of technology roles such as automation test engineer, information security engineer, business solutions architect, Java developer, and DevOps engineer.

### C. Data Characteristics

The two datasets differ significantly in structure:

- Resume data is semi-structured, often containing headings, bullet lists, career summaries, education sections, and project descriptions.
- Job postings are long-form descriptions with corporate language, role summaries, requirements, and skill lists.
- Both datasets are noisy in different ways: resumes may have PDF extraction artifacts, while job descriptions may contain HTML remnants, crawl noise, or repetitive recruitment text.

These characteristics justify a semantic retrieval approach instead of a purely keyword-based one.

## V. System Architecture

The proposed system follows a retrieval-oriented architecture:

```text
Engineering Resume PDFs
    -> PDF Text Extraction (PyMuPDF)
    -> Text Cleaning / Normalization
    -> Resume Corpus

Dice Job CSV
    -> Job Description Selection
    -> Text Cleaning / Normalization
    -> Job Corpus

Branch 1: TF-IDF Baseline
    -> Sparse Vectorization
    -> Cosine Similarity
    -> Top-1 Best Match per Resume

Branch 2: Transformer Retrieval
    -> SentenceTransformer(BGE Large v1.5)
    -> Dense Embeddings
    -> Cosine Similarity Matrix
    -> Top-5 Ranked Jobs per Resume
    -> Hits@K + Similarity Analysis
```

This architecture is practical because it separates:

1. Document ingestion.
2. Text normalization.
3. Baseline lexical matching.
4. Semantic embedding retrieval.
5. Evaluation and visualization.

## VI. Methodology

### A. Resume Text Extraction from PDF

The notebook installs `pymupdf` and uses the `fitz` interface to open each PDF in the engineering resume folder. For every page in a document, the extracted text is appended into a single string and stored along with the original file name.

This is implemented as:

```python
with fitz.open(file_path) as doc:
    text = ""
    for page in doc:
        text += page.get_text()
```

Each resume is saved as a dictionary containing:

- `filename`
- `text`

These records are then converted into a Pandas dataframe named `engineering_resumes_df`.

This stage is essential because resumes are originally stored as PDFs, which are not directly suitable for vectorization or embedding.

### B. Text Preprocessing

The notebook defines a lightweight `clean_text()` function:

```python
def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = text.lower().strip()
    return text
```

This preprocessing performs three operations:

1. Collapses repeated whitespace into single spaces.
2. Removes punctuation and special characters.
3. Converts text to lowercase and trims surrounding whitespace.

The cleaned version of each resume is stored in:

```python
engineering_resumes_df['clean_text']
```

Job descriptions are also normalized using the same function:

```python
job_df['jobdescription'].fillna('').apply(clean_text)
```

This shared cleaning pipeline ensures that both document collections occupy a comparable textual space.

### C. TF-IDF Baseline

Before using a transformer, the notebook constructs a classical lexical baseline using `TfidfVectorizer(stop_words='english')`.

Given a term `t` in document `d`, TF-IDF can be expressed as:

\[
\text{TF-IDF}(t,d) = \text{TF}(t,d) \times \log\left(\frac{N}{DF(t)}\right)
\]

where:

- `TF(t,d)` is the term frequency of token `t` in document `d`
- `DF(t)` is the number of documents containing `t`
- `N` is the total number of documents

The notebook combines resume text and job descriptions into one corpus to learn a shared vocabulary:

```python
combined_texts = resume_texts + job_texts
tfidf_matrix = tfidf.fit_transform(combined_texts)
```

Then it splits the sparse matrix back into:

- `resume_tfidf`
- `job_tfidf`

Cosine similarity is computed as:

\[
\text{cosine}(x,y) = \frac{x \cdot y}{\|x\| \|y\|}
\]

The code retrieves the single most similar job for each resume:

```python
best_job_indices = np.argmax(similarity_matrix, axis=1)
best_scores = np.max(similarity_matrix, axis=1)
```

This baseline is useful because it provides a simple reference point. It is easy to implement and fast to compute, but it depends strongly on exact word overlap and cannot reliably capture synonymy, paraphrase, or deeper contextual similarity.

### D. Transformer-Based Semantic Retrieval

The core semantic model is loaded as:

```python
model = SentenceTransformer('BAAI/bge-large-en-v1.5')
```

This model is an embedding model from the BGE family and is used through the Sentence-Transformers interface. The notebook applies it in an **embedding retrieval** configuration:

1. Encode all job descriptions into dense vectors.
2. Encode held-out test resumes into dense vectors.
3. Compute cosine similarity between resume embeddings and job embeddings.
4. Retrieve the top-`k` jobs for each resume.

The relevant code is:

```python
job_embeddings = model.encode(job_descriptions, convert_to_tensor=True, show_progress_bar=True)
test_resume_embeddings = model.encode(test_resume_texts, convert_to_tensor=True, show_progress_bar=True)
cosine_scores = util.cos_sim(test_resume_embeddings, job_embeddings)
top_scores_tensor, top_indices_tensor = torch.topk(cosine_scores, k=top_k, dim=1)
```

This design turns the task into dense retrieval. Instead of matching documents only through overlapping tokens, the model maps semantically related text into nearby vector spaces.

### E. Train-Test Split

The notebook creates a held-out test set using:

```python
resume_train_df, resume_test_df = train_test_split(
    engineering_resumes_df, test_size=0.2, random_state=42
)
```

Important observations:

- The model is **not fine-tuned** on the resume dataset.
- The split is used only to separate resumes for evaluation.
- Job descriptions are encoded as the retrieval pool for all test resumes.
- The experiment is therefore best described as **zero-shot semantic retrieval using pretrained embeddings**.

This is an important methodological point. The notebook does not train a task-specific matching model. It instead tests whether a strong general-purpose embedding model can perform meaningful resume-job retrieval without supervision.

### F. Ranking and Top-k Retrieval

The notebook sets:

```python
top_k = 5
```

For every test resume, the system retrieves the five most similar job postings. A result dataframe is then created with:

- `Resume_Filename`
- `Rank`
- `Matched_Job_Title`
- `Similarity_Score`

This ranking-oriented design is realistic for recruitment because screening rarely needs only one answer. Recruiters often review a shortlist rather than a single predicted label.

### G. Evaluation Method

Because the notebook does not include gold-standard labeled job matches for every resume, it implements a weak-label proxy metric based on resume titles.

The code extracts keywords from the first line of resume text:

```python
resume_title = resume_row.text.split('\n')[0]
```

A small stopword list removes words such as:

- `sr`
- `senior`
- `junior`
- `lead`
- `staff`
- `intern`
- `technician`

Then the function keeps up to the first two meaningful words from the title and checks whether any of those keywords appear in retrieved job titles.

The hit function is:

\[
\text{Hits@K} =
\begin{cases}
1, & \text{if at least one relevant title appears in top-K} \\
0, & \text{otherwise}
\end{cases}
\]

The notebook reports:

- `Hits@1`
- `Hits@3`
- `Hits@5`
- average top-1 similarity score

This evaluation is useful for preliminary analysis, but it is not equivalent to human-annotated relevance judgments. It is therefore best interpreted as a **proxy retrieval metric**, not a final performance benchmark.

## VII. Implementation Details from the Notebook

### A. Execution Environment Clues

The saved notebook outputs indicate that the code was executed in a cloud environment consistent with Google Colab or a Kaggle-backed runtime:

- Resume dataset path: `/root/.cache/kagglehub/datasets/snehaanbhawal/resume-dataset/versions/1`
- Job dataset path: `/kaggle/input/us-technology-jobs-on-dicecom`

The notebook installs required packages inline:

```python
!pip install -q pymupdf
!pip install -q sentence-transformers
```

The model download log shows that `model.safetensors` for the embedding model is approximately `1.34 GB`, which is consistent with a large transformer embedding model.

### B. Libraries Used

The implementation relies on the following stack:

- `kagglehub` for dataset download
- `os` and `re` for file access and text cleanup
- `fitz` / `PyMuPDF` for PDF text extraction
- `pandas` for tabular processing
- `numpy` for numerical operations
- `scikit-learn` for TF-IDF and cosine similarity
- `sentence-transformers` for dense semantic embeddings
- `torch` for tensor operations and top-k retrieval
- `matplotlib` for plotting

### C. Notebook Cell Traceability

The notebook workflow can be traced cell-by-cell:

| Notebook Cell | Function |
|---|---|
| 0 | Download resume dataset |
| 1 | Download Dice job dataset |
| 2 | Point to engineering resume folder |
| 3 | Extract text from resume PDFs using PyMuPDF |
| 4 | Define and apply text cleaning |
| 5 | Load `dice_com-job_us_sample.csv` |
| 6 | Build TF-IDF baseline and show matched examples |
| 7 | Install Sentence-Transformers |
| 8 | Load `BAAI/bge-large-en-v1.5`, encode jobs and test resumes, retrieve top-5 matches |
| 9 | Compute `Hits@1`, `Hits@3`, `Hits@5`, and mean similarity |
| 10 | Plot similarity histogram and Hits@K bar chart |

This traceability is helpful for reproducibility and demonstrates that the paper narrative directly follows the notebook implementation rather than being a disconnected theoretical write-up.

## VIII. Experimental Setup

The observed experiment setup is summarized below.

| Item | Value / Configuration |
|---|---|
| Resume domain | Engineering resumes from Kaggle resume dataset |
| Job pool | Dice technology jobs dataset |
| Job descriptions encoded | 22,000 |
| Test resumes evaluated | 24 |
| Baseline | TF-IDF + cosine similarity |
| Transformer model | `BAAI/bge-large-en-v1.5` |
| Embedding interface | Sentence-Transformers |
| Similarity function | Cosine similarity |
| Ranking depth | Top-5 |
| Split | 80/20 with `random_state=42` |
| Evaluation | Hits@1, Hits@3, Hits@5, average top-1 similarity |

One detail worth noting is that the BGE model card recommends an instruction string for retrieval queries:

`Represent this sentence for searching relevant passages:`

The notebook does **not** prepend this instruction before encoding resume texts. That does not invalidate the experiment, but it represents an opportunity for improvement because instruction-tuned embedding models often perform better when used as intended by the model provider [6].

## IX. Results

### A. Observed Quantitative Results

The notebook explicitly prints the following evaluation summary:

| Metric | Value |
|---|---|
| Hits@1 | 41.67% |
| Hits@3 | 58.33% |
| Hits@5 | 62.50% |
| Average Top-1 Similarity Score | 0.7612 |

These values show a consistent increase from top-1 to top-5. This means that while the most highly ranked job is not always an obvious title match, relevant jobs increasingly appear within the short ranked list. For screening systems, this is practically useful because recruiters usually inspect multiple suggested openings rather than relying on a single automated decision.

### B. Sample TF-IDF Matches

The notebook displays several top TF-IDF examples after sorting by similarity score. Observed examples include:

| Resume | Matched Job Title | Similarity Score |
|---|---|---|
| `43752620.pdf` | Software Application/Database Developer | 0.424831 |
| `12472574.pdf` | Quality Assurance Analyst | 0.423670 |
| `37335325.pdf` | Lead Test Engineer | 0.403739 |
| `56691064.pdf` | GIS Analyst | 0.374374 |
| `28831378.pdf` | Electrical Engineer | 0.368923 |
| `17103000.pdf` | Electrical Engineer | 0.364446 |
| `96029688.pdf` | Maximo Developer | 0.348190 |
| `18753367.pdf` | Project Manager (Aircraft Design) | 0.345794 |
| `17043822.pdf` | Field Service Imaging Engineer Level 3 | 0.335975 |
| `22605864.pdf` | SCOM Administrator | 0.327458 |

These examples show that the baseline can capture some meaningful lexical overlap. For instance, quality-assurance and engineering-manager profiles can sometimes match reasonable positions. However, several pairings are only partially aligned, reflecting the known limitations of sparse lexical similarity.

### C. Sample Transformer Matches

The notebook also shows top-ranked transformer matches for held-out resumes. Observed examples include:

| Resume | Top-1 Transformer Match | Similarity Score |
|---|---|---|
| `30097175.pdf` | Senior Electrical Engineer (Board Design) | 0.765484 |
| `26456899.pdf` | Senior Electrical Engineer (Board Design) | 0.774710 |
| `81125166.pdf` | Engineering Manager | 0.741568 |
| `17103000.pdf` | Quality Assurance Engineer | 0.760443 |
| `14554542.pdf` | Cable Installer II | 0.708148 |
| `36517781.pdf` | Senior Controls Engineer-Technical Lead | 0.723211 |
| `60004873.pdf` | Composite Manufacturing Engineer | 0.697298 |
| `13264796.pdf` | Director of Engineering | 0.753384 |
| `17043822.pdf` | Field Service Imaging Engineer Level 3 | 0.753895 |
| `23497307.pdf` | Engineering Manager | 0.768262 |

Compared with the TF-IDF sample scores, the transformer scores lie in a much higher similarity range and appear more semantically coherent for role-centered matching.

### D. Visual Output

The notebook produces a two-panel plot that contains:

1. A histogram of top-1 transformer similarity scores.
2. A bar chart for `Hits@1`, `Hits@3`, and `Hits@5`.

The extracted image from the notebook is shown below:

![Notebook result figure](./resume_matching_results_from_notebook.png)

### E. Interpretation of the Results

The numerical and qualitative evidence suggests the following:

1. The semantic embedding model retrieves plausible job matches for many resumes without any task-specific fine-tuning.
2. The rise from `41.67%` at top-1 to `62.50%` at top-5 suggests that the model is better at shortlist generation than exact first-rank prediction.
3. The average top-1 similarity of `0.7612` indicates dense semantic closeness in the embedding space for the retrieved pairs.
4. Some mismatches remain because the evaluation task is hard, resumes are noisy, and the labels are heuristic rather than human-verified.

## X. Discussion

### A. Why the Transformer Approach Works Better

A TF-IDF system only understands words as weighted lexical units. If a resume says "automation scripting" and the job says "QA test engineering," the overlap may be low even when the role fit is strong. Dense transformer embeddings are designed to encode contextual semantics, enabling retrieval based on meaning rather than exact wording alone.

This is especially valuable in resume screening because:

- candidates use varied terminology for similar skills;
- resumes mix roles, projects, tools, and achievements in free text;
- job descriptions are verbose and often contain generic corporate phrasing;
- good matches are often semantic rather than lexical.

### B. Why the Results Are Still Imperfect

Even with a strong embedding model, perfect matching is unrealistic in this setup because:

1. The model was not fine-tuned on labeled recruitment pairs.
2. The engineering resume subset is compared against a very large and broad technology job pool.
3. The evaluation uses title keyword overlap rather than human relevance judgments.
4. Resume suitability involves more than semantic similarity, including location, experience level, salary, domain constraints, work authorization, and recency.

### C. Research Value of the Baseline

Including the TF-IDF baseline is methodologically important. It shows that:

- classical retrieval still provides a meaningful benchmark;
- semantic retrieval should be justified relative to a simpler baseline;
- some resumes are easy enough that lexical matching already works;
- the main value of the transformer model is in difficult semantic cases.

## XI. Limitations and Threats to Validity

This project is strong as a proof-of-concept, but several research limitations must be acknowledged.

### A. Weak Supervision

The notebook does not use ground-truth labeled resume-job pairs. Instead, it approximates relevance by checking whether keywords from the first line of the resume appear in retrieved job titles. This is a useful proxy for exploratory work, but it can produce both false positives and false negatives.

### B. Title Extraction Assumption

The first line of a resume is assumed to represent the candidate's title. That is often true, but not always. Some resumes begin with names, contact headers, or generic summaries.

### C. Domain Restriction

Only engineering resumes are used, while the job pool contains a wide variety of technology roles. This creates a domain imbalance that may penalize or distort observed matching quality.

### D. No Fine-Tuning

The embedding model is used out of the box. Domain-specific fine-tuning on recruitment pairs would likely improve ranking quality.

### E. No Structured Feature Modeling

The system relies entirely on text similarity. It does not explicitly encode:

- years of experience,
- education level,
- certifications,
- location preference,
- seniority,
- salary constraints,
- notice period,
- visa or eligibility constraints.

### F. Sequence Length Constraints

The BGE model card reports a `512` token sequence length for the model [6]. Long resumes or job descriptions may therefore be truncated or internally processed in ways that lose some information.

### G. Lack of Human Evaluation

No recruiter or domain expert review is included in the notebook. Therefore, actual hiring relevance remains only partially measured.

## XII. Ethical, Privacy, and Fairness Considerations

AI-based recruitment systems must be treated carefully because they operate in high-impact decision environments. Even an accurate semantic retrieval system can cause harm if it encodes historical bias, proxies for protected attributes, or opaque ranking logic.

Important concerns include:

### A. Bias Amplification

If the underlying resume corpus or job descriptions reflect biased labor-market patterns, the model may inherit and reproduce those patterns. For example, role descriptions may encode gendered or exclusionary language, while historical resume examples may underrepresent certain groups.

### B. Proxy Discrimination

Even if protected attributes such as gender, race, or age are removed, other textual cues can still act as proxies. Universities, career gaps, locations, or specific organizations may correlate with sensitive attributes.

### C. Privacy and Data Protection

Resumes contain personally identifiable information, employment histories, educational data, and sometimes phone numbers or addresses. Research and deployment systems should minimize collected data, anonymize where possible, and protect storage and access.

### D. Explainability

A ranking system should explain why a candidate and a job were matched. Recruiters need interpretable signals such as:

- matched skills,
- domain overlap,
- education alignment,
- experience similarity,
- missing requirements.

### E. Human Oversight

Automated matching should support decision-making, not fully replace it. Human review remains essential for fairness, compliance, and contextual judgment.

The fairness literature in AI recruitment strongly reinforces these concerns and argues for explicit auditing, bias metrics, and governance mechanisms [7].

## XIII. Future Work

This notebook can be extended into a much stronger research system or production prototype.

### A. Better Ground Truth

The most important improvement is to create labeled relevance pairs between resumes and jobs, or at least recruiter-validated top-k judgments. This would allow proper retrieval metrics such as:

- Precision@K
- Recall@K
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (NDCG)

### B. Instruction-Aware Embeddings

Because the BGE model family supports instruction-style retrieval usage, resumes and job queries should be encoded using the recommended instruction format to test whether ranking improves [6].

### C. Cross-Encoder Reranking

A strong practical architecture would use:

1. Dense retrieval to generate candidate jobs quickly.
2. A cross-encoder reranker to rescore the top retrieved pairs more accurately.

This is a common retrieval pattern because dense search provides efficiency and reranking provides precision.

### D. Structured Information Extraction

Resume screening can be improved by extracting structured entities such as:

- skills,
- tools,
- programming languages,
- certifications,
- job titles,
- years of experience,
- degrees,
- industries.

These structured features can be combined with semantic text embeddings for hybrid scoring.

### E. Hybrid Retrieval

Instead of choosing between TF-IDF and dense retrieval, the system could combine both:

\[
\text{Final Score} = \alpha \cdot \text{Dense Similarity} + \beta \cdot \text{Lexical Similarity} + \gamma \cdot \text{Structured Match}
\]

This hybrid approach is often more robust because exact keyword overlap still matters for tools, certifications, and role-specific jargon.

### F. Resume and Job Summarization

Long resumes and job descriptions can be compressed into role-relevant summaries before matching, reducing noise while keeping salient signals.

### G. Fairness Auditing

Any serious deployment should include:

- bias evaluation across demographic groups when legally and ethically appropriate,
- proxy detection,
- adverse-impact analysis,
- explainability reporting,
- audit logs,
- human override mechanisms.

### H. Multilingual and Domain-Specific Expansion

The system currently focuses on English engineering resumes. Future versions could support:

- multilingual resumes,
- non-engineering sectors,
- domain-specific taxonomies for healthcare, finance, law, or manufacturing,
- geographic and regulatory constraints.

## XIV. Conclusion

This paper presented a detailed study of a transformer-based resume screening and job matching system implemented in the notebook `honors_ITM_miniproject .ipynb`. The pipeline begins with PDF-based engineering resumes and a large collection of technology job descriptions, then performs text extraction, normalization, baseline lexical matching, transformer-based semantic retrieval, top-k ranking, and evaluation.

The observed notebook results show that the semantic model is capable of producing practically useful shortlist-style retrieval behavior, with `Hits@1 = 41.67%`, `Hits@3 = 58.33%`, `Hits@5 = 62.50%`, and an average top-1 similarity score of `0.7612` on held-out resumes. Qualitative examples further suggest that the transformer model retrieves job roles that are meaningfully aligned with candidate profiles across electrical engineering, quality assurance, engineering leadership, and related technology functions.

At the same time, the study also makes clear that research-grade or production-grade recruitment AI cannot depend on semantic similarity alone. Better labels, domain fine-tuning, hybrid retrieval, structured feature extraction, explainability, privacy controls, and fairness auditing are necessary for reliable deployment. Therefore, the project should be viewed as a successful and instructive proof-of-concept demonstrating the value of transformer-based semantic retrieval for recruitment, while also identifying the next steps required to transform it into a robust, trustworthy, and ethically responsible hiring-support system.

## Appendix A. Reproducibility Notes

To reproduce the current notebook pipeline:

1. Download the two datasets through `kagglehub`.
2. Extract only the `ENGINEERING` resume PDF folder.
3. Parse PDFs with PyMuPDF.
4. Clean resume and job text with the notebook regex-based normalizer.
5. Build the TF-IDF baseline for qualitative comparison.
6. Load `BAAI/bge-large-en-v1.5` through Sentence-Transformers.
7. Split resumes 80/20 using `random_state=42`.
8. Encode all job descriptions and the held-out test resumes.
9. Compute cosine similarity, retrieve top-5 jobs, and evaluate Hits@K.
10. Generate the histogram and bar chart.

## Appendix B. Suggested IEEE Paper Metadata for Final Submission

You can replace the placeholder author block at the top with:

- your full name,
- department,
- institute,
- city and country,
- email address,
- guide/faculty name if required by your department.

If your faculty requires strict IEEE conference formatting, paste this content into:

- the IEEE Word conference template, or
- a LaTeX `IEEEtran` conference template.

## References

[1] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, and I. Polosukhin, "Attention Is All You Need," arXiv:1706.03762, 2017. Available: https://arxiv.org/abs/1706.03762

[2] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," arXiv:1810.04805, 2018. Available: https://arxiv.org/abs/1810.04805

[3] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks," in *Proceedings of EMNLP-IJCNLP*, 2019, pp. 3982-3992. Available: https://aclanthology.org/D19-1410/

[4] N. Muennighoff, N. Tazi, L. Magne, and N. Reimers, "MTEB: Massive Text Embedding Benchmark," arXiv:2210.07316, 2022. Available: https://arxiv.org/abs/2210.07316

[5] S. Xiao, Z. Liu, P. Zhang, N. Muennighoff, D. Lian, and J.-Y. Nie, "C-Pack: Packed Resources For General Chinese Embeddings," arXiv:2309.07597, 2023. Available: https://arxiv.org/abs/2309.07597

[6] BAAI, "`bge-large-en-v1.5` Model Card," Hugging Face. Available: https://huggingface.co/BAAI/bge-large-en-v1.5

[7] D. F. Mujtaba and N. R. Mahapatra, "Fairness in AI-Driven Recruitment: Challenges, Metrics, Methods, and Future Directions," arXiv:2405.19699, 2024. Available: https://arxiv.org/abs/2405.19699

[8] S. Bhawal, "Resume Dataset," Kaggle. Available: https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset

[9] PromptCloud, "U.S. Technology Jobs on Dice.com," Kaggle. Available: https://www.kaggle.com/datasets/PromptCloudHQ/us-technology-jobs-on-dicecom
