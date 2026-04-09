# Presentation Preparation: Implementation Walkthrough for `honors_ITM_miniproject .ipynb`

## 1. One-Line Project Summary

This project builds a **Transformer-Based Resume Screening and Job Matching System** that reads engineering resumes, converts them from PDF to text, compares them with technology job descriptions, and returns the most relevant jobs using both a **TF-IDF baseline** and a **transformer-based semantic matching model**.

## 2. How to Introduce the Project

You can start with this:

> My project is about automating resume screening and job matching using NLP.  
> The main idea is to take resumes and job descriptions, convert them into machine-readable text, and then use similarity-based techniques to find the best job match for each resume.  
> I first implemented a traditional TF-IDF approach as a baseline, and then I used a transformer embedding model, `BAAI/bge-large-en-v1.5`, for semantic matching.  
> Finally, I evaluated the system using top-k hit metrics and similarity scores.

## 3. Presentation Flow

For your presentation, explain the notebook in this order:

1. Problem statement
2. Data collection
3. Resume text extraction
4. Text preprocessing
5. TF-IDF baseline
6. Transformer-based semantic retrieval
7. Ranking and evaluation
8. Results and interpretation
9. Limitations and future work

## 4. Step-by-Step Notebook Explanation

## Step 1. Import `kagglehub` and Download the Resume Dataset

### What we did

In the first notebook cell, we downloaded the resume dataset using `kagglehub`.

### What to say

> In the first step, I downloaded a resume dataset from Kaggle.  
> This dataset contains resumes from multiple domains, but in this project I focused only on the **engineering** resumes because my matching system was tested on technical job roles.

### Why this step matters

- We need real resume data to test the system.
- Using a dataset gives the project practical value.
- Restricting to engineering resumes makes the experiment more domain-focused.

## Step 2. Download the Dice Technology Jobs Dataset

### What we did

In the second notebook cell, we downloaded a large job posting dataset from Dice.com through Kaggle.

### What to say

> In the second step, I downloaded a technology job dataset from Dice.com.  
> This dataset contains job titles, job descriptions, companies, locations, and skills.  
> It acts as the job pool against which the resumes are matched.

### Important point

The notebook output shows that this dataset contains about **22,000** job records.

### Why this step matters

- A resume screening system needs a pool of jobs to match against.
- The larger the job pool, the more realistic the retrieval problem becomes.

## Step 3. Select the Engineering Resume Folder

### What we did

We set the path to the `ENGINEERING` folder from the downloaded resume dataset.

### What to say

> After downloading the dataset, I specifically selected the engineering resume folder.  
> This ensured that the experiment stayed aligned with technology and engineering job descriptions.

### Why this step matters

- It reduces domain mismatch.
- It makes the experiment more focused and interpretable.

## Step 4. Install `PyMuPDF` and Extract Text from PDF Resumes

### What we did

We installed `pymupdf`, used `fitz` to open every PDF resume, extracted text page by page, and stored the results in a dataframe.

### What to say

> Resumes in the dataset were stored as PDF files, so before doing NLP I had to convert them into text.  
> I used the PyMuPDF library to read each PDF and extract the text from all pages.  
> Then I stored the file name and extracted text in a Pandas dataframe.

### What the code is doing in simple words

- Open each PDF
- Read every page
- Join all text into one string
- Store:
  - resume file name
  - full resume text

### Why this step matters

- ML models cannot directly process PDFs.
- Text extraction is the first practical preprocessing stage.

### If faculty asks: Why PyMuPDF?

You can say:

> I used PyMuPDF because it is fast, lightweight, and works well for extracting text from PDF files compared to many basic PDF readers.

## Step 5. Clean the Extracted Text

### What we did

We defined a `clean_text()` function that:

- removes extra spaces
- removes special characters
- converts text to lowercase

Then we applied it to resume text.

### What to say

> After extraction, the resume text contained irregular spaces, punctuation noise, and formatting artifacts.  
> So I cleaned the text by removing special characters, collapsing repeated whitespace, and converting everything to lowercase.  
> This normalization step improves consistency before vectorization and similarity calculation.

### Why this step matters

- Reduces text noise
- Improves matching quality
- Makes different documents comparable

### If faculty asks: Why lowercase everything?

You can say:

> Lowercasing helps treat words like `Engineer` and `engineer` as the same token, which improves consistency in text processing.

## Step 6. Load the Job Dataset into a DataFrame

### What we did

We loaded the Dice job CSV into `job_df` and displayed sample records using `head()`.

### What to say

> Next, I loaded the technology jobs dataset into a dataframe.  
> This allowed me to inspect the available columns such as job title, job description, company, location, and required skills.

### Why this step matters

- Helps us understand the structure of job postings
- Confirms the dataset loaded correctly
- Identifies the `jobdescription` field as the main matching text

## Step 7. Build the TF-IDF Baseline

### What we did

We used:

- `TfidfVectorizer`
- cosine similarity

to match resumes with jobs based on lexical overlap.

### What to say

> Before using a transformer model, I first created a baseline using TF-IDF.  
> TF-IDF converts text into numerical vectors based on word importance.  
> Then I used cosine similarity to compare each resume with all job descriptions.  
> For each resume, I selected the job with the highest similarity score.

### Explain TF-IDF simply

> TF-IDF gives high importance to words that are common inside one document but not too common across all documents.  
> So it helps identify words that are more meaningful for matching.

### Explain cosine similarity simply

> Cosine similarity measures how close two text vectors are.  
> A higher cosine score means the resume and the job description are more similar.

### What this step produced

- A matched job title for each resume
- A similarity score
- A dataframe of sample resume-job matches

### Why this step matters

- It provides a traditional NLP baseline
- It helps compare lexical matching with semantic matching

### Important limitation to mention

> TF-IDF mainly captures keyword overlap.  
> It does not understand semantic similarity very well.  
> For example, it may fail when the resume and job use different words for similar skills.

## Step 8. Install `sentence-transformers`

### What we did

We installed the `sentence-transformers` package so we could use a pretrained transformer embedding model.

### What to say

> After building the baseline, I moved to the transformer-based approach.  
> For that, I installed the Sentence-Transformers library, which provides pretrained models for semantic text embeddings.

### Why this step matters

- Needed for modern semantic retrieval
- Enables meaning-based matching instead of only keyword overlap

## Step 9. Split the Resume Data into Train and Test Sets

### What we did

We used:

```python
train_test_split(..., test_size=0.2, random_state=42)
```

### What to say

> To evaluate the system properly, I split the resume data into training and test sets using an 80-20 split.  
> Even though I did not fine-tune the transformer model, this split was useful for evaluating the system on unseen resumes.

### Important clarification

This is not a training pipeline in the deep learning sense.  
The transformer model was **pretrained already** and used directly for inference.

### Best way to explain it

> The train-test split was mainly used to separate the resumes used for evaluation.  
> The model itself was not trained from scratch in my notebook.

## Step 10. Load the Transformer Model

### What we did

We loaded:

```python
SentenceTransformer('BAAI/bge-large-en-v1.5')
```

### What to say

> For semantic matching, I used the pretrained transformer embedding model `BAAI/bge-large-en-v1.5`.  
> This model converts text into dense vector embeddings that capture semantic meaning, not just exact word overlap.

### Why this model matters

- Better semantic understanding than TF-IDF
- Good retrieval performance
- Suitable for comparing resumes and job descriptions

### If faculty asks: Why use a transformer?

You can say:

> A transformer can capture contextual meaning.  
> So even if the resume and job description use different vocabulary, the model can still identify that they are semantically related.

## Step 11. Encode All Job Descriptions into Embeddings

### What we did

We encoded all job descriptions into dense vectors using the transformer model.

### What to say

> Once the model was loaded, I first converted all job descriptions into embeddings.  
> This is efficient because the job pool can be encoded once and then reused for matching multiple resumes.

### Why this step matters

- Makes retrieval efficient
- Converts the job pool into vector form
- Allows fast similarity computation

## Step 12. Encode the Test Resumes into Embeddings

### What we did

We encoded the cleaned test resume texts into dense vectors.

### What to say

> After encoding the job descriptions, I encoded the unseen test resumes using the same transformer model.  
> This ensured that both resumes and jobs were represented in the same embedding space.

### Why this step matters

- Resume vectors and job vectors must be comparable
- Both need to lie in the same semantic embedding space

## Step 13. Compute Cosine Similarity Between Resume Embeddings and Job Embeddings

### What we did

We used:

```python
util.cos_sim(test_resume_embeddings, job_embeddings)
```

### What to say

> Once both resumes and jobs were converted into embeddings, I computed cosine similarity between each test resume and all job descriptions.  
> This created a similarity matrix, where each score represented how semantically close a resume was to a job posting.

### Why this step matters

- It is the core matching step of the system
- Higher score means stronger semantic alignment

## Step 14. Retrieve the Top-5 Matching Jobs

### What we did

We used `torch.topk()` to retrieve the top 5 jobs for each resume.

### What to say

> Instead of returning only one job, I retrieved the top 5 most similar jobs for each resume.  
> This is more realistic because in actual recruitment systems, we usually want a ranked shortlist rather than a single prediction.

### Why top-5 is useful

- Gives multiple relevant options
- Better for recruiter review
- Helps calculate Hits@K metrics

## Step 15. Create a Result DataFrame

### What we did

We created `results_df` containing:

- resume filename
- match rank
- matched job title
- similarity score

### What to say

> After retrieval, I stored the results in a dataframe so I could inspect the top matches for each resume in a structured format.

### Why this step matters

- Makes result interpretation easier
- Useful for presentation and debugging

## Step 16. Design an Evaluation Heuristic

### What we did

Since the dataset did not have perfect ground-truth labels, we built a heuristic evaluation method:

- extract keywords from the resume title
- compare them with retrieved job titles
- calculate Hits@1, Hits@3, and Hits@5

### What to say

> Since the dataset did not provide labeled correct matches for every resume, I designed a heuristic evaluation approach.  
> I extracted keywords from the first line of the resume, treated it as the candidate role title, and checked whether similar role keywords appeared in the retrieved job titles.

### Explain Hits@K simply

> Hits@K measures whether at least one relevant job appears in the top K retrieved results.  
> So:
> - Hits@1 means the first result is relevant
> - Hits@3 means at least one of the top 3 is relevant
> - Hits@5 means at least one of the top 5 is relevant

### Very important honesty point

Say this clearly:

> This is a proxy evaluation, not a perfect ground-truth benchmark.  
> It gives a practical estimate of system performance, but human annotation would be better for final evaluation.

## Step 17. Report the Final Results

### Notebook results

The notebook reports:

- **Hits@1 = 41.67\%**
- **Hits@3 = 58.33\%**
- **Hits@5 = 62.50\%**
- **Average Similarity Score = 0.7612**

### What to say

> The final results show that the transformer-based model performed reasonably well for shortlist generation.  
> The hit rate increased from top 1 to top 5, which means the correct or relevant job was often present in the shortlist even when it was not ranked first.

### What the results mean

- Top-1 is decent but not perfect
- Top-5 is stronger and more useful for a practical recommendation system
- The model works better as a shortlist generator than as a strict one-shot classifier

## Step 18. Visualize the Results

### What we did

We plotted:

- histogram of similarity scores
- bar chart of Hits@1, Hits@3, Hits@5

### What to say

> To make the results easier to interpret, I visualized the similarity score distribution and the hit rates.  
> The histogram shows how strongly the model matched resumes and jobs, while the bar chart clearly shows performance improvement as K increases.

### Why visualization matters

- Makes the evaluation easier to explain
- Improves presentation quality
- Gives a clearer picture of system behavior

## 5. How to Explain the Complete Pipeline in 1 Minute

Use this short version:

> First, I downloaded engineering resumes and technology job descriptions from Kaggle.  
> Then I extracted text from PDF resumes using PyMuPDF and cleaned the text.  
> After that, I created a TF-IDF baseline with cosine similarity for keyword-based matching.  
> Then I used the transformer model `BAAI/bge-large-en-v1.5` to generate semantic embeddings for resumes and jobs.  
> I computed cosine similarity between them, retrieved the top 5 job matches, and evaluated the results using Hits@1, Hits@3, and Hits@5.  
> The final results showed that the transformer model was effective for semantic shortlist generation.

## 6. How to Explain the Complete Pipeline in 3 Minutes

Use this medium version:

> The implementation starts by collecting two datasets: engineering resumes and technology job postings.  
> The resumes are stored as PDFs, so I used PyMuPDF to extract text from them.  
> Then I cleaned both resume text and job descriptions by removing extra spaces, punctuation, and converting text to lowercase.  
> I first built a TF-IDF baseline so I could compare traditional lexical matching with a modern semantic approach.  
> After that, I loaded the transformer embedding model `BAAI/bge-large-en-v1.5`.  
> I encoded all job descriptions into dense vectors and also encoded the test resumes into the same embedding space.  
> Then I computed cosine similarity between each resume and all jobs, and I retrieved the top 5 most similar jobs.  
> Because there was no exact ground-truth label dataset, I created a heuristic evaluation method using resume title keywords and computed Hits@1, Hits@3, and Hits@5.  
> The results showed 41.67\% at Hits@1 and 62.50\% at Hits@5, which indicates that the transformer model is useful for generating relevant shortlists.

## 7. What Makes This Implementation Strong

You can say these points confidently:

- It is an end-to-end pipeline, not just theory
- It handles real PDF resumes
- It includes both baseline and advanced models
- It uses semantic retrieval, not only keyword overlap
- It evaluates the system with measurable metrics
- It also visualizes the final performance

## 8. What Limitations You Should Honestly Mention

Do not avoid limitations. Faculty usually likes honest analysis.

Say this:

> This implementation has some limitations.  
> First, the evaluation is heuristic because I did not have human-labeled ground-truth resume-job pairs.  
> Second, the transformer model was used as a pretrained model and was not fine-tuned on recruitment-specific data.  
> Third, the system uses only text similarity and does not explicitly model years of experience, salary, location, or certifications.  
> So the system is a strong proof-of-concept, but not yet a production-ready hiring solution.

## 9. Future Work You Can Mention

Say something like:

> In future work, I would improve this system by collecting labeled resume-job pairs, fine-tuning the model on recruitment data, adding structured skill extraction, combining TF-IDF with dense embeddings in a hybrid model, and introducing fairness and explainability modules.

## 10. Viva / Faculty Questions You May Get

## Q1. Why did you use TF-IDF first if the main model is a transformer?

**Answer:**

> TF-IDF serves as a baseline.  
> It helps show the difference between lexical matching and semantic matching.  
> Without a baseline, it would be harder to justify the benefit of the transformer model.

## Q2. Why did you choose `BAAI/bge-large-en-v1.5`?

**Answer:**

> I chose it because it is a strong semantic embedding model designed for retrieval tasks.  
> Since my task is resume-to-job retrieval, a dense embedding model is more suitable than a plain keyword matcher.

## Q3. Is this model trained in your notebook?

**Answer:**

> No, the model is pretrained.  
> In my notebook, I used it for semantic embedding and retrieval.  
> I did not fine-tune it on a labeled recruitment dataset.

## Q4. Why use cosine similarity?

**Answer:**

> Cosine similarity is widely used for comparing text vectors because it measures directional similarity regardless of absolute vector magnitude.  
> It is simple, effective, and commonly used in retrieval systems.

## Q5. What is the difference between TF-IDF and transformer embeddings?

**Answer:**

> TF-IDF captures keyword importance and exact lexical overlap.  
> Transformer embeddings capture contextual semantic meaning, so they are better when similar ideas are expressed using different words.

## Q6. Why did Hits@K improve when K increased?

**Answer:**

> Because the model often places relevant jobs within the shortlist even if the most relevant one is not always ranked first.  
> So the system works better as a recommendation or shortlist tool.

## Q7. Is this enough for real company hiring?

**Answer:**

> Not yet.  
> It is a proof-of-concept and research implementation.  
> A real system would need labeled data, bias checks, privacy protection, explainability, and human oversight.

## Q8. What is the biggest limitation of your current evaluation?

**Answer:**

> The biggest limitation is that I used a heuristic based on title keywords instead of human-annotated ground truth.  
> So the reported metrics are useful but not perfect.

## 11. Best Way to End the Presentation

Use this ending:

> To conclude, this project shows that transformer-based semantic retrieval can be effectively used for resume screening and job matching.  
> Compared to traditional keyword-based matching, the transformer approach is better at capturing semantic similarity and generating relevant shortlists.  
> Although the current implementation still has evaluation and deployment limitations, it demonstrates a strong practical foundation for AI-assisted recruitment systems.

## 12. Final Presentation Tips

- Do not read code line by line
- Explain the purpose of each step
- Keep connecting every step back to the problem statement
- Mention both strengths and limitations
- Be very clear that TF-IDF is the baseline and the transformer model is the main contribution
- When explaining the results, focus on what the metrics mean in practice

## 13. Super Short Emergency Version

If you get nervous, use this:

> I built a resume-job matching pipeline using two methods: TF-IDF and a transformer model.  
> First, I downloaded engineering resumes and technology job descriptions.  
> Then I extracted text from PDF resumes, cleaned the text, and created a TF-IDF baseline.  
> After that, I used `BAAI/bge-large-en-v1.5` to create semantic embeddings, compared resumes and jobs using cosine similarity, and retrieved the top 5 matches.  
> Finally, I evaluated the results using Hits@1, Hits@3, and Hits@5, and the transformer model performed well for shortlist generation.

