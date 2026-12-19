# ReproBot: GitHub Issue Triage & Autonomous Reproduction Agent

## 1. Project Overview

### 1.1 Problem Statement
Software maintainers spend a disproportionate amount of time triaging incoming GitHub issues—filtering out spam, requesting missing environment details from reporters, identifying duplicate bug reports phrased in different words, and manually setting up local environments to verify whether a reported bug actually reproduces.

### 1.2 Proposed Solution (Zero-ML Hybrid NLP + Agentic Architecture)
**ReproBot** is an industry-aligned, zero-training Natural Language Processing and Agentic AI assistant that automates front-line issue triage and bug verification. Instead of training custom supervised classifiers from scratch or blindly calling an expensive coding agent on every message, ReproBot separates concerns into two coordinated layers orchestrated by a **LangGraph** state machine:

1. **Layer 1 — NLP Triage & Hybrid Retrieval (Zero Model Training):** Combines classical deterministic NLP preprocessing (Markdown/traceback segmentation, tokenization, lemmatization, and TF-IDF vectorization) with **Zero-Shot Structured Schema Extraction** (via `Pydantic` + LLM Structured Outputs) and **Hybrid Duplicate Detection** (TF-IDF lexical similarity + pre-trained dense semantic embeddings). This filters spam, checks report completeness, and catches both exact and paraphrased duplicates before any sandbox execution occurs.
2. **Layer 2 — Agentic Reproduction & NLI Verification Loop:** Invoked *only* for valid, complete, non-duplicate bug reports. Using **Model Context Protocol (MCP)** file-inspection tools, the agent reads the repository, writes a minimal reproduction script, executes it inside an isolated sandbox, and runs a **Natural Language Inference (NLI) Log Critic** to verify whether the captured terminal error semantically entails the user's reported symptom.

### 1.3 Local Prototype ("Glass-Box") Strategy
Because a semester capstone does not require a live public repository receiving external traffic, ReproBot runs locally as an interactive **Streamlit GitHub Issue Simulator** connected to a local **mock buggy Python codebase** (`demo_app/`) via an MCP-compatible repository interface. The UI exposes every intermediate NLP transformation, hybrid similarity score, state transition, and NLI verification verdict live on screen so evaluators can inspect the entire pipeline transparently.

---

## 2. System Architecture

```text
+-----------------------------------------------------------------------+
|                 Streamlit UI ("Glass-Box" Simulator)                  |
|      [Issue Title]   [Issue Body]   [Quick-Fill Demo Scenarios]       |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|                LANGGRAPH STATE MACHINE ORCHESTRATOR                   |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|             LAYER 1: ZERO-ML NLP & HYBRID RETRIEVAL LAYER             |
|  1. Discourse & Noise Segmentation: Separate prose vs. stack traces   |
|  2. Classical NLP Normalization: Tokenization, stopwords, lemmas      |
|  3. Zero-Shot Pydantic Extraction: Intent, OS, version, steps, error  |
|  4. Pragmatic Completeness Gate: Flag missing mandatory bug slots     |
|  5. Hybrid Duplicate Search: TF-IDF + Dense Embeddings (RRF Fusion)   |
+-----------------------------------+-----------------------------------+
                                    |
        +---------------------------+---------------------------+
        | (Spam / Non-Bug           | (Incomplete               | (Valid, Complete,
        |  or Duplicate)            |  Bug Report)              |  Unique Bug)
        v                           v                           v
 [Early Exit & Auto-Label]   [AI Assist Drafter]     [LAYER 2: REPRO AGENT]
  - Apply spam/duplicate      - Draft targeted        1. Read repo via MCP
    label & link issue          clarifying questions  2. Generate repro script
  - 0 Sandbox Execution         (`needs-info`)        3. Run in Docker/Subprocess
                                                      4. NLI Log-to-Symptom Check
                                                      5. Self-correct (max 3x)
                                                      6. Post Verified Summary
```

---

## 3. Core NLP Pipeline (Zero ML Training)

This pipeline anchors the project in rigorous Natural Language Processing techniques without requiring dataset labeling or supervised model training.

### 3.1 Discourse Segmentation & Text Preprocessing
Raw GitHub issues mix conversational descriptions, Markdown formatting, URLs, and raw error tracebacks. Layer 1 processes incoming text in five transparent steps:
1. **Discourse Segmentation:** Regex rules extract fenced code blocks (` ``` `) and Python/system tracebacks into a dedicated `raw_trace` field so error tokens are preserved intact while narrative prose is cleaned separately.
2. **Noise & Markdown Stripping:** Removes URLs, HTML tags, and Markdown syntax (`**`, `##`, `>`).
3. **Lowercasing & Tokenization:** Splits narrative text into normalized tokens using `NLTK` or regex tokenizer.
4. **Stopword Filtering:** Removes high-frequency filler words while preserving domain-relevant negation words (`not`, `never`, `no`, `without`) critical to bug semantics.
5. **Lemmatization:** Reduces inflected words to base dictionary forms (e.g., `crashing`, `crashed` $\rightarrow$ `crash`).

### 3.2 Zero-Shot Structured Constraint Extraction (Pydantic)
Instead of training a `scikit-learn` classifier, ReproBot uses **Schema-Constrained Zero-Shot Extraction** (`Pydantic` + `google-genai` structured outputs) to simultaneously classify the issue and extract structured NLP slots in a single deterministic JSON object:

* `issue_category`: `Literal["bug", "enhancement", "question", "spam"]`
* `os_environment`: `Optional[str]` (e.g., `"Linux Ubuntu 22.04"`, `"Windows 11"`)
* `runtime_or_app_version`: `Optional[str]` (e.g., `"Python 3.11"`, `"v2.1.0"`)
* `steps_to_reproduce`: `list[str]` (extracted action sequence or input arguments)
* `expected_behavior`: `Optional[str]`
* `actual_behavior`: `Optional[str]` (the core symptom used later for NLI verification)
* `extracted_error_signal`: `Optional[str]` (e.g., `"ZeroDivisionError"`, `"ValueError"`)

### 3.3 Pragmatic Completeness Gate (`needs-info`)
If `issue_category == "bug"`, a deterministic rule engine inspects the extracted `Pydantic` fields to evaluate whether the report contains enough information to reproduce the failure (requiring at least an input/step trigger plus either an `actual_behavior` or `extracted_error_signal`). If critical slots are missing, the graph routes to the **AI Assist Drafter** and applies the `needs-info` label.

### 3.4 Hybrid Duplicate Issue Detection (Lexical + Dense Semantic)
Pure TF-IDF catches exact error names (`ZeroDivisionError`) but misses paraphrased bug descriptions (*"crashes when denominator is zero"* vs. *"unhandled division by zero"*). ReproBot solves this using **Hybrid Retrieval** without training any model:

1. **Lexical Similarity ($\text{Sim}_{\text{lex}}$):** Computes **TF-IDF** vectors over lemmatized issue text and measures **Cosine Similarity**:
   $$\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \log\left(\frac{N}{1 + \text{DF}(t)}\right)$$
   $$\text{Sim}_{\text{lex}}(\vec{A}, \vec{B}) = \frac{\vec{A} \cdot \vec{B}}{\|\vec{A}\| \|\vec{B}\|}$$
2. **Dense Semantic Similarity ($\text{Sim}_{\text{sem}}$):** Encodes the raw issue title and body using a pre-trained embedding model (e.g., Gemini Embedding API or local `all-MiniLM-L6-v2` via `sentence-transformers`) and computes cosine similarity against pre-computed embeddings of `past_issues.json`.
3. **Hybrid Score Fusion:** Combines both signals using a weighted linear blend (or **Reciprocal Rank Fusion**):
   $$S_{\text{hybrid}}(A, B) = \alpha \cdot \text{Sim}_{\text{sem}}(\vec{E}_A, \vec{E}_B) + (1 - \alpha) \cdot \text{Sim}_{\text{lex}}(\vec{T}_A, \vec{T}_B)$$
   *(Default $\alpha = 0.65$ to prioritize semantic meaning while boosting exact error-code matches.)*

If $S_{\text{hybrid}} \ge 0.78$, the issue is flagged as `duplicate` and linked to the matching historical issue ID.

---

## 4. Agentic Reproduction & NLI Verification Layer

### 4.1 AI Assist for Incomplete Reports
When Layer 1 routes an issue as `needs-info`, a lightweight prompt receives the missing `Pydantic` fields and drafts a concise, polite maintainer reply requesting only the missing details (e.g., sample inputs, expected output, or runtime version).

### 4.2 Bounded Reproduction Loop (`LangGraph` + `MCP`)
When an issue passes all Layer 1 gates as a valid, complete, unique bug, LangGraph enters a bounded **Plan $\rightarrow$ Execute $\rightarrow$ Observe $\rightarrow$ Verify** cycle (maximum $3$ iterations):

1. **Repository Context Gathering (MCP Tool):** The agent invokes a standardized **Model Context Protocol (MCP)** filesystem/GitHub server tool (`list_repo_files`, `read_file`) to inspect `demo_app/` (or a target GitHub repository) and locate the relevant functions.
2. **Minimal Script Synthesis:** The LLM generates a standalone Python script (`temp_repro.py`) that imports the target module and executes the minimal input trigger described in the issue.
3. **Sandboxed Execution:** Executes `temp_repro.py` inside an isolated **Docker container** (with `--network none` and `--read-only` mount) or via `subprocess.run(..., timeout=5)` for lightweight local demos, capturing `returncode`, `stdout`, and `stderr`.
4. **NLI Log-to-Symptom Critic (Preventing False Positives):**
   * Simply seeing a Python crash does *not* prove the user's bug was reproduced—the agent itself might have written a buggy script that failed with an `ImportError`, `SyntaxError`, or wrong argument type (`TypeError`).
   * An **NLI Verification Node** compares the captured sandbox `stderr`/`stdout` against the user's extracted `actual_behavior` and `expected_behavior`:
     * **`ENTAILS` (Match):** The sandbox output reproduces the exact exception or wrong return value reported by the user $\rightarrow$ transition to **`CONFIRMED`**.
     * **`CONTRADICTS / AGENT_ERROR`:** The failure stems from the agent's script setup or triggers an unrelated error $\rightarrow$ feed the traceback back into the generator node for self-correction (up to $3$ attempts).
     * **`NEUTRAL / NOT_REPRODUCED`:** The code executes cleanly without triggering the reported bug after $3$ attempts $\rightarrow$ transition to **`UNCONFIRMED`**.
5. **Triage Summary Generation:** Outputs a structured Markdown report containing applied labels, extracted NLP slots, hybrid duplicate scores, the minimal reproduction script, and the verified terminal output.

---

## 5. Datasets & Benchmarks (Zero-Shot Evaluation Only)

Because ReproBot requires **zero model training**, public datasets are used strictly as **held-out evaluation benchmarks** to report quantitative metrics in your capstone thesis, while a curated local dataset powers the instant live demo.

| Dataset Name | Role in ReproBot (Zero Training) | Size & Contents | Source / Access |
| :--- | :--- | :--- | :--- |
| **NLBSE Issue Report Benchmark** | Evaluate zero-shot `Pydantic` classification Precision, Recall, and Macro-$F_1$. | Sampled 200-issue test set (`bug`, `enhancement`, `question`). | GitHub / NLBSE Workshop Benchmark |
| **Mozilla / Eclipse Duplicate Bug Pairs** | Benchmark Hybrid Retrieval ($\text{TF-IDF} + \text{Embeddings}$) Recall@3 and MRR. | 200 duplicate & non-duplicate issue pairs including paraphrases. | Zenodo / MSR Benchmark Repositories |
| **SWE-bench Lite (Python Subset)** | Optional real-world test cases to validate reproduction script generation & NLI critic. | 20–30 curated Python bug descriptions with ground-truth error traces. | Hugging Face (`princeton-nlp/SWE-bench_Lite`) |
| **Local `past_issues.json` + `demo_app/`** | Powers deterministic, sub-second live demonstration in the Streamlit UI. | 15 historical issues + 3 small Python files with 4 seeded bugs. | Created locally in your repository |

---

## 6. Project Structure & Setup

### 6.1 Folder Structure
```text
reprobot/
├── app.py                        # Streamlit "Glass-Box" UI & GitHub Issue Simulator
├── requirements.txt              # Project dependencies
├── .env.example                  # Template for API keys
├── .env                          # API keys (GEMINI_API_KEY)
├── data/
│   ├── past_issues.json          # 15 curated historical issues
│   └── eval_benchmark.json       # Held-out sample issues for capstone metrics
├── nlp_layer/
│   ├── __init__.py
│   ├── preprocessor.py           # Discourse segmentation, cleaning, tokenization, lemmas
│   ├── schema_extractor.py       # Zero-shot Pydantic issue classifier & slot extractor
│   ├── completeness.py           # Deterministic missing-slot gate (`needs-info`)
│   └── hybrid_retriever.py       # TF-IDF + Dense Embedding fusion duplicate detector
├── agent_layer/
│   ├── __init__.py
│   ├── graph.py                  # LangGraph state definition, nodes, and conditional edges
│   ├── mcp_repo_server.py        # MCP tool server exposing `demo_app/` safely
│   ├── repro_runner.py           # Docker / subprocess sandbox executor with timeout
│   ├── nli_verifier.py           # NLI Critic checking sandbox logs vs. reported symptom
│   └── comment_drafter.py        # Generates clarifying questions & final triage summaries
├── evaluation/
│   ├── __init__.py
│   └── run_benchmark.py          # Computes F1, Recall@3, and NLI Verification Precision
└── demo_app/                     # Mock repository with 4 intentional bugs
    ├── __init__.py
    ├── calculator.py             # Bug 1: Unhandled ZeroDivisionError in divide()
    ├── pricing.py                # Bug 2: Negative total price when discount > 100%
    ├── user_auth.py              # Bug 3: AttributeError when username is None/whitespace
    └── date_utils.py             # Bug 4: Off-by-one leap year validation bug
```

### 6.2 Running the Application
To run the Streamlit Glass-Box simulator:
```bash
streamlit run app.py
```

To run the capstone benchmark evaluation:
```bash
python evaluation/run_benchmark.py
```

---

## 7. Live Demonstration Script (5 Test Cases)

| Test Case | Sample Input | Layer 1 NLP Behavior | Layer 2 Agent & NLI Behavior |
| :--- | :--- | :--- | :--- |
| **1. Spam / Noise** | `"Earn $5000 daily with crypto!! Click http://spam.link"` | Zero-shot schema classifies as `spam`. | **Early Exit** ($0$ sandbox runs; demonstrates cost & latency control). |
| **2. Incomplete Bug** | `"The pricing module gives wrong numbers sometimes."` | Classified as `bug`, but completeness gate detects missing inputs/expected output (`needs-info`). | AI Assist drafts 2 targeted questions requesting sample price/discount inputs. |
| **3. Paraphrased Duplicate** | `"Cart checkout turns into a minus balance if coupon exceeds 100 percent"` | TF-IDF score is low ($\approx 0.22$), but Dense Semantic score hits $\approx 0.89$ $\rightarrow$ Hybrid score crosses threshold (`duplicate`). | **Early Exit**; links original Issue #102 (*"apply_discount returns negative price when pct > 100"*). |
| **4. Confirmed Crash Bug** | `"Calling calculator.divide(10, 0) crashes with ZeroDivisionError instead of returning None."` | Classified as `bug`, passes completeness, unique ($< 0.35$ hybrid score). | Agent reads `calculator.py` via MCP, runs `temp_repro.py`, captures `ZeroDivisionError`, NLI Critic returns **`ENTAILS` $\rightarrow$ `CONFIRMED`**. |
| **5. Unreproducible / False Report** | `"user_auth.validate_username('alice_99') crashes with KeyError."` | Classified as `bug`, passes completeness, unique. | Agent runs `validate_username('alice_99')` (which succeeds without error); NLI Critic sees no `KeyError` after 3 retries $\rightarrow$ marks **`UNCONFIRMED`**. |

---

## 8. Verified Research Papers & Citations

1. **Kang, S., Yoon, J., & Yoo, S. (2023).** Large Language Models are Few-shot Testers: Exploring LLM-based General Bug Reproduction (LIBRO). *Proceedings of the 2023 IEEE/ACM 45th International Conference on Software Engineering (ICSE '23)*, 2312–2323. https://doi.org/10.1109/ICSE48619.2023.00194
2. **Yang, J., Jimenez, C. E., Wettig, A., Lieret, K., Yao, S., Narasimhan, K., & Press, O. (2024).** SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering. *Advances in Neural Information Processing Systems (NeurIPS '24)*. https://arxiv.org/abs/2405.15793
3. **Bouzenia, I., Devanbu, P., & Pradel, M. (2025).** RepairAgent: An Autonomous, LLM-Based Agent for Program Repair. *Proceedings of the 2025 IEEE/ACM 47th International Conference on Software Engineering (ICSE '25)*. https://doi.org/10.1109/ICSE55347.2025.00157
4. **Wang, X., Gao, P., Meng, X., Peng, C., Hu, R., Lin, Y., & Gao, C. (2025).** AEGIS: An Agent-based Framework for Bug Reproduction from Issue Descriptions. *Proceedings of the 33rd ACM International Conference on the Foundations of Software Engineering (FSE '25)*. https://doi.org/10.1145/3696630.3728557
5. **Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009).** Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. *Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR '09)*, 758–759. https://doi.org/10.1145/1571941.1572114
