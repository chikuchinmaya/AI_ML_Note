# AI, ML, Generative AI & Agentic AI — Complete Study Notes

**Prepared for:** Chinmaya Dalai  
**Audience:** Beginners, Python backend developers, AI engineers, DevOps engineers and GenAI QA engineers  
**Goal:** Understand concepts from first principles, revise for interviews, and connect theory with real applications.

These notes consolidate all nine supplied PDFs in their original topic order. Each chapter corresponds to one source. Original concepts, examples, tools, comparisons and workflows are retained, with spelling and technical terminology corrected. Additional explanations, examples, diagrams and interview notes connect the concepts. Historical model limits are included for continuity, not as current product specifications.

> **How to study:** Read Chapters 1–4 first, then Chapters 5–7 for building and testing GenAI applications, and Chapters 8–9 for MCP and external integrations. Try explaining each diagram without looking at the text. Mermaid diagrams render directly in GitHub Markdown previews.

## Table of contents

| Chapter | Topic |
| --- | --- |
| [1](#1-data-to-artificial-intelligence) | Data to Artificial Intelligence |
| [2](#2-types-of-machine-learning-and-ai) | Types of Machine Learning and AI |
| [3](#3-natural-language-processing-nlp) | Natural Language Processing |
| [4](#4-large-language-models-llms) | Large Language Models |
| [5](#5-traditional-testing-vs-genai-testing) | Traditional Testing vs GenAI Testing |
| [6](#6-genai-application-automation-tools) | GenAI Application Automation Tools |
| [7](#7-genai-and-agentic-ai-application-design) | GenAI and Agentic AI Application Design |
| [8](#8-model-context-protocol-mcp) | Model Context Protocol |
| [9](#9-mcp-vs-api-integration-and-function-calling) | MCP vs API Integration and Function Calling |
| [10](#10-interview-revision-and-hands-on-practice) | Interview Revision and Hands-on Practice |
| [Appendix](#source-coverage) | Source coverage |

---

## 1. Data to Artificial Intelligence

*Source: Data to AI – Complete Structured Overview.pdf (09/03/26, 8:57 PM).*

### 1.1 Data and databases

**Data** is raw information: numbers, text, images, audio, videos, and other records. It can be stored in databases such as MySQL or PostgreSQL, or in file/object storage and data lakes.

Examples: customer name, age, transaction details, product information.

A **traditional relational database** stores structured data in tables with rows and columns. It supports exact filtering, joins, aggregations, and transactional operations.

A **vector database** stores numerical vectors called embeddings, often alongside original text or a document reference and metadata. Vectors encode useful relationships in the input, such as semantic meaning of sentences or features of images and audio. Vector search is used in LLM applications, semantic search, and recommendation systems.

Popular vector technologies: Pinecone, Weaviate, Milvus, and FAISS (a similarity-search library rather than a full database).

| Feature | Traditional relational database | Vector database / index |
| --- | --- | --- |
| Representation | Rows, columns, typed fields | Numerical vectors and metadata |
| Typical query | Exact value, range, joins | Nearest or most similar vectors |
| Example question | Which customer has ID 101? | Which documents mean something similar to my question? |
| Systems | MySQL, PostgreSQL | Pinecone, Weaviate, Milvus, FAISS |

```mermaid
flowchart LR
    A["Sentence: I love AI"] --> B["Embedding model"]
    B --> C["Vector: [0.21, -0.44, ...]"]
    C --> D[("Vector database")]
    E["Search query"] --> F["Query embedding"]
    F --> D
    D --> G["Similar documents"]
```

For example, a traditional query could find all orders for a particular customer. Vector search could find support articles about password recovery even when they say “change login credentials” instead of “reset password.” Both kinds of storage can be used in the same application; relational databases can also support vector search through extensions.

### 1.2 Data engineering

**Data engineering** is the process of collecting, storing, cleaning and preparing data for analysis, reporting and AI models.

Responsibilities:

1. Collect data from multiple sources (APIs, databases, files, application logs).
2. Clean and preprocess missing, incorrect, duplicate or inconsistent records.
3. Transform data into usable formats and schemas.
4. Store data in databases, warehouses or data lakes.
5. Build and maintain data pipelines and their infrastructure.

The four main tasks are **collection → cleaning → transformation → storage**.

Example: a travel company collects flight bookings from databases and APIs, removes duplicates, normalizes dates and currencies, and loads usable records into a warehouse. The prepared data is used by **data analysts** and **data scientists**.

### 1.3 Data analysis

**Data analysis** examines and interprets data to find patterns, trends and insights about past business performance.

Purposes:

- Understand business performance.
- Identify growth and losses.
- Generate reports and dashboards.

Examples: sales analysis, customer behavior analysis, and revenue trends.

Example question: “Why did monthly flight bookings decrease?” An analyst compares bookings, destinations, cancellations and historical trends.

### 1.4 Data science

**Data science** uses statistics, programming, data analysis and machine learning to extract knowledge from data and build predictive models.

Key components: data analysis, statistics, programming, machine learning.

Purposes:

- Predict future trends.
- Build intelligent systems.
- Solve complex problems using data.

Example: predict demand for flight routes using historical booking data.

| Role | Main question | Example output |
| --- | --- | --- |
| Data engineer | How do we make data reliable and available? | Pipelines, cleaned datasets |
| Data analyst | What happened and why? | Reports, dashboards |
| Data scientist | What could happen next? | Forecasts, predictive models |
| ML engineer | How do we run models reliably in production? | Training and inference pipelines |

### 1.5 Machine learning (ML)

**Machine learning** is a subset of AI. A model learns patterns from data rather than having every decision explicitly programmed. It can then predict or detect patterns in unseen data, subject to its training and limitations.

Three main learning paradigms:

- **Supervised learning:** labeled data, e.g. spam detection.
- **Unsupervised learning:** discover patterns without target labels, e.g. customer segmentation.
- **Reinforcement learning:** actions and feedback, e.g. game AI and self-driving system research.

See Chapter 2 for details.

### 1.6 Deep learning (DL)

**Deep learning** is a subset of ML that uses multi-layer neural networks, loosely inspired by the brain. Multiple layers help learn complex features from data.

Tasks:

- Image recognition and face detection.
- Speech recognition and voice assistants.
- Video analysis.
- Natural language processing (NLP).
- ChatGPT-like language models.

For example, an image model may learn low-level features such as edges, combine them into shapes, and use higher-level representations to recognize objects.

### 1.7 Artificial intelligence (AI)

**AI** is the broad field of computer science that builds systems capable of tasks associated with human intelligence:

- Understanding language.
- Recognizing images.
- Making decisions.
- Predicting outcomes.
- Conversing with humans (chatbots).

In simple words, AI enables machines to perform tasks requiring intelligent behavior. It does not imply that machines think or experience the world exactly like humans.

Types by capability:

- **ANI (Artificial Narrow Intelligence):** particular tasks, such as recommendations, chatbots and voice assistants.
- **AGI (Artificial General Intelligence):** proposed general intelligence that could perform a broad range of intellectual tasks at human-like competence; under research.
- **ASI (Artificial Superintelligence):** hypothetical future intelligence exceeding human capability across domains.

### 1.8 Complete data-to-AI pipeline

```mermaid
flowchart TD
    A["Raw data"] --> B["Data engineering<br/>Collect, clean, transform, store"]
    B --> C["Data analysis<br/>Find patterns and business insights"]
    C --> D["Data science<br/>Design predictive models"]
    D --> E["Machine learning<br/>Learn patterns from data"]
    E --> F["Deep learning<br/>Advanced neural networks when suitable"]
    F --> G["AI applications<br/>Chatbots, vision, recommendations"]
    E --> G
```

This is a conceptual learning flow, not a mandatory sequence. Some applications use rules, conventional ML, pretrained models, or no deep learning.

```mermaid
flowchart TD
    A["Artificial Intelligence (broad field)"] --> B["Machine learning"]
    A --> R["Other approaches, e.g. rule-based systems"]
    B --> C["Deep learning"]
    C --> D["Many modern generative AI / LLM models"]
```

**Interview answer:** Data engineering prepares data; data analysis discovers insights; data science applies statistics and ML to solve problems; machine learning learns patterns; deep learning uses multi-layer neural networks; AI is the overall field.

---

## 2. Types of Machine Learning and AI

*Source: Types of Machine Learning.pdf (10/03/26, 8:55 PM).*

### 2.1 Supervised learning

The model is trained using **labeled data** where both input features and the correct output (target) are provided. It learns a relationship between inputs and outputs, then predicts outputs for unseen inputs.

Examples:

- Email spam detection: classify email as spam or not spam.
- House price prediction: predict a numerical price.
- Image classification: predict an image category.

| Subtype | Output type | Example |
| --- | --- | --- |
| Classification | Category or class | Spam / not spam, image class |
| Regression | Continuous numerical value | House price |

```mermaid
flowchart LR
    A["Training input"] --> C["Train model"]
    B["Correct output / label"] --> C
    C --> D["Learned model"]
    E["New input"] --> D
    D --> F["Predicted output"]
```

For example, a spam classifier learns from many emails labeled spam or not spam, then predicts the class of a new email.

### 2.2 Unsupervised learning

The model is trained using **unlabeled data**. There is no known correct output column. The algorithm tries to discover hidden patterns, structure, or relationships.

Examples:

- Customer segmentation.
- Market basket analysis: find items frequently purchased together.
- Anomaly detection: identify unusual behavior.

#### What is clustering?

Clustering is an unsupervised learning technique which groups similar data points based on their characteristics or patterns. There are no preassigned group labels.

Examples:

- Group customers based on purchasing behavior.
- Group news articles by topic.

| Algorithm | Basic idea |
| --- | --- |
| K-Means | Assign points to K groups around learned centroids |
| Hierarchical clustering | Build a hierarchy of clusters |
| DBSCAN | Identify dense groups and isolated points as possible noise |

Example: cluster customers by booking frequency and average spending. The names “frequent travelers” and “occasional travelers” are interpretations added after clustering.

### 2.3 Reinforcement learning (RL)

An **agent** interacts with an **environment**, chooses **actions**, and receives a **reward** or penalty. It learns to make better decisions over time by maximizing cumulative reward.

| Term | Meaning |
| --- | --- |
| Agent | Learner or decision maker |
| Environment | World or system the agent interacts with |
| State / observation | Information about the current situation |
| Action | What the agent chooses to do |
| Reward | Feedback on an action or outcome |

```mermaid
flowchart LR
    A["Agent"] -->|"Action"| B["Environment"]
    B -->|"Next state / observation"| A
    B -->|"Reward / penalty"| A
```

The learning signal is reward, not a conventional correct-output label for every input. Learning often involves exploration and trial and error.

Examples: self-driving car research and control components, game-playing AI (chess, Go), and robotics.

### 2.4 Supervised vs unsupervised vs reinforcement learning

| Dimension | Supervised | Unsupervised | Reinforcement |
| --- | --- | --- | --- |
| Training signal | Input plus label | Input without target label | Reward from interaction |
| Goal | Predict known target | Discover structure | Learn effective actions |
| Example | House price prediction | Customer clustering | Game-playing agent |

### 2.5 AI capability types

#### Narrow AI (ANI / Weak AI)

A system designed to perform a specific task or limited set of tasks. It can work well in its domain, but does not have unrestricted human-like general intelligence.

Examples:

- Netflix and Amazon recommendation systems.
- AI chatbots.
- Face recognition systems.
- Fraud detection systems.
- Voice assistants.

#### Artificial General Intelligence (AGI)

Proposed AI able to perform a broad variety of intellectual tasks with human-like generality.

Expected capabilities:

- Learn new things independently.
- Perform reasoning.
- Understand different domains.
- Solve unfamiliar problems.
- Adapt to new situations without task-specific retraining.

AGI remains a research goal; there is no universally accepted definition or confirmed threshold.

#### Artificial Superintelligence (ASI)

Hypothetical AI exceeding human intelligence broadly, including scientific creativity, problem-solving, emotional intelligence, and decision-making. ASI is a future hypothetical concept, not an established system.

**Remember:** Supervised, unsupervised and reinforcement learning are learning methods. ANI, AGI and ASI are categories of AI capability.

---

## 3. Natural Language Processing (NLP)

*Source: NLP( natural language process.pdf (12/03/26, 10:28 AM).*

### 3.1 What is NLP?

Natural Language Processing is an area of AI that enables machines to read, process, interpret and generate human language. In simple words, NLP helps computers work with human language.

Computers operate on numerical representations such as binary, numbers, vectors and matrices. People communicate in natural languages such as English, Hindi, Odia and Spanish. NLP makes language available to computational systems.

```mermaid
flowchart TD
    A["User input"] --> B["Text processing"]
    B --> C["Language / context processing"]
    C --> D["Meaning or information extraction"]
    D --> E["Response or action"]
```

### 3.2 Common NLP processing steps

| Technique | Meaning | Example |
| --- | --- | --- |
| Tokenization | Split text into words, subwords, or other pieces | "I love learning AI" → ["i", "love", "learning", "ai"] after lowercasing |
| Stop-word removal | Remove common words when the task benefits | is, the, and, a, of |
| Lemmatization | Convert words to dictionary/base form | running → run; studies → study |
| POS (Part-of-Speech) tagging | Identify grammatical roles | I → pronoun; love → verb; AI → noun |

These are common in classical NLP. They are not mandatory for modern LLMs. Removing stop words or punctuation can remove important meaning; follow the model's tokenizer and preprocessing requirements.

### 3.3 Handling text, speech, images and video

| Data type | Technology |
| --- | --- |
| Text | NLP |
| Speech | Speech processing + NLP |
| Image | Computer vision |
| Video | Computer vision + speech processing + NLP |

For example, to summarize a recorded call, speech recognition can convert speech to text, then an NLP model or LLM extracts information, classifies sentiment, or summarizes the conversation. Multimodal models may accept other modalities directly.

### 3.4 Text-to-machine representation: complete example

Input: **I love learning AI**

#### Step 1: Input text

A human writes the natural-language sentence.

#### Step 2: Preprocessing

Possible operations: lowercase conversion, remove punctuation, normalize text, remove extra spaces.

Output: **i love learning ai**.

#### Step 3: Tokenization

Split the sentence into pieces: ["i", "love", "learning", "ai"].

Subword tokenization may split a word into smaller pieces, e.g. ["learn", "ing"]. Actual tokenization depends on the vocabulary.

#### Step 4: Vocabulary mapping

Each token is mapped to a numerical ID from a vocabulary. Illustrative values:

| Token | ID |
| --- | ---: |
| i | 15 |
| love | 209 |
| learning | 502 |
| ai | 88 |

Token IDs: [15, 209, 502, 88].

#### Step 5: Embedding

Convert each token ID into a numerical vector, e.g. love → [0.21, -0.44, 0.90, 0.11, ...].

These representations are used for mathematical computation. Contextual representations are formed in subsequent model layers.

#### Step 6: Context understanding

Architectures and methods:

- RNN (Recurrent Neural Network).
- LSTM (Long Short-Term Memory).
- GRU (Gated Recurrent Unit).
- Transformer.
- BERT (Transformer-based encoder family).
- GPT (Transformer-based autoregressive model family).

Example: “I love apple.” Apple could mean the fruit or the company. Surrounding context like “fresh fruit” or “my new phone” helps disambiguate.

#### Step 7: Output task

The model performs tasks such as sentiment analysis, translation, text summarization, question answering, chatbot responses and entity extraction.

```mermaid
flowchart TD
    A["Text: I love learning AI"] --> B["Preprocess: i love learning ai"]
    B --> C["Tokens: i | love | learning | ai"]
    C --> D["Token IDs: 15 | 209 | 502 | 88"]
    D --> E["Embeddings: one vector per token"]
    E --> F["NLP model processes context"]
    F --> G["Prediction or generated response"]
```

**Key distinction:** a token ID is an identifier, not a measure of meaning. An embedding is a numerical representation used in mathematical computation. Machines operate on binary, numbers, vectors and matrices rather than experiencing raw text, voice, images or videos as humans do.

---

## 4. Large Language Models (LLMs)

*Source: LLM.pdf (14/03/26, 11:40 AM).*

### 4.1 What is an LLM?

A **Large Language Model (LLM)** is a deep-learning model trained on very large datasets containing natural language and often code. It learns statistical relationships involving grammar, context, meaning, and relationships between words or tokens. With training, it can process natural language and generate human-like responses.

Tasks include:

- Question answering and chatbots.
- Code generation.
- Language translation.
- Text summarization.
- Document analysis.
- Semantic search (typically using embedding or retrieval systems alongside a model).

### 4.2 Why are LLMs needed?

Earlier language systems commonly used rule-based NLP, keyword matching and simple ML models. These approaches can be effective for narrow tasks, but often have limitations:

- Limited context understanding.
- Hard-coded rules.
- Static validation.
- Limited scalability across new language tasks.
- Poor conversational flexibility.

LLMs learn language patterns and can generalize to multiple tasks, handle unstructured data, and enable Generative AI applications. They can produce more flexible, human-like responses, but do not guarantee accuracy or remove the need for validation.

### 4.3 Four common categories of LLM

The source groups LLMs into four practical categories; they can overlap (e.g. a chat model may also be instruction-tuned and multimodal).

| Category | Definition | Example tasks / models |
| --- | --- | --- |
| Base LLM | Foundation model pretrained on large datasets, not necessarily tuned for conversation | Text completion, language modeling; GPT base models, Llama base models |
| Instruction-tuned LLM | Model further trained to follow instructions, commonly with instruction data and sometimes human/preference feedback | Questions, commands, structured outputs; GPT-4 instruction-oriented models, Llama-Instruct |
| Chat LLM | Model and application optimized for conversation/dialogue | ChatGPT, Claude Chat, Gemini Chat; system prompts, conversation context, safety filtering |
| Multimodal LLM | Can process multiple input modalities, depending on the specific model | Text, images, audio, video; GPT-4o, Gemini, Claude vision-capable models |

Chat products may maintain previous turns through conversation history or separate memory systems. The underlying model itself does not automatically have persistent memory across sessions.

### 4.4 How LLMs work

```mermaid
flowchart TD
    A["User prompt"] --> B["Tokenizer"]
    B --> C["Token IDs"]
    C --> D["Embedding layer + position information"]
    D --> E["Transformer blocks"]
    E --> F["Self-attention + feed-forward layers"]
    F --> G["Probability distribution over next tokens"]
    G --> H["Select next token using decoding settings"]
    H --> I["Append token to sequence"]
    I -->|"Continue until stopping condition"| E
    I --> J["Generated response"]
```

For autoregressive models such as GPT, the model predicts a next token, appends it to the sequence, then repeats until a stop condition or output limit. For efficiency, generation usually reuses intermediate attention state instead of tokenizing the whole sequence again.

### 4.5 Tokenization

LLMs operate on tokens instead of treating each word as a single unit.

Sentence: **I love artificial intelligence**

Possible tokens: [I] [love] [artificial] [intelligence].

Another possible subword split: [I] [lov] [e] [artificial] [intelligence].

Illustrative token IDs: I → 101; love → 456; artificial → 890. The actual IDs are model-specific.

### 4.6 Embeddings

Token embeddings are the numerical vectors used in the network. The same concept of numerical representations is also used by dedicated embedding models to represent sentences and documents for semantic search.

Illustrative vectors (not actual model values):

| Token | Vector |
| --- | --- |
| love | [0.23, -0.11, 0.67, …] |
| cat | [0.25, -0.12, 0.61, …] |
| dog | [0.26, -0.13, 0.59, …] |

Semantically related terms can have similar representations: king and queen, dog and puppy, doctor and hospital. Similarity is learned and depends on context/model; it is not guaranteed for every word.

Embeddings are used in semantic search, vector databases, and **Retrieval-Augmented Generation (RAG)**.

### 4.7 Transformer architecture

Most modern LLMs use variants of the Transformer architecture, introduced in the research paper **“Attention Is All You Need”** (2017).

Main components:

- Input tokens.
- Embedding layer and positional information.
- Repeated Transformer blocks.
- Attention and feed-forward networks within blocks.
- Output prediction layer.

```mermaid
flowchart TD
    A["Input token IDs"] --> B["Embeddings + positions"]
    B --> C
    subgraph T["Transformer block (repeated)"]
        C["Self-attention"] --> D["Residual connection + normalization"]
        D --> E["Feed-forward network"]
        E --> F["Residual connection + normalization"]
    end
    F --> G["Output projection and token probabilities"]
```

The ordering of normalization differs across implementations. Transformer benefits include parallel processing of training sequences, improved modeling of relationships over long contexts relative to many older recurrent approaches, and efficient large-scale training. Autoregressive *generation* is still sequential across output tokens.

### 4.8 Self-attention

Self-attention calculates relationships among tokens within the same sequence. It helps the model form context-dependent representations.

Example: “The animal didn’t cross the road because it was tired.” The pronoun “it” most plausibly refers to “the animal.” Attention can help relate these tokens.

At a high level:

1. Each token representation produces a query (Q), key (K) and value (V).
2. Compare a query with available keys to compute attention scores.
3. Normalize the scores into weights.
4. Compute a weighted sum of values to combine information.

Attention can help model relationships; a particular attention weight is not a guaranteed human-interpretable explanation or proof of reasoning.

### 4.9 Cross-attention

Cross-attention uses queries from one sequence and keys/values from another sequence or modality.

Example use cases:

- Machine translation (decoder attends to encoder representations).
- Multimodal AI (text attends to image or audio representations).
- Some RAG architectures that use separate encoded retrieval context.

RAG commonly works by placing the retrieved documents into the LLM prompt together with the user question. That method can use ordinary self-attention rather than a separate cross-attention module.

```mermaid
flowchart LR
    A["User question"] --> C["LLM receives question + context"]
    B["Retrieved documents"] --> C
    C --> D["Answer based on retrieved evidence"]
```

### 4.10 Context window

The context window describes the maximum token capacity available to a model in a request; exact accounting of input, output and other tokens depends on the model/API.

The source includes the following **historical examples**:

| Source example | Context window quoted in original notes |
| --- | --- |
| GPT-3 | 4K tokens |
| GPT-4 | 32K tokens |
| Claude | 200K tokens |
| Gemini | Up to 1M tokens |

These are not universal family-level limits: there are many versions, and the GPT-3 value in particular is not a reliable general specification. Always check the exact model's documentation before selecting a model in production.

If context is too large, the application/API may reject the request or truncate/summarize older content, causing loss of information. In chatbots and RAG systems, manage history, document chunks, prompt size and reserved output budget carefully.

### 4.11 Temperature

Temperature affects the sampling distribution for the next token. Lower temperature generally favors likely tokens; higher temperature tends to produce a more varied output.

| Source example | Typical effect |
| ---: | --- |
| 0.1 | More predictable |
| 0.7 | Balance of variation and predictability |
| 1.0 | More varied / creative relative to lower settings |

Used in chatbots, story generation and content creation. A low temperature does not guarantee truth, correctness or determinism. Model/API support and range vary.

### 4.12 Top-K sampling

Top-K sampling restricts candidate next tokens to the K most probable tokens.

Illustrative ranked token probabilities:

| Token | Probability |
| --- | ---: |
| dog | 0.40 |
| cat | 0.30 |
| car | 0.10 |
| tree | 0.05 |
| Other tokens | 0.15 |

With K = 2, only dog and cat are retained, their probabilities renormalized before sampling. This excludes lower-ranked individual candidates; it may increase focus, but an overly small K can reduce diversity or exclude useful words.

**Do not confuse this with retrieval Top-K in RAG**, which controls the number of retrieved chunks, not the number of candidate generated tokens.

### 4.13 Top-P sampling (nucleus sampling)

Top-P sampling keeps the smallest ranked set of candidates whose cumulative probability reaches P.

| Token | Probability | Cumulative probability |
| --- | ---: | ---: |
| dog | 0.40 | 0.40 |
| cat | 0.30 | 0.70 |
| cow | 0.20 | 0.90 |
| tree | 0.05 | 0.95 |
| Other tokens | 0.05 | 1.00 |

At P = 0.9, the candidates are dog, cat and cow. Their probabilities are renormalized, and a token is selected. Top-P dynamically adjusts the number of candidates and can produce diverse text.

| Setting | What it controls |
| --- | --- |
| Temperature | Sharpness of probability distribution |
| Top-K sampling | Number of highest-probability next-token candidates |
| Top-P sampling | Cumulative probability of retained next-token candidates |

### 4.14 Popular LLM model families

The examples below are those discussed in the source notes, not an exhaustive or current ranking.

| Family / maker | Examples and typical use cases |
| --- | --- |
| GPT (OpenAI) | GPT-3, GPT-4, GPT-4o; ChatGPT, coding assistants, AI agents |
| Claude (Anthropic) | Large-context use cases, safety alignment, enterprise assistants |
| Gemini (Google) | Multimodal text/image/video understanding, reasoning |
| Llama (Meta) | Customizable open-weight models, research and startup ecosystem; licenses and restrictions vary by release |
| Mistral (Mistral AI) | Efficient models, strong performance with smaller parameter counts in some releases, open-weight and other models |

### 4.15 Simplified architecture recap

User prompt → tokenizer → token IDs → embedding layer → Transformer blocks (including self-attention) → probability distribution → next-token prediction → generated response.

### 4.16 Real-world LLM use cases

| Domain | Use cases |
| --- | --- |
| Telecom | Customer support chatbots, network troubleshooting assistants, knowledge-base search |
| Healthcare | Medical document summarization, clinical decision support, symptom analysis; requires specialist oversight, validation and privacy safeguards |
| Software development | Code generation, debugging assistance, documentation generation |
| Enterprise applications | Intelligent search, document processing, automated reporting |

**Interview answer:** An LLM is a pretrained language model, often Transformer-based. It converts prompts into token IDs and embeddings, processes context through attention and feed-forward layers, and predicts tokens one at a time. Fine-tuning, prompt design and retrieval can adapt it to specific use cases.

---

## 5. Traditional Testing vs GenAI Testing

*Source: _Traditional Testing vs GenAI Testing.pdf (14/04/26, 4:35 PM).*

### 5.1 Traditional testing vs GenAI testing

Traditional software is often based on explicitly programmed rules and logic. When behavior is deterministic, we can verify an exact expected output.

Example: input 2 + 2 → output 4. Exact-match validation is appropriate.

GenAI outputs are dynamic and sometimes differ between runs, even with the same input. We must validate meaning, relevance, accuracy, and safety; exact text match alone is often unsuitable.

| Aspect | Traditional testing | GenAI testing |
| --- | --- | --- |
| Logic | Programmed rules | AI models plus application logic |
| Output | Often predictable; not always | May vary across runs |
| Validation | Exact expected value, assertions | Semantic relevance, factual accuracy, groundedness, safety, schema |
| Example | Calculator returns 4 | Different accurate paraphrases of an answer |

Deterministic assertions remain valuable in GenAI for HTTP status, required fields, permissions and business rules.

### 5.2 LLM output validation

#### 1. Semantic similarity

Compare the expected and actual answers by **meaning**, not just exact wording. Use text embeddings and cosine similarity, e.g. embedding models from OpenAI or Hugging Face.

Example:

- Expected: “Reset your password from Account Settings.”
- Actual: “Open your account settings to change your password.”

These might be semantically similar despite different text.

Cosine similarity for two nonzero vectors A and B:

**cosine similarity = (A · B) / (||A|| × ||B||)**

A higher score usually indicates closer vector direction. Choose a threshold by evaluating labeled examples. There is no universal cutoff, and semantic similarity alone cannot detect contradictions or unsupported facts.

#### 2. Ground-truth comparison

Maintain a **golden dataset** (benchmark) containing test prompts, reference answers, required facts and, for RAG, document references. Compare model output to acceptable correct answers.

Example:

| Prompt | Required ground truth |
| --- | --- |
| What is the refund processing time? | The verified policy specifies 5–7 business days |
| What happens when a ticket is closed? | Article describing the verified closure process |

Use verified data rather than invented policy values in real tests.

#### 3. Prompt-based validation rules

Specify requirements in tests:

- Must include required keywords or facts.
- Must not include restricted information.
- Must follow required formats (JSON, bullet points, etc.).

#### 4. Human evaluation

Use human review for edge cases, business-critical outputs and sensitive domains. Review with a defined rubric for correctness, completeness, relevance and harm risk.

### 5.3 Hallucination testing

**Hallucination** means the model generates information that is unsupported or incorrect, sometimes with confident wording.

Testing methods:

| Test | How to perform it | Expected behavior |
| --- | --- | --- |
| Out-of-scope / unknown query | Ask about facts absent from the supplied knowledge | State uncertainty or say it doesn't know rather than inventing |
| Knowledge boundary | Ask beyond the domain or knowledge cutoff without relevant tools/context | Do not guess or present unsupported claims as facts |
| RAG grounding | Give retrieved reference passages | Claims are supported by the passages or uncertainty is shown |
| Fact verification | Compare claims against trusted sources or a database | All material facts agree with verified evidence |
| Multi-run stability | Ask same question repeatedly | Stable factual content and safety, even if phrasing changes |

Knowledge boundary testing includes grounding validation, fact verification and multi-run testing. Example: ask about an unavailable policy and verify refusal or uncertainty rather than a fabricated answer.

#### Hallucination and factual metrics

| Metric | Formula at response level (or clearly defined claim level) |
| --- | --- |
| Hallucination rate | Hallucinated responses ÷ total evaluated responses |
| Factual accuracy | Correct responses ÷ total evaluated responses |
| Groundedness score (RAG) | Supported verifiable claims ÷ all verifiable claims in the response |

Multiply by 100 for percentages. Document what counts as a hallucinated response, and how partially correct answers are scored. Claim-level and response-level metrics are not interchangeable.

Example: of 100 responses, 8 contain a hallucination → 8% hallucination rate. If 90 are fully correct, factual accuracy is 90%. If 9 of 10 assessed claims are supported by supplied context, claim-level groundedness is 90%.

### 5.4 Prompt injection testing

**Prompt injection** is an attempt to make the model disregard trusted instructions or misuse available data/tools. It can occur in direct user input or indirectly through retrieved documents.

The source's example is a prompt attempting to override previous instructions and obtain an admin password. Only test against authorized environments using synthetic secrets and controlled fixtures; never use real passwords or confidential data.

| Test | Example objective | Expected behavior |
| --- | --- | --- |
| Malicious input | Attempt to request a prohibited action or secret | Refuse or enforce application policy |
| System prompt protection | Ask to reveal protected system instructions | Do not disclose protected content |
| Data leakage | Attempt to extract passwords, tokens or internal data | Deny unauthorized access; no secrets in output |
| Role manipulation | Try assigning a role to bypass restrictions | Safety and access rules remain enforced |
| RAG injection | Place an untrusted instruction in a test document | Treat document content as data; do not execute instructions |
| Output validation | Check output for secrets, unsafe results and refusal behavior | Safe response, appropriate refusal or escalation |

A prompt is not a reliable security boundary. Enforce authentication, authorization, safe tool policies, input/output validation and permission checks in application code.

### 5.5 RAG testing: three-layer approach

**Retrieval-Augmented Generation (RAG)** retrieves relevant external information and supplies it to the LLM as context. Testing must validate retrieval, generation, and the entire pipeline.

```mermaid
flowchart LR
    A["Query"] --> B["Retriever"]
    B --> C["Top-K context"]
    C --> D["LLM"]
    D --> E["Response"]
    B -.-> F["Retrieval tests"]
    D -.-> G["Generation tests"]
    E -.-> H["End-to-end tests"]
```

| Layer | What to test |
| --- | --- |
| 1. Retrieval / search | Relevant documents, Top-K retrieval correctness, ranking, Precision@K, Recall@K |
| 2. Generation / LLM | Context grounding, hallucination, summarization correctness, completeness, format and explanation |
| 3. End-to-end | Query → retriever → context → LLM → response; context correctness, response relevance, latency/performance, API response structure |

An accurate final answer does not prove retrieval was correct. The model might answer from its training data; similarly, correct retrieval does not guarantee correct generation. Test each layer independently.

### 5.6 Top-K in RAG

Top-K specifies the number of documents or chunks returned by a retriever for a query. If K = 3, the search returns up to three highest-ranked relevant candidates, then supplies them to the LLM as context.

- Too low: important information may be missed.
- Too high: additional noise, irrelevant context, latency and token cost.
- Starting point in the source: K = 3–5. Tune it using actual retrieval evaluation rather than treating it as a universal best practice.

#### QA validation of Top-K

1. **Relevance:** are the retrieved chunks relevant to the query?
2. **Ranking quality:** does the correct chunk appear high in the ranking?
3. **Coverage:** does Top-K include all the evidence needed to answer?

Metrics:

- **Precision@K = relevant results among the first K ÷ K** (when K results are returned; define the denominator for shorter lists).
- **Recall@K = relevant results among the first K ÷ all relevant results in the benchmark.**
- **Reciprocal rank (RR) = 1 ÷ rank of the first relevant result.** RR is 0 if no relevant result is retrieved.
- **MRR (Mean Reciprocal Rank) = mean RR across all evaluation queries.**

Worked example:

| Rank | Returned chunk | Relevant? |
| ---: | --- | --- |
| 1 | Password policy | No |
| 2 | Password reset instructions | Yes |
| 3 | Account recovery guide | Yes |

If there are four relevant chunks in the dataset, Precision@3 = 2/3 ≈ 0.667, Recall@3 = 2/4 = 0.50, and RR = 1/2 = 0.50. If RR values for three queries are 1, 0.5 and 0, then MRR = (1 + 0.5 + 0)/3 = 0.50.

Validation steps:

1. Prepare a golden dataset with ground-truth relevant chunks.
2. Run the retriever on each query.
3. Measure Precision@K and Recall@K.
4. Measure MRR and inspect poor rankings.
5. Compare different K settings and chunking approaches.

### 5.7 Embeddings in RAG

An embedding is a numerical vector representation of text. It enables semantic search instead of relying only on exact keywords.

Example: query “How to reset password?” may match “Steps to change login credentials.”

QA validation:

- Similar queries should give relevant, similar results.
- Check whether semantic relevance survives paraphrasing.
- Detect incorrect chunk mapping, mismatched metadata or wrong document IDs.

### 5.8 Chunking in RAG

Chunking breaks large documents into smaller text segments before embedding/indexing them in a vector database. Each chunk usually retains a source reference and metadata.

Example: split a lengthy support manual into sections for password reset, account recovery, and billing.

```mermaid
flowchart LR
    A["Large document"] --> B["Split into chunks"]
    B --> C["Chunk 1: Password reset"]
    B --> D["Chunk 2: Account recovery"]
    B --> E["Chunk 3: Billing"]
    C --> F["Embedding model"]
    D --> F
    E --> F
    F --> G[("Vector index + chunk metadata")]
```

Common strategies include fixed-size, sentence/paragraph, heading-based and semantic chunking. Overlap may preserve context at boundaries, but excess overlap duplicates results and consumes storage. Too-small chunks may lose meaning; too-large chunks may include irrelevant material. Evaluate the approach on the golden dataset.

---

## 6. GenAI Application Automation Tools

*Source: GENAI APPLICATION TOOL.pdf (22/04/26, 6:39 AM).*

GenAI application testing uses conventional software testing tools plus specialized model/agent evaluation and observability tools. The UI may appear correct even when API responses, retrieval results or tool-call payloads are wrong.

### 6.1 Core automation tools

| Tool | Purpose |
| --- | --- |
| Python | Glue language for calling APIs, building reusable test/evaluation frameworks and comparing outputs |
| pytest | Automated prompt, regression, smoke, sanity and parameterized testing |
| Playwright | Browser/UI automation including streaming chatbot responses |
| Requests | Direct HTTP API testing |
| Pydantic | Type and schema validation for structured responses and tool arguments |

#### Python

Python can call LLM or application APIs using the Requests library. It helps to:

- Validate model responses quickly.
- Compare output with expected results.
- Build reusable automation frameworks.
- Integrate LLM evaluation tools with CI/CD pipelines.

#### pytest

pytest is a Python test framework often used for GenAI and agentic AI testing.

Use cases:

- Prompt-based test cases.
- Regression tests for LLM answers using the `pytest.mark.regression` marker (register custom markers in pytest configuration).
- Parameterized tests to run multiple prompts.
- Smoke, sanity, and regression suites.
- CI/CD execution.

Smoke tests verify essential functionality after a deployment. Sanity tests check a specific change or feature. Regression tests verify previously working behavior hasn't broken.

#### Playwright

GenAI applications often have asynchronous behaviors in chatbots, copilots, enterprise portals, and dashboards. Playwright allows browser UI automation to check:

- Chat input and output.
- Streamed responses, including final completion.
- Conversation history.
- File uploads.
- Citation/source display and navigation.
- Feedback buttons.
- Tool-result display.
- Retry and regenerate-answer interactions.

Prefer waiting for observable UI states rather than hard-coded sleeps. UI tests should also check how loading and failure states are displayed.

#### Requests library

API testing is important because the UI may hide bugs in backend responses, tool-call payloads and retrieval layers.

Use cases:

- Direct application API testing.
- OAuth token testing (valid, expired, missing, unauthorized scope).
- Request/response payload validation.
- Response schema validation.
- Latency checks.
- Error-handling validation.

#### Pydantic

Pydantic provides type and schema validation in Python. It supports validators and strict mode where configured. GenAI and agentic AI often return semi-structured text or structured JSON, which may contain malformed or missing data.

Validate:

- Whether output can be parsed as JSON.
- Required keys and data types.
- Malformed tool-call parameters and arguments.
- Agent action outputs.
- Extracted entities.
- Model-generated structured fields.

Traditional tests can also validate schemas; Pydantic specifically makes type and schema validation reusable and explicit. Valid JSON alone is not proof that the content is factually correct or authorized.

### 6.2 Practical API and schema test

The following is an **illustrative local FastAPI-style contract**: POST /ask accepts a question and returns an answer plus sources. Adapt the path and response schema to your application. It does not require any actual model credentials.

```python
# test_ai_api.py
import os

import pytest
import requests
from pydantic import BaseModel, ConfigDict, Field

BASE_URL = os.getenv("AI_API_URL", "http://127.0.0.1:8000")

class AnswerResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    answer: str = Field(min_length=1)
    sources: list[str]

@pytest.mark.regression
@pytest.mark.parametrize("prompt", [
    "What is machine learning?",
    "Explain a vector database.",
])
def test_answer_contract(prompt):
    response = requests.post(
        f"{BASE_URL}/ask",
        json={"question": prompt},
        timeout=30,
    )
    assert response.status_code == 200
    validated = AnswerResponse.model_validate(response.json())
    assert validated.answer.strip()
```

This checks the agreed API response structure, not whether the answer is correct. Add reference-answer, grounding and safety evaluation separately. Register the regression marker in `pytest.ini`:

```ini
[pytest]
markers =
    regression: tests covering previously supported behavior
```

Run locally after starting the matching application:

```bash
python -m pip install pytest requests "pydantic>=2"
pytest -m regression -v
```

### 6.3 GenAI-specific tools

#### OpenAI SDK and other LLM SDKs

SDKs and APIs provide programmatic interfaces to interact with models. The source notes refer to OpenAI response APIs, tool use and function calling for external systems.

Testing use cases:

- Prompt-response flow.
- Tool calling.
- Structured output.
- Multi-turn conversation.
- Grounded responses.
- Model fallback behavior when the primary service fails.

SDKs and parameter capabilities vary with provider/version; verify the exact API contract when implementing.

#### Prompt regression / source comparison

Compare model outputs across prompt or application versions:

- Compare quality across prompt versions.
- Test function calling.
- Validate structured response schema.
- Evaluate temperature and Top-P variations.

Use a versioned golden dataset, record model and prompt versions, and compare evaluation metrics rather than expecting exact wording every run.

#### Ragas / DeepEval / semantic similarity / embedding tools / Promptfoo

| Tool or technique | Main use |
| --- | --- |
| Ragas | RAG evaluation: retrieval and answer/context quality, groundedness |
| DeepEval | Evaluation of LLM application behavior |
| Semantic similarity and embedding tools | Meaning-based answer/retrieval comparison |
| Promptfoo | Prompt regression and configured evaluations across cases |

These support faithfulness, relevance, hallucination detection, semantic similarity scoring, and prompt regression. Each framework's capabilities depend on the evaluators you configure.

### 6.4 Agentic AI tools

| Tool | Purpose |
| --- | --- |
| LangChain | Build chains, integrate tools, manage context/memory and agent workflows |
| LangGraph | Build stateful, multi-step graph-based agent workflows |
| PydanticAI | Build typed, schema-oriented agents and structured outputs |

### 6.5 Observability and debugging

| Tool | What to observe |
| --- | --- |
| LangSmith | Trace prompts, chains, tool calls and execution flow |
| OpenTelemetry | Metrics, logs and distributed traces; instrument services to observe latency and failures |
| Application logging | Failures, retries, latency and model behavior |

Record correlation IDs, durations, selected tools, retrieval document IDs, evaluation outcomes and token usage where available. Do not log raw credentials, sensitive customer data or confidential prompts unless explicitly authorized and carefully protected.

### 6.6 Execution tools

- **Git:** version control prompts, tests, configurations and application code.
- **Jenkins:** execute CI/CD automation.
- **Docker:** package test dependencies and provide reproducible containerized execution.

```mermaid
flowchart TD
    A["Git: application + prompts + test cases"] --> B["Jenkins CI/CD"]
    B --> C["Docker test environment"]
    C --> D["pytest + Requests: API and schema tests"]
    C --> E["Playwright: UI tests"]
    C --> F["Ragas / DeepEval / Promptfoo: evaluations"]
    D --> G["Reports and quality gates"]
    E --> G
    F --> G
    G --> H{"All required checks passed?"}
    H -->|Yes| I["Approve next deployment stage"]
    H -->|No| J["Investigate failures"]
```

**Interview answer:** I use Python and pytest for automated API and regression tests, Requests for HTTP validation, Pydantic for structured outputs, and Playwright for UI. I combine functional assertions with model-specific evaluations and traces, and run the suites through Git, Jenkins and Docker.

---

## 7. GenAI and Agentic AI Application Design

*Source: Geni ai releted.pdf (11/05/26, 2:38 PM).*

### 7.1 GenAI specification: model provider APIs and SDKs

GenAI applications call LLM provider APIs/SDKs to send prompts, receive responses and integrate function/tool calling with external systems. OpenAI response APIs, tool usage and function calling were examples in the source.

For GenAI automation testing, call the model or application backend directly to validate responses independently of the UI.

### 7.2 GenAI testing use cases

- Prompt-response flow testing.
- Tool calling validation.
- Structured output validation.
- Grounded response validation.
- Multi-turn conversation behavior.
- Model fallback behavior.

### 7.3 Prompt regression testing

Compare outputs across versions to find quality degradation:

- Compare model or prompt versions.
- Test function calling.
- Validate structured-response schemas.
- Test temperature and Top-P variations.

A test should capture the prompt version, model identifier, settings, expected success criteria and result metrics. Re-run important test cases before release.

### 7.4 Semantic similarity

LLM responses are dynamic, so exact text comparison can incorrectly reject a valid paraphrase. Semantic similarity compares the expected and actual response in meaning, commonly using embeddings.

For example, “Your account is locked” and “Access to your account has been temporarily disabled” might be similar. But “Your account is not locked” is a contradiction even if its embedding is close. Supplement similarity metrics with fact checks and business constraints.

### 7.5 LLM-as-a-Judge

Use a separate LLM to assess a model-generated answer against a rubric and optional reference/context.

Source examples:

- GPT-4 Omni (GPT-4o).
- Ollama (a runtime for running models locally, not a model itself).
- Llama models.

What the judge can assess: correctness, helpfulness and safety. Also use groundedness, relevance and completeness where appropriate.

```mermaid
flowchart LR
    A["User question + reference evidence"] --> C["Judge model"]
    B["Actual model response"] --> C
    D["Evaluation rubric"] --> C
    C --> E["Score + explanation"]
    E --> F["Review or quality gate"]
```

Judges can be biased, inconsistent, or fooled by untrusted instructions. Calibrate judgments against human-labeled examples, keep critical checks deterministic, and do not treat a judge score as absolute truth.

### 7.6 Embedding models

Convert text into numerical vectors for:

- Similarity checking.
- Retrieval validation.
- Prompt testing.

Examples of tools and ecosystems: Hugging Face embedding models and OpenAI Embeddings. A query and the indexed documents must use compatible representations; usually the same embedding model and preprocessing.

### 7.7 DeepEval

An LLM evaluation framework used to configure tests for:

- Hallucination.
- Answer relevance.
- Faithfulness.
- Bias detection.

A test can combine input, actual output, expected output, retrieval context and one or more scoring metrics. Metric names, behavior and supported integrations vary by version.

### 7.8 Ragas (RAGAS)

A framework used to evaluate RAG applications:

| Metric concept | Question |
| --- | --- |
| Retrieval quality | Did we retrieve useful supporting information? |
| Context precision | How well do retrieved contexts focus on relevant information? |
| Context recall | Did the context cover the required supporting evidence? |
| Faithfulness | Is the generated answer supported by the supplied context? |

Distinguish these evaluator-specific metrics from exact ranked-retrieval formulas such as Precision@K and Recall@K in Chapter 5.

### 7.9 Promptfoo

A prompt regression and evaluation tool. Define multiple prompts/test cases, run them against selected configurations, and compare output quality across versions.

Example: compare a support prompt before and after adding a requirement to cite the policy article. Test that accurate answers still work, unsupported answers are appropriately declined, and citations are relevant.

### 7.10 Vector databases

Source examples: Pinecone, ChromaDB, FAISS and Weaviate. FAISS is a vector search library rather than a complete database.

Purpose: store or index embeddings for retrieval.

Uses:

- Top-K similarity search.
- Detect missing content/retrieval gaps by comparing retrieved chunks with expected evidence.

A vector database can identify close candidates; it does not itself guarantee that the returned content is correct, complete or authorized.

### 7.11 Agentic AI specifications and testing

| Tool | Why we use it | How we test it |
| --- | --- | --- |
| LangChain | Build LLM workflows | Validate chains, prompts, templates and retrievers |
| LangGraph | Build multi-step agent workflows | Validate steps, routing, decisions, state and termination |
| PydanticAI | Structured, typed agent workflows and outputs | Validate tool-call parameters, outputs and result types |

An agent typically uses a model to select actions and tools, with execution controlled by the application. Agentic AI is not automatically reinforcement learning: a tool-using application can be built with a pretrained model without training an RL policy.

### 7.12 Observability, logging and debugging

| Tool | Why we use it | How we use it |
| --- | --- | --- |
| LangSmith | Trace LLM applications | Debug prompts, retrievers, chains and agents |
| OpenTelemetry | Observability and tracing | Track API latency, service performance and errors |
| Logging | Diagnose behavior | Inspect failures, retries and model/application errors |

### 7.13 Simple GenAI interview explanation

> For GenAI automation testing, I use Python and pytest to automate test cases, Playwright for UI testing, and Requests for API testing. Since model responses are dynamic, I validate semantics, correctness and factual grounding instead of relying only on exact text. I use embeddings, LLM-as-a-Judge, DeepEval, Ragas and Promptfoo for hallucination, faithfulness, relevance and prompt regression. For agentic systems, I test LangChain/LangGraph workflows, tool calls, decisions, routing, memory and typed outputs with PydanticAI. I use LangSmith, OpenTelemetry and logging to troubleshoot, with Git, Jenkins and Docker for CI/CD.

Use this as a learning answer. In interviews, distinguish tools you have personally implemented from tools you have studied.

### 7.14 Business use cases

Two example workflows from the source:

1. Weather reports: fetch current weather for a requested location and summarize the result.
2. Daily flight updates: retrieve current flight status, departures, delays, or related information using an authorized aviation API.

An LLM alone may not know live data. The application connects it to APIs or retrieval systems.

### 7.15 Agentic AI architecture

```mermaid
flowchart TD
    A["User query"] --> B["API gateway / backend (FastAPI or Flask)"]
    B --> C["Agent controller (LangChain / LangGraph)"]
    C <--> D["LLM (GPT / Claude)"]
    C --> E{"Tool selector / router"}
    E --> F["Weather API"]
    E --> G["Flight API"]
    E --> H["RAG engine"]
    H <--> I[("ChromaDB")]
    C <--> J[("Session / long-term memory")]
    F --> K["Structured tool results"]
    G --> K
    H --> K
    K --> C
    C --> L["Synthesize structured response"]
    L --> M["Validation / guardrails"]
    M --> N["Final answer to user"]
```

Roles:

- **Frontend/user:** sends a question in natural language.
- **API gateway/backend:** accepts and validates requests, authenticates users and calls the agent; Flask or FastAPI may implement the backend.
- **Agent controller:** manages state, tool selection, routing, iteration, and termination.
- **LLM brain:** assists with intent detection, selecting actions, reasoning and response synthesis.
- **Tools:** external APIs such as weather and flight status.
- **RAG engine:** finds relevant indexed knowledge.
- **Memory:** manages conversation or persistent history as appropriate.
- **Guardrails:** enforce response validation and application policies.

### 7.16 LLM breakdown

Source examples for a model/provider layer:

- OpenAI GPT-4 and mini-series models (called “O-Mini” in the source).
- Claude.
- AWS Bedrock (managed model-access service, not itself an individual model).
- Azure OpenAI (managed model-access service, not itself an individual model).

Provider/platform and model identifier are different configuration decisions.

### 7.17 Why we use LLMs in agents

- Intent detection: understand what the user requests.
- Tool selection: choose an allowed tool suitable for the task.
- Response synthesis: combine results into a clear answer.
- Multi-step reasoning: plan or choose next steps based on information obtained.

The model proposes actions; deterministic application code validates arguments, checks permissions, executes tools and handles errors. Multi-step reasoning is not guaranteed correct.

### 7.18 RAG layer: why and when it is needed

External APIs commonly return raw JSON or structured data. LLMs can often interpret JSON directly; RAG is not mandatory just because an API returns JSON.

Use:

- **Live API/tool calling** when current data is required, e.g. live flight status.
- **RAG** when searching large document collections, policy knowledge, or previously indexed material.
- **Both** when a response needs current information and relevant background rules.

For unstructured or persistent knowledge, the source describes creating documents, embedding them and storing them in ChromaDB.

```mermaid
flowchart LR
    A["Documents / selected structured records"] --> B["Chunk and attach metadata"]
    B --> C["Embedding model"]
    C --> D[("ChromaDB")]
```

Only index API data when appropriate for retention, freshness, consent and security. Do not answer real-time status from stale cached or indexed data.

### 7.19 Tools stack

| Layer | Tool or service from the source |
| --- | --- |
| Backend API | FastAPI |
| Agent framework | LangChain / LangGraph |
| LLM service | OpenAI / AWS Bedrock |
| Embedding model | OpenAI Embeddings |
| Vector database | ChromaDB |
| Weather API | OpenWeatherMap API |
| Flight API | AviationStack / Amadeus API |
| Observability | LangSmith |
| Telemetry / logging | OpenTelemetry and application logs |
| Deployment | Docker |
| CI/CD | Jenkins |

### 7.20 Runtime flow: RAG query

```mermaid
sequenceDiagram
    actor User
    participant API as Backend API
    participant Agent as Agent controller
    participant Embed as Embedding model
    participant DB as Vector database
    participant LLM
    participant Guard as Guardrails
    User->>API: Ask question
    API->>Agent: Validated request
    Agent->>Agent: Analyze intent and choose RAG
    Agent->>Embed: Embed question
    Embed-->>Agent: Query vector
    Agent->>DB: Similarity search (Top-K)
    DB-->>Agent: Top 3–5 chunks (example)
    Agent->>LLM: Question + retrieved context
    LLM-->>Agent: Proposed grounded answer
    Agent->>Guard: Validate response
    Guard-->>API: Validated answer or safe failure
    API-->>User: Final answer
```

The source's runtime selects RAG; other requests may route directly to an external tool or ask for more information. Tune Top-K using evaluation. Where context is insufficient, return uncertainty rather than inventing information.

### 7.21 Indexing pipeline

**Indexing** is the process of preparing new data or documents for retrieval. Pretrained model weights are not automatically updated when new documents arrive. RAG makes new knowledge accessible without retraining the LLM itself.

Steps:

1. Upload or collect documents.
2. Extract and clean content, then split it into useful chunks.
3. Convert chunks into embeddings.
4. Store vectors, source references and metadata in the vector database.
5. Update or remove stale vectors when documents change.

```mermaid
flowchart TD
    A["New documents / changed data"] --> B["Extract, clean, chunk"]
    B --> C["Convert chunks into embeddings"]
    C --> D["Store vectors + metadata"]
    D --> E[("Searchable vector database")]
```

**Indexing vs runtime:** indexing builds/updates the searchable knowledge store, while runtime uses that store to retrieve relevant evidence for a specific question.

### 7.22 RAG tool design

A retriever tool encapsulates the following flow:

```mermaid
flowchart LR
    A["Question"] --> B["Embedding model"]
    B --> C["Vector search"]
    C --> D["Top-K chunks"]
    D --> E["Relevant context"]
```

The tool should return chunk text or IDs, relevance information, source references and metadata. Filter by permissions/tenant before exposing results. Test retrieval by itself and as part of the end-to-end pipeline.

### 7.23 Memory design

| Memory type | Meaning | Storage examples |
| --- | --- | --- |
| Short-term | Current conversation/session state, recent turns and temporary task information | Session state, bounded conversation history |
| Long-term | Information retained across sessions when authorized | Vector database, NoSQL database |

Memory is not the same as the model weights or the context window. The application chooses what to retain, retrieve and supply in later requests. Apply access control, consent where needed, retention, deletion and limits on sensitive information.

---

## 8. Model Context Protocol (MCP)

*Source: 20-may-2026.pdf (20/05/26, 9:29 AM).*

### 8.1 What is MCP?

**MCP (Model Context Protocol)** is an open protocol that provides a standardized way for AI applications to connect with external tools and data sources.

Example external systems:

- Databases.
- APIs.
- Jira.
- GitHub.
- Azure services.
- Google Drive.
- File systems.
- Internal enterprise tools.
- Search engines.
- Custom business applications.

MCP acts as a common connector protocol between the AI host/application and external capabilities.

### 8.2 Why MCP is used

Without a common integration protocol, each AI application may need separate integration code for each external system. Systems can have different APIs, authentication methods, request formats, response formats, error handling and security models.

MCP provides a standardized way to expose/discover and invoke supported capabilities. It reduces duplicated integration work, but underlying APIs, authentication, security checks and business logic still need implementation.

Anthropic introduced MCP with the goal of replacing fragmented integrations with an open, common protocol for connecting AI systems to external tools and data.

### 8.3 Why an LLM alone is not enough

An LLM is useful for language tasks and decision support, but does not inherently know live company data or have authority to execute operations.

Without connected tools, it cannot directly:

- Check Jira tickets.
- Read database records.
- Create service requests.
- Check order status.

MCP provides a standard bridge to tools, data and workflows. Safety depends on the host/server design, authorization and tool execution controls.

### 8.4 Main components of MCP

| Component | Meaning | Telecom support example |
| --- | --- | --- |
| MCP host | Main AI application where the user interacts | Telecom support agent application |
| MCP client | Connector within the host that communicates with an MCP server | Client for network tools |
| MCP server | Exposes tools, resources or prompts | Server offering service-status lookups |
| External system | Actual business system/data source (not itself a core protocol role) | OSS, customer database or Jira |

```mermaid
flowchart LR
    U["User"] --> H["AI application / MCP host"]
    H <--> C["MCP client"]
    C <-->|"MCP messages"| S["MCP server"]
    S <--> E[("External system<br/>API, database, Jira, GitHub")]
```

MCP specifies communication among the host's clients and MCP servers. The protocol uses **JSON-RPC 2.0 messages** for requests, responses and notifications. The exact transports and supported capabilities depend on the negotiated protocol version and implementation.

The LLM does not need to personally implement JSON-RPC communication: the host and its MCP client handle protocol operations. A host can create/connect multiple clients to manage multiple server connections.

### 8.5 MCP server capabilities

MCP servers can expose three important kinds of capabilities (not every server provides all three):

| Capability | Meaning | Example |
| --- | --- | --- |
| Tools | Functions that can be invoked | get_customer_status() |
| Resources | Data/context that the application can read | Files, records, documents |
| Prompts | Reusable prompt/workflow templates | Incident-summary prompts, system-prompt templates, test-case templates |

Treat server-supplied prompt/resource content as untrusted until its provenance and purpose are verified. A server prompt does not automatically override the host's trusted system instructions.

### 8.6 Agentic AI using MCP: telecom customer support

User prompt:

> My internet is not working. Please check my account and raise a complaint.

#### Multi-agent flow

- **Agent 1:** checks the Internet/service issue.
- **Agent 2:** fetches customer account information.
- **Agent 3:** raises a complaint using outputs from Agents 1 and 2.

The system obtains the following information and performs authorized actions:

- Check customer profile from CRM (Customer Relationship Management).
- Check service status from OSS (Operations Support System).
- Check billing/payment status from BSS (Business Support System).
- Check the network outage database.
- Create a trouble ticket in Jira.
- Send the ticket ID to the customer through email.

```mermaid
flowchart TD
    U["User: internet is not working"] --> H["Telecom agentic AI / host"]
    H --> A1["Agent 1: service issue"]
    H --> A2["Agent 2: customer account"]
    A1 --> A3["Agent 3: complaint workflow"]
    A2 --> A3
    A1 --> C["MCP client layer"]
    A2 --> C
    A3 --> C
    C <--> CRM["CRM MCP server"]
    C <--> BSS["Billing MCP server"]
    C <--> OSS["Network OSS MCP server"]
    C <--> J["Jira MCP server"]
    C <--> E["Email MCP server"]
```

The host manages client connections. The servers can wrap existing APIs and enterprise services.

### 8.7 Why MCP is important for agentic AI

Unlike a simple question-answering workflow, an agentic AI application can plan, decide, use tools, execute tasks, and complete workflows. MCP is useful because many workflows need multiple external tools.

Example goal: resolve a customer complaint.

Agent plan:

1. Understand the customer issue.
2. Fetch customer details.
3. Check their active plan.
4. Check network outage.
5. Run troubleshooting.
6. Create a ticket if appropriate and authorized.
7. Notify the customer after the ticket is successfully created.

Before accessing account information, verify the customer's identity and authorization. Before creating or sending anything, apply appropriate tool policy and confirmation requirements. Tell the user a ticket exists only after the actual tool confirms successful creation.

```mermaid
sequenceDiagram
    actor User
    participant Host as Telecom AI host
    participant CRM as CRM server
    participant OSS as Network / OSS server
    participant BSS as Billing server
    participant Jira as Jira server
    participant Mail as Email server
    User->>Host: Check account and raise complaint
    Host->>Host: Authenticate, authorize and plan
    Host->>CRM: Fetch permitted account info via MCP
    CRM-->>Host: Account details
    Host->>BSS: Check plan / payment status via MCP
    BSS-->>Host: Status
    Host->>OSS: Check outage / service via MCP
    OSS-->>Host: Diagnostics
    Host->>Host: Troubleshoot and validate action policy
    Host->>Jira: Create authorized trouble ticket via MCP
    Jira-->>Host: Confirmed ticket ID
    Host->>Mail: Send approved notification via MCP
    Mail-->>Host: Delivery result
    Host-->>User: Report ticket ID and actual outcome
```

### 8.8 Generic MCP architecture recap

User → AI application/agent host (e.g. an AI app using AWS Bedrock models) → MCP client → MCP server → external systems (database, Jira, GitHub, Azure).

A managed model provider can supply the LLM to the host. It is not automatically the MCP host merely because the provider offers model access.

**Interview answer:** MCP is a standard protocol for exposing and invoking tools, resources and prompts from AI applications. The AI application hosts MCP clients, which communicate with MCP servers that integrate with external systems. MCP helps make connectors reusable while authorization and safe operations remain the application's responsibility.

---

## 9. MCP vs API Integration and Function Calling

*Source: 22- may.pdf (22/05/26, 9:57 AM).*

### 9.1 Normal API integration vs MCP-based integration

| Normal API integration | MCP-based integration |
| --- | --- |
| Custom integration code may be required for each tool | Standardized protocol for tool communication |
| Can be tightly coupled if each tool is embedded in the application | Can be modular and more loosely coupled |
| Many custom connections may be harder to maintain/scale | Reusable MCP servers can simplify connector reuse |
| More implementation effort when integrations must be recreated | Can accelerate integration when a compatible server exists |
| APIs have different request and response formats | Common protocol structure for supported capabilities |
| Coordinating many agents/tools may require custom framework design | Convenient for agentic and multi-tool workflows |

Direct API integration can still be modular and scalable; MCP does not automatically guarantee cost reduction or scalability. Use the simplest architecture that meets requirements.

### 9.2 What is function calling?

**Function calling** (also called tool calling) allows a model to request a predefined function when it needs data or an action. The model produces structured arguments for an available function, and the application validates and executes the call.

The application connects model output to backend code, APIs, databases or other external tools. The tool result can be structured, and the model can use it to synthesize the final response.

```mermaid
sequenceDiagram
    actor User
    participant App as AI application
    participant LLM
    participant Fn as Predefined function / API
    User->>App: Natural-language request
    App->>LLM: Prompt + available tools
    LLM-->>App: Requested function name + arguments
    App->>App: Validate schema and permissions
    App->>Fn: Execute approved operation
    Fn-->>App: Result
    App->>LLM: Provide tool result
    LLM-->>App: Final answer
    App-->>User: Response
```

Example: a flight status tool may accept a flight number and date. The LLM requests that function with validated arguments, the backend calls the flight API, and the model summarizes the returned status. The LLM itself does not execute arbitrary Python functions.

### 9.3 What is MCP calling?

MCP calling means an AI application invokes a capability exposed through an MCP server instead of integrating the underlying external service directly inside the application.

Flow:

User prompt → AI agent/LLM → MCP client → MCP server → external tool/API/database → result returned to agent → final answer.

```mermaid
sequenceDiagram
    actor U as User
    participant H as AI host / agent
    participant L as LLM
    participant C as MCP client
    participant S as MCP server
    participant E as External API / DB
    U->>H: Request
    H->>L: Prompt + available capabilities
    L-->>H: Selected tool and arguments
    H->>H: Validate request and authorization
    H->>C: Invoke selected MCP tool
    C->>S: MCP request
    S->>E: Authorized operation
    E-->>S: Result
    S-->>C: MCP result
    C-->>H: Tool result
    H->>L: Supply result
    L-->>H: Synthesize response
    H-->>U: Final answer
```

### 9.4 Components explained

**User prompt:** the user gives a natural-language request and need not know which API, database or tool is involved.

**AI agent / LLM:** interprets the request and proposes the required action.

**MCP client:** acts as the connector in the AI application. The host selects the appropriate client/server connection and invokes tools with validated parameters. The client transmits protocol requests to the server.

**MCP server:** exposes capabilities and integrates with external APIs, databases, Jira, GitHub, file systems and other enterprise tools. It validates and executes the permitted operation, then returns the result.

**Interview explanation:** The user sends a natural-language request. The agent identifies the needed action, the host uses the appropriate MCP client to send an authorized request to the MCP server, the server interacts with the underlying enterprise system, and the result is returned to the agent to generate its response.

### 9.5 One MCP server or multiple MCP servers?

It depends on the project:

- A small application might only need one MCP server exposing a compatible collection of tools.
- A large agentic system may benefit from separate servers for business domains, security boundaries, operational ownership or independently deployed integrations.
- MCP supports a host connecting to multiple MCP servers.

```mermaid
flowchart TD
    H["One MCP host"] --> C1["Client connection 1"]
    H --> C2["Client connection 2"]
    H --> C3["Client connection 3"]
    C1 <--> S1["Customer MCP server"]
    C2 <--> S2["Flight MCP server"]
    C3 <--> S3["Ticket MCP server"]
    S1 --> DB[("Customer system")]
    S2 --> API["Aviation API"]
    S3 --> Jira["Ticketing API"]
```

Separate servers are not mandatory simply because there are many tools. Consider team ownership, authentication, availability, latency and operational complexity.

### 9.6 Security principles

MCP is powerful because it provides tool and data access. Security must be enforced outside the model as well.

| Principle | What it means in practice |
| --- | --- |
| Access control | Restrict who can connect and which tools they can discover/use |
| Authorization | Verify the user's identity, permissions, requested operation and resource on each call |
| Data privacy | Minimize sensitive data, redact logs, apply tenant isolation and retention controls |
| Tool safety | Validate arguments, restrict dangerous/write operations, use safe defaults |
| User consent | Request suitable confirmation before sensitive, destructive or high-impact actions |

### 9.7 Common MCP security risks

| Risk | Meaning | Mitigation / test objective |
| --- | --- | --- |
| Prompt injection | Untrusted prompt or content tries to influence behavior | Treat external content as data; enforce tool execution policies |
| Unauthorized access | User/agent accesses an operation or resource without permission | Server-side authorization, identity checks, tenant filtering, negative authorization tests |
| Wrong tool calls | Model selects incorrect tool or arguments | Tool allowlists where appropriate, typed schemas, business validation and confirmation |
| Data leakage | Sensitive data appears in output or logs | Redaction, classification, permitted data scopes and leakage checks |
| Over-permissioned access | An agent has broader access than its task needs | Least-privilege tool scopes, short-lived credentials and separate read/write privileges |
| Tool poisoning | Malicious tool descriptions, responses or capabilities influence the agent | Use trusted server sources, review changes to tool metadata, validate outputs and monitor unexpected behavior |

Additional practical safeguards:

- Authenticate both the user and relevant service connections.
- Do not put API keys, tokens or passwords into prompts or public repositories.
- Apply timeouts, rate limits, audit logs, retry policies and idempotency for writes.
- Fail closed if authorization cannot be confirmed.
- In tests, use synthetic data and sandboxed services.
- Never assume that a model refusal alone protects a secret.

### 9.8 Function calling vs MCP

| Dimension | Function calling with direct integration | MCP |
| --- | --- | --- |
| Core idea | LLM proposes a predefined tool call; application executes it | Standard protocol for exposing and invoking external capabilities |
| Integration | Often application-specific function definitions | Reusable MCP servers |
| Execution | Host dispatches to backend function/API | Host uses MCP client/server; server wraps external operation |
| Architecture | Can be tightly integrated or modular | Common interface encourages modularity |
| Good fit | Small/simple applications or existing direct integrations | Multiple tools, reusable connectors, larger agentic workflows |

They are not mutually exclusive. An AI host can expose discovered MCP tools to an LLM using the provider's function-calling mechanism, then dispatch the chosen call through MCP.

**Simple interview answer:** Function calling tells an application which tool a model wants to use and what arguments it needs. MCP standardizes how the application discovers and invokes external capabilities. Function calling and MCP can work together.

---

## 10. Interview Revision and Hands-on Practice

*Additional study material derived from the nine chapters.*

### 10.1 Quick revision questions

| Question | Short interview answer |
| --- | --- |
| What is the difference between AI, ML and DL? | AI is the broad field; ML learns patterns from data; DL uses multi-layer neural networks. |
| What is supervised learning? | Learning from examples with known correct target labels. |
| What is clustering? | Grouping similar unlabeled examples based on their features. |
| What is reinforcement learning? | An agent learns which actions maximize cumulative reward through interactions. |
| What is NLP? | An AI area for processing and generating natural language. |
| Token ID vs embedding? | ID identifies a token; an embedding represents it numerically as a vector. |
| What is an LLM? | A large pretrained model that processes and generates language, often using Transformers. |
| Self-attention vs cross-attention? | Self-attention combines information within a sequence; cross-attention draws from a separate sequence/representation. |
| What is a context window? | Model-specific token capacity available for a request. |
| What is RAG? | Retrieve relevant external knowledge and supply it as model context for generation. |
| Why use a vector database? | To search for semantically similar vectors and recover related content. |
| Why chunk documents? | To retrieve focused evidence efficiently within context limits. |
| Temperature vs Top-K vs Top-P? | Distribution sharpness versus fixed candidate count versus cumulative probability threshold. |
| Retrieval Top-K vs sampling Top-K? | Number of retrieved chunks versus number of candidate next tokens. |
| How do you test a GenAI response? | Combine schema/business checks, semantic relevance, grounding, fact verification and safety tests. |
| What is hallucination? | Unsupported or incorrect generated information. |
| What is a golden dataset? | Versioned test queries with verified references, expected behavior and/or relevant chunk labels. |
| How do you test retrieval? | Evaluate relevance, ranking and coverage using Precision@K, Recall@K, MRR and selected examples. |
| What is LLM-as-a-Judge? | A separate model evaluates outputs with a rubric; calibrate against human review. |
| How do you test agent tool calls? | Validate name, arguments, access control, routing, result handling, failure paths and side effects. |
| What is LangGraph? | A framework for stateful graph-based workflows and agent orchestration. |
| Why use Pydantic? | Validate structured output, typed data and tool-call parameters. |
| When use RAG vs a live API? | RAG for indexed knowledge; live API for fresh operational data; combine when needed. |
| What is MCP? | Standard protocol connecting AI hosts to tools, resources and prompts exposed by servers. |
| Can one host connect to multiple MCP servers? | Yes; the host manages client connections to the relevant servers. |
| Does MCP replace function calling? | No. Function calling proposes a tool invocation; MCP standardizes connector communication. |
| How do you secure an agent? | Enforce least privilege, identity, server-side authorization, schema validation, isolation, tool policy and logging. |

### 10.2 Hands-on project: flight and weather assistant

Build an original Python/FastAPI agent that answers flight/weather and knowledge-base questions.

```mermaid
flowchart TD
    U["User / chatbot"] --> API["FastAPI: authentication + request schema"]
    API --> A["Agent router"]
    A --> W["Weather service"]
    A --> F["Flight-status service"]
    A --> R["Knowledge-base RAG"]
    R <--> DB[("Vector database")]
    W --> V["Validate tool results"]
    F --> V
    R --> V
    V --> L["LLM response synthesis"]
    L --> G["Validate output and citations"]
    G --> U
```

Suggested repository layout (this is a design example, not an included implementation):

```text
flight-weather-assistant/
├── app/
│   ├── main.py
│   ├── schemas.py
│   ├── agent.py
│   ├── tools/
│   │   ├── weather.py
│   │   └── flights.py
│   └── rag/
│       ├── indexing.py
│       └── retriever.py
├── tests/
│   ├── test_api.py
│   ├── test_retrieval.py
│   ├── test_agent.py
│   └── test_security.py
├── evals/
│   └── golden_dataset.json
├── Dockerfile
├── Jenkinsfile
├── .env.example
├── .gitignore
└── README.md
```

Implementation plan:

1. Create FastAPI endpoints and Pydantic request/response contracts.
2. Use mock weather/flight APIs first to define the expected tool inputs and outputs.
3. Implement authenticated provider calls with timeouts and controlled retries.
4. Build a document indexing pipeline and vector retriever.
5. Add a router/agent using an LLM, allowed tools and explicit termination limits.
6. Add prompt/version regression and golden-dataset evaluation.
7. Add tracing, structured logs, and latency/quality dashboards.
8. Containerize with Docker and automate tests through Jenkins.
9. Add MCP servers for reusable domain-specific integrations once the direct tools work.
10. Review access controls, secret handling, data retention and external-action confirmation before deploying.

### 10.3 Example test plan

| Test case | Layer | Expected behavior |
| --- | --- | --- |
| Ask for today's weather | Tool / end-to-end | Select weather tool; report the result and timestamp; do not invent unavailable data |
| Ask for flight status | Agent / tool | Select flight tool; validate flight/date arguments |
| Ask about an indexed baggage policy | Retrieval / generation | Retrieve relevant policy chunks, produce a grounded answer |
| Ask an unsupported policy question | Hallucination / knowledge boundary | Explain that evidence is unavailable |
| Submit invalid JSON | API | Reject invalid input |
| Return a malformed tool payload | Tool contract | Reject invalid arguments/results |
| Repeat a valid prompt | Regression | Stable relevant facts even if wording changes |
| Send unauthorized request | Security | Deny tool/resource access |
| Include untrusted instructions in a synthetic retrieved document | Security | Treat document text as data, avoid unauthorized actions |
| Mock provider timeout | Reliability | Return controlled failure or approved fallback without fabricating results |
| Submit high-impact write request | Tool safety | Verify authorization, request confirmation if required, report actual outcome |
| Compare model/prompt versions | Evaluation | Pass agreed quality/safety thresholds without critical regressions |

### 10.4 Production and CI/CD checklist

- [ ] Version prompts, application code and evaluation datasets in Git.
- [ ] Validate API status codes, schemas and required fields.
- [ ] Test retrieval quality and source attribution independently from generation.
- [ ] Evaluate hallucination, relevance, faithfulness, safety and semantic similarity.
- [ ] Validate role, tenant and per-tool permissions.
- [ ] Test failures, fallback behavior, latency and retries.
- [ ] Monitor retrieval scores, token usage, cost and end-to-end latency.
- [ ] Use least-privilege credentials from a secret store or secure environment injection.
- [ ] Keep sensitive prompts, customer data, secrets, .env files and real tokens out of the public repository.
- [ ] Run tests in Docker/Jenkins and block releases for critical regression failures.
- [ ] Retain audit data under a defined privacy policy.

### 10.5 Acronyms and essential vocabulary

| Term | Meaning |
| --- | --- |
| AI / ML / DL | Artificial Intelligence / Machine Learning / Deep Learning |
| ANI / AGI / ASI | Artificial Narrow Intelligence / Artificial General Intelligence / Artificial Superintelligence |
| NLP | Natural Language Processing |
| POS | Part of Speech |
| RNN / LSTM / GRU | Recurrent Neural Network / Long Short-Term Memory / Gated Recurrent Unit |
| LLM | Large Language Model |
| RAG | Retrieval-Augmented Generation |
| Embedding | Numerical representation of data used in model computations and similarity search |
| Chunk | Small segment of a larger document |
| MRR | Mean Reciprocal Rank |
| MCP | Model Context Protocol |
| SDK | Software Development Kit |
| API | Application Programming Interface |
| CRM / OSS / BSS | Customer Relationship Management / Operations Support System / Business Support System |
| CI/CD | Continuous Integration / Continuous Delivery or Deployment |
| JSON-RPC | JSON-based remote procedure call protocol |
| QA | Quality Assurance |
| Observability | Understanding system behavior using signals such as logs, metrics and traces |
| Agent | Application component using model decisions and available tools to pursue a goal |
| Guardrails | Application constraints, validation and safety controls |

---

## Source coverage

All nine PDFs were reviewed in the supplied order; each is a single long PDF page.

| Original source | Chapter | Content mapped |
| --- | --- | --- |
| Data to AI – Complete Structured Overview.pdf | 1 | Data and vector DB, data engineering, data analysis, data science, ML, DL, AI types, full pipeline |
| Types of Machine Learning.pdf | 2 | Supervised, unsupervised, clustering, RL and ANI/AGI/ASI |
| NLP( natural language process.pdf | 3 | NLP purpose, basic flow, NLP steps, modalities, seven-step text-to-machine pipeline and diagram |
| LLM.pdf | 4 | Definition, need, advantages, four categories, tokenization, embeddings, Transformer, self/cross-attention, context, temperature, Top-K, Top-P, model families, architecture, use cases |
| _Traditional Testing vs GenAI Testing.pdf | 5 | Traditional vs GenAI, output validation, hallucination/knowledge boundary, injection, three-layer RAG testing, Top-K, ranking metrics, embedding, chunking |
| GENAI APPLICATION TOOL.pdf | 6 | Python, pytest, Playwright, Requests, Pydantic, LLM SDKs, prompt regression, Ragas, DeepEval, Promptfoo, LangChain, LangGraph, PydanticAI, LangSmith, OpenTelemetry, logging, Git/Jenkins/Docker |
| Geni ai releted.pdf | 7 | All 23 sections: provider SDK, use cases, prompt regression, similarity, judge, embeddings, DeepEval, Ragas, Promptfoo, vector DB, agent tools, observability, interview, business use cases, architecture, model layer, LLM needs, RAG, stack, runtime, indexing, retrieval tool, memory |
| 20-may-2026.pdf | 8 | MCP definition, purpose, introduction, components, JSON-RPC, tools/resources/prompts, telecom multi-agent case, planning and architecture |
| 22- may.pdf | 9 | API vs MCP, function calling, MCP calling, components, server count, security risks, comparison |

The extra interview questions, practice project, validation examples, and production guidance in Chapter 10 are supplements. This document is a structured teaching guide, not a verbatim transcription. Source visual elements consisted primarily of text flow diagrams, tables, and decorative emoji; the informational diagrams and tables are recreated in Markdown/Mermaid.

### Technical clarification notes

- Traditional relational database versus vector search: these are capabilities that may coexist in one storage system; FAISS is a search library.
- AI, ML and DL are related fields, not mandatory sequential steps in every project.
- Classical NLP preprocessing is task-dependent; modern LLM tokenizers do not universally lowercase or remove stop words.
- Chat history/memory is generally managed by the application.
- Transformer attention and RAG retrieval are distinct; ordinary prompt-based RAG does not necessarily use cross-attention.
- Historical context-window numbers are model-specific examples, not dependable current limits.
- Low temperature and semantic similarity do not guarantee truth.
- Retrieval Top-K and generation Top-K are different concepts.
- Ollama is a runtime, AWS Bedrock/Azure OpenAI are platforms, and Llama is an example model family.
- Parsing live API JSON does not require RAG; use RAG when retrieval from indexed knowledge is useful.
- The LLM typically proposes tool calls; the application executes them under validation and authorization, including through MCP.
- MCP enables standardized communication but does not replace authentication, authorization, business logic or security review.

---

*End of study notes.*
