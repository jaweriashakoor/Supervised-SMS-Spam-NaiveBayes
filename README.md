<div align="center">

# <span style="color:#f43f5e">Supervised SMS Spam Detection (Multinomial Naive Bayes)</span>

![Python](https://img.shields.io/badge/Python-3.10%2B-1e293b?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit_Learn-Machine_Learning-f7931e?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Dataframe-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557c?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-059669?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Active-f43f5e?style=for-the-badge)

<br/>

<h3>
  <em>"Natural Language Tokenization and Conditional Joint Probability Classifications via Multinomial Bayes Formulations"</em><br/>
</h3>

<br/>

[📌 Overview](#-overview) • [✨ Features](#-features) • [🚀 Pipeline Flow](#-pipeline-flow) • [⚙️ Installation](#%EF%B8%8F-installation) • [🧠 Mathematical Foundations](#-mathematical-foundations) • [📊 Inference Analytics](#-inference-probability-analytics) • [🤝 Contributing](#-contributing)

</div>

---

## 📌 Overview

**Supervised SMS Spam Detection** is a natural language processing (NLP) and supervised classification pipeline that implements a **Multinomial Naive Bayes** model to identify and segregate unwanted spam messages from valid conversational user metrics (`ham`). Parsing text sequences, this pipeline utilizes frequency-based tokenization maps to extract high-dimensional vocabulary features.

The architecture cleans raw input streams, constructs a localized document-term frequency matrix, fits strong conditional probabilities over target word markers, and renders a dynamic predictive dashboard showing structural class percentage allocations on a custom Matplotlib canvas.

---

## ✨ Features

### 🎯 Core Capabilities
| Feature | Description |
|---|---|
| 📑 **Encoding-Resilient Parser** | Resolves uncommon text artifacts safely using specific `latin-1` character decoding rules. |
| 🔤 **Token Count Vectorization** | Converts raw unstructured sentences into sparse numeric frequency arrays using `CountVectorizer`. |
| 🛡️ **Partition Validation Splitting** | Allocates an isolated $20\%$ validation sample grid to benchmark model performance accurately. |
| 🎲 **Joint Probability Profiling** | Evaluates multi-class prediction probabilities via `predict_proba` instead of simple hard category index outputs. |
| 🎨 **Dynamic Confidence Dashboard**| Renders custom bar graphs detailing exact percentage classifications with clean marker labels. |

### 🌟 Design Highlights
- 🧠 **Bayesian Frequency Ingestion** — Leverages discrete token occurrences to determine the structural likelihood of a message being spam.
- ⚡ **Lightweight Vector Operations** — Built on top of Scikit-Learn’s sparse matrix structures for efficient inference execution.
- 📉 **Real-Time Visualization Hooks** — Plots descriptive probability distributions instantly for custom text inputs.

---

## 🚀 Pipeline Flow

┌─────────────────────────────────────────────────────────┐│               UNSTRUCTURED SMS DATASET INGESTION        ││       (Raw Content Formats | Fix Latin-1 Character Sets)│└─────────────────────────────────────────────────────────┘│▼[ Feature Trimming: Prune to Category & Message ]│▼┌───────────────────────────────────────────────────────┐│               COUNT VECTORIZATION ENGINE              ││    Tokenize Sentences ──► Build Sparse Word Frequency  │└───────────────────────────┬───────────────────────────┘│▼[ Matrix Array Partitioning: 80% Train | 20% Test ]│▼┌───────────────────────────────────────────────────────┐│               MULTINOMIAL NAIVE BAYES FIT             ││  Compute Vocabulary Prior & Feature Conditional Probs │└───────────────────────────┬───────────────────────────┘│▼┌─────────────────────────────────────────────────────────┐│              PROBABILISTIC INFERENCE CANVAS             ││                                                         ││   Render: Matplotlib Categorical Percentage Bar Layout  ││   Output: Terminal Distribution Metrics Summary          ││   Labels: Real-Time Ham vs Spam Probability Allocations │└─────────────────────────────────────────────────────────┘
---

## ⚙️ Installation

### Prerequisites

Make sure your local computer has these foundational software components set up:
- Python 3.10+
- Git

---

### 🔧 Step-by-Step Setup

**1. Clone the Repository**
```bash
git clone [https://github.com/jaweriashakoor/Supervised-SMS-Spam-NaiveBayes.git](https://github.com/jaweriashakoor/Supervised-SMS-Spam-NaiveBayes.git)
cd Supervised-SMS-Spam-NaiveBayes
2. Create a Virtual EnvironmentBashpython -m venv myenv

# Windows (PowerShell)
.\myenv\Scripts\Activate.ps1

# Linux / macOS
source myenv/bin/activate
3. Install DependenciesBashpip install numpy pandas scikit-learn matplotlib
4. Execute the Classification ScriptBashpython sms_spam_naive_bayes.py
🧠 Mathematical FoundationsThe Naive Bayes TheoremThe model maps textual classification paths using Bayes' Theorem, which evaluates the posterior probability of a message category ($C_k$, representing ham or spam) given an input word vector ($x = [x_1, x_2, \dots, x_n]$):$$P(C_k \mid x) = \frac{P(C_k) \cdot P(x \mid C_k)}{P(x)}$$The "Naive" Feature Independence AssumptionTo compute the likelihood $P(x \mid C_k)$ efficiently across vast vocabularies, the algorithm applies a "naive" assumption: it assumes that every word in the message appears completely independently of all other words given the class label:$$P(x \mid C_k) = \prod_{i=1}^{n} P(x_i \mid C_k)$$Multinomial Likelihood & Laplace SmoothingFor a Multinomial Naive Bayes model, feature probabilities are computed based on word frequencies in the training data:$$P(x_i \mid C_k) = \frac{N_{ki} + \alpha}{N_k + \alpha \cdot n}$$Where:$N_{ki}$ is the total count of word $x_i$ appearing within class $C_k$.$N_k$ is the total sum of all tokens across class $C_k$.$n$ represents the size of the overall dataset vocabulary.$\alpha$ represents the Laplace Smoothing Parameter (default $= 1.0$). This ensures that if a word is missing from a class during training, its probability becomes tiny but non-zero instead of breaking the equation with a value of $0$.📊 Inference Probability AnalyticsThe visualization block pipes the computed continuous token probability matrix straight to a dashboard canvas, showcasing model confidence clearly:    100% ┼─────────────────────────────────────────────────────────┐  [Spam: 99.88%]
         │                                                         │
     75% ┼                                                         │
         │                                                         │
     50% ┼                                                         │
         │                                                         │
     25% ┼                                                         │
         │  ┌─────────────────┐                                    │
      0% ┼──┤  Ham: 0.12%     ├───┼────────────────────────────────┤
            └─────────────────┘   Category Assignment (Color Map)
🤝 ContributingContributions help keep our open-source tools robust, optimized, and ready for development!Bash# 1. Fork the Project Repository
# 2. Setup your feature branch
git checkout -b feature/tfidf-vectorizer-integration

# 3. Commit functional updates
git commit -m "Add: Swap CountVectorizer with TfidfVectorizer to adjust word weights"

# 4. Push updates to origin branch
git push origin feature/tfidf-vectorizer-integration

# 5. Open a Pull Request
📄 LicenseThis NLP classification framework is distributed as open-source software under the terms of the MIT License.
