# RAG Evaluation Results

**Generated:** 2026-09-29 23:21:30 · **Judge:** `llama3.2` · **Questions:** 20

## Strategy comparison

| Metric | Basic | Hybrid | Re-ranked |
|---|---|---|---|
| faithfulness | 0.84 | 0.81 | 0.86 |
| answer_correctness | 0.72 | 0.73 | 0.73 |
| context_precision | 0.41 | 0.41 | 0.36 |
| context_recall | 0.79 | 0.79 | 0.77 |
| false_refusal_rate | 0.06 | 0.06 | 0.06 |
| correct_refusal_rate | 1 | 1 | 1 |
| median_latency_s | 1.84 | 2.59 | 3.16 |
| errors | 0 | 0 | 0 |

## Per-question results

### Basic

| # | Question | Faithful | Correct | Ctx precision | Ctx recall | Latency (s) |
|---|---|---|---|---|---|---|
| 1 | What is machine learning? | 1 | 1 | 0.75 | 1 | 3.277 |
| 2 | What are the three primary paradigms of machine lear… | 0.50 | 1 | 0.50 | 0 | 1.43 |
| 3 | What is supervised learning? | 1 | 1 | 0.75 | 1 | 2.353 |
| 4 | What is an example of a supervised learning task? | 1 | 1 | 0.25 | 0.75 | 3.192 |
| 5 | Name four common supervised learning algorithms. | 0.80 | 1 | 0.25 | 1 | 1.41 |
| 6 | What is unsupervised learning? | 1 | 1 | 0.50 | 1 | 2.468 |
| 7 | Name two widely used unsupervised learning techniques. | 1 | 0.33 | 0.50 | 1 | 1.245 |
| 8 | What is reinforcement learning? | 0.75 | 0.75 | 0.25 | 0.75 | 1.901 |
| 9 | What are some achievements of reinforcement learning? | 0.50 | 1 | 0.50 | 1 | 1.172 |
| 10 | What is deep learning? | 1 | 1 | 0.50 | 1 | 2.407 |
| 11 | What types of tasks is deep learning especially powe… | 0.67 | 0.33 | 0.75 | 0.67 | 1.24 |
| 12 | What are CNNs used for? | 1 | 0.50 | 0.50 | 1 | 1.454 |
| 13 | What are the backbone architectures of modern natura… | 0.50 | 0 | 0.50 | 0.50 | 1.53 |
| 14 | What open-source frameworks have driven the growth o… | 1 | 0.25 | 0.50 | 1 | 1.537 |
| 15 | Why might RAG be preferred over using a standalone LLM? | – | 0.00 | 0.25 | 0.50 | 1.568 |
| 16 | How does deep learning differ from traditional machi… | 0.67 | 0.33 | 0.50 | 0.33 | 1.833 |
| 17 | What factors have driven the rapid growth of machine… | 1 | 0.86 | 0.50 | 1 | 3.662 |
| 18 | What is the latest version of GPT? | – | 1.00 | 0 | – | 1.996 |
| 19 | How many parameters does LLaMA have? | – | 1.00 | 0 | – | 1.868 |
| 20 | What is the accuracy of AlphaGo against human players? | – | 1.00 | 0 | – | 1.848 |

### Hybrid

| # | Question | Faithful | Correct | Ctx precision | Ctx recall | Latency (s) |
|---|---|---|---|---|---|---|
| 1 | What is machine learning? | 1 | 1 | 0.75 | 1 | 3.819 |
| 2 | What are the three primary paradigms of machine lear… | 0.50 | 1 | 0.50 | 0 | 2.16 |
| 3 | What is supervised learning? | 0.80 | 1 | 0.75 | 1 | 3.524 |
| 4 | What is an example of a supervised learning task? | 1 | 1 | 0.25 | 1 | 5.246 |
| 5 | Name four common supervised learning algorithms. | 0.25 | 1 | 0.25 | 1 | 1.908 |
| 6 | What is unsupervised learning? | 1 | 1 | 0.50 | 1 | 3.562 |
| 7 | Name two widely used unsupervised learning techniques. | 1 | 0.33 | 0.50 | 1 | 2.211 |
| 8 | What is reinforcement learning? | 1 | 1 | 0.25 | 1 | 2.163 |
| 9 | What are some achievements of reinforcement learning? | 0.43 | 1 | 0.50 | 1 | 10.42 |
| 10 | What is deep learning? | 1 | 1 | 0.50 | 1 | 3.285 |
| 11 | What types of tasks is deep learning especially powe… | 1 | 0.33 | 0.75 | 0.33 | 1.457 |
| 12 | What are CNNs used for? | 1 | 0.50 | 0.50 | 1 | 2.324 |
| 13 | What are the backbone architectures of modern natura… | 0.50 | 0 | 0.50 | 0.50 | 2.377 |
| 14 | What open-source frameworks have driven the growth o… | 0.75 | 0.25 | 0.50 | 0.75 | 2.238 |
| 15 | Why might RAG be preferred over using a standalone LLM? | – | 0.00 | 0.25 | 0.50 | 3.494 |
| 16 | How does deep learning differ from traditional machi… | 0.67 | 0.33 | 0.50 | 0.33 | 2.618 |
| 17 | What factors have driven the rapid growth of machine… | 1 | 0.86 | 0.50 | 1 | 2.213 |
| 18 | What is the latest version of GPT? | – | 1.00 | 0 | – | 2.97 |
| 19 | How many parameters does LLaMA have? | – | 1.00 | 0 | – | 2.588 |
| 20 | What is the accuracy of AlphaGo against human players? | – | 1.00 | 0 | – | 2.586 |

### Re-ranked

| # | Question | Faithful | Correct | Ctx precision | Ctx recall | Latency (s) |
|---|---|---|---|---|---|---|
| 1 | What is machine learning? | 1 | 1 | 0.75 | 1 | 13.969 |
| 2 | What are the three primary paradigms of machine lear… | 0.83 | 1 | 0.25 | 0 | 3.875 |
| 3 | What is supervised learning? | 1 | 1 | 0.50 | 1 | 6.285 |
| 4 | What is an example of a supervised learning task? | 1 | 1 | 0.25 | 1 | 6.401 |
| 5 | Name four common supervised learning algorithms. | 0.50 | 1 | 0.25 | 1 | 2.994 |
| 6 | What is unsupervised learning? | 1 | 1 | 0.50 | 1 | 4.248 |
| 7 | Name two widely used unsupervised learning techniques. | 1 | 0.33 | 0.50 | 1 | 3.229 |
| 8 | What is reinforcement learning? | 1 | 1 | 0.25 | 1 | 2.762 |
| 9 | What are some achievements of reinforcement learning? | 0.33 | 1 | 0.50 | 1 | 2.644 |
| 10 | What is deep learning? | 1 | 1 | 0.25 | 1 | 3.081 |
| 11 | What types of tasks is deep learning especially powe… | 1 | 0.33 | 0.50 | 0.33 | 1.658 |
| 12 | What are CNNs used for? | 1 | 0.50 | 0.50 | 1 | 2.196 |
| 13 | What are the backbone architectures of modern natura… | 0.50 | 0 | 0.75 | 0 | 2.465 |
| 14 | What open-source frameworks have driven the growth o… | 1 | 0.25 | 0.25 | 1 | 2.831 |
| 15 | Why might RAG be preferred over using a standalone LLM? | – | 0.00 | 0.25 | 0.50 | 2.552 |
| 16 | How does deep learning differ from traditional machi… | 0.67 | 0.33 | 0.50 | 0.33 | 3.757 |
| 17 | What factors have driven the rapid growth of machine… | 1 | 0.86 | 0.50 | 1 | 8.864 |
| 18 | What is the latest version of GPT? | – | 1.00 | 0 | – | 4.091 |
| 19 | How many parameters does LLaMA have? | – | 1.00 | 0 | – | 2.652 |
| 20 | What is the accuracy of AlphaGo against human players? | – | 1.00 | 0 | – | 4.386 |
