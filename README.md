# AnachroCheck

**Detecting anachronisms in the dialogue of period films and series.**

Project for the course *Large Language Models and Their Applications*, Bar-Ilan University.
Author: Ben Shakarof · Instructor: Dr. Alexander Apartsin

> Status: project proposal. Sections marked *TBD* are filled in as the project progresses.

---

## 1. Project motivation

Films and series set in the past are written today, more and more with AI writing tools. A line that names something that did not exist yet, such as an object, an event or a word, is an **anachronism**. Viewers notice these errors (more than 200,000 on-screen errors have been reported for about 11,800 films), and they are hard to catch: the answer depends on the year, modern-sounding words are not always new (“OK” is documented from 1839), and checking requires world knowledge.

Today this is handled by manual research, by word-age lookups in old books (which miss objects, events and new meanings), or by viewers after release. AnachroCheck checks a line of dialogue against the year in which the story is set.

Definition used in this project, as in IMDb’s guide to film errors: an anachronism is an object or concept that did not exist at the time the story is set.

## 2. Problem statement

**Input:** a setting year `y` (1900–1999) and one line of dialogue `x`.
**Output:** a label `ℓ` and, when `ℓ` is an anachronism, the term `t` in `x` that causes it.

| Label | Year | Line of dialogue | Why (documented date) |
|---|---|---|---|
| `PERIOD_OK` | 1925 | “OK, I’ll meet you at the station at noon.” | “OK”: first known use 1839 |
| `TECH_ANACHRONISM` | 1943 | “Just google the address. We’re late.” | Google Search launched in 1998 |
| `EVENT_ANACHRONISM` | 1955 | “It felt like watching the moon landing.” | First crewed Moon landing: 1969 |
| `WORD_ANACHRONISM` | 1925 | “Honestly, that’s a deal breaker.” | “deal-breaker”: first known use 1965 |

**Scope:** each line contains at most one dated item, so it gets exactly one label. Lines with two or more anachronisms are out of scope.

**Ground truth rule:** a term is `PERIOD_OK` if it is documented before the setting year. It is an anachronism only if it is first documented at least 3 years after the setting year (technology, events) or at least 15 years after it (words, which are spoken before they are written). Cases inside the margin are excluded.

## 3. Visual abstract

```mermaid
flowchart LR
    A["Setting year + line of dialogue"] --> B["Classifier<br/>(5 compared systems)"]
    B --> C["Label + flagged term"]
    C --> D["Explanation:<br/>first documented date + sources"]
    L[("D1 · Dated lexicon<br/>2 sources per item")] -.-> G["D2 · GPT-6 Luna writes<br/>lines around dated items"]
    G -.-> B
```

## 4. Datasets used or collected

| Dataset | Content | Size (target) | Use |
|---|---|---|---|
| **D1 · Dated lexicon** | Technologies, events and works, words and phrases, plus “traps” (old items that sound modern). Each item has a date, a type and two sources. Items are taken from published lists. | ~250 items + ~40 traps | Source of all labels; never shown to the models |
| **D2 · Synthetic dialogue** | Lines written by an LLM around lexicon items | ~3,000 lines | Training + synthetic test |
| **D3 · Real test set** | Real lines from 20th-century period films and series: ~75 anachronisms from IMDb “Anachronisms” reports, 20–40 word cases from published script analyses (Downton Abbey, Mad Men), ~75 correct lines | ~170–190 lines | Test only, never used for training |

## 5. Data augmentation and generation methods

- **Attribute-based generation:** decade (1900s–1990s) × genre × speaker × item × how directly the item is named.
- **Balance:** 40% `PERIOD_OK` (in-period items and traps), 20% for each anachronism type.
- **Split by item (70 / 15 / 15)** before generation, so test items never appear in training.
- **Validation:** the item must appear in the line (code check) → a second LLM pass flags any other modern-sounding term for manual review → hand audit of 150 random lines.
- The LLM never sets a label: labels come from the lexicon rule.

## 6. Input / Output examples

```json
{"year": 1943, "line": "Just google the address. We're late."}
→ {"label": "TECH_ANACHRONISM", "term": "google", "first_documented": 1998}

{"year": 2005, "line": "Just google it."}
→ {"label": "PERIOD_OK", "term": null}
```

## 7. Models and pipelines used

| # | System | Kind | What it tests |
|---|---|---|---|
| 1 | Word-age lookup (Google Books Ngram) | Rule baseline | How far the classic words-only method goes |
| 2 | GPT-6 Luna, zero-shot | Off-the-shelf LLM | General knowledge, no examples |
| 3 | GPT-6 Luna, few-shot + reasoning | Off-the-shelf LLM | Whether examples fix the traps |
| 4 | DeBERTa-v3-base, 4-label head | Fine-tuned encoder | A small, fast, local model |
| 5 | Qwen2.5-1.5B + LoRA, outputs `{label, term}` | Fine-tuned small LLM | Whether a small local model can replace GPT |

The year is written into the input (`[1943] Just google the address.`), so the same line can be right in one year and wrong in another.

## 8. Training process and parameters

*TBD.* Hugging Face Trainer for DeBERTa-v3; PEFT (LoRA) for Qwen2.5-1.5B; 3 random seeds per fine-tuned model.

## 9. Metrics

- **End to end:** Macro-F1 over the 4 labels (primary KPI), detection F1 (anachronism vs. `PERIOD_OK`), false-alarm rate on traps, term accuracy, confusion matrix and F1 per type.
- **Each step:** share of lexicon items with two agreeing sources, share of generated lines passing the checks, hand-audit accuracy, share of IMDb reports that could be verified, cost and time per line.
- **Robustness:** unseen items, **year-shift test** (the same line before and after the item’s date; the label must flip), synthetic-to-real gap (D2 vs. D3).
- **Success criteria (targets, fixed before results):** best fine-tuned model ≥ 15 Macro-F1 points above the word-age baseline on D3 · ≤ 10% false alarms on traps · ≥ 80% year-shift consistency.

## 10. Results

*TBD.*

## 11. Repository structure

```
AnachroCheck/
├── Code/
│   ├── lexicon/          # building and checking the dated lexicon (D1)
│   ├── generation/       # LLM generation and validation of D2
│   ├── baselines/        # word-age lookup, GPT-6 Luna zero/few-shot
│   ├── models/           # DeBERTa-v3 and Qwen2.5 + LoRA training
│   ├── evaluation/       # metrics, year-shift test, error analysis
│   └── notebooks/        # Colab notebooks
├── Data/
│   ├── D1_lexicon/
│   ├── D2_synthetic/
│   └── D3_real/
├── Results/              # CSV / JSON results of experiments
├── Slides/               # PPT and PDF of all presentations
├── Visuals/              # figures and visual abstract
├── requirements.txt
└── README.md
```

## 12. Team members

Ben Shakarof (individual project)
