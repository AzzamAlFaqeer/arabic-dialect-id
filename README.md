# Arabic Dialect Identification: leakage-aware data, transparent baselines, honest evaluation

Research prototype that classifies Arabic text as Egyptian (EGY), Gulf (GLF), Levantine (LAV), North African (NOR) or Modern Standard Arabic (MSA).
The goal is not a headline score. It is a clean, reproducible pipeline that says what the numbers do and do not mean.

## What is here
- Data audit: the published train/dev/test split of the El-Haj et al. (2018) corpus contains duplicates across splits. They are removed and counted (`results/data_audit.json`).
- Baselines: majority, word TF-IDF + logistic regression, char n-gram Naive Bayes / SVM / logistic regression, word+char unions. Hyper-parameters are chosen on dev only.
- A partially fine-tuned CAMeLBERT-DA (top 2 layers, CPU only).
- Evaluation: macro-F1 with bootstrap 95% CIs, per-class scores, confusion matrices, error files, and an out-of-domain test on ArSarcasm tweets.
- Ablations: text normalisation, and a shortcut check (punctuation and country-name removal).
- A demo (`app.py`, Gradio) that shows the n-grams behind each prediction.
- 16 unit tests.

## Results (all produced by the scripts in `scripts/`; copied from `results/RESULTS.md`)

### Data after cleaning

| split | raw | clean | removed: length | removed: duplicates | removed: overlap with train |
|---|---|---|---|---|---|
| train | 8079 | 7833 | 116 | 130 | 0 |
| dev | 1010 | 964 | 17 | 3 | 26 |
| test | 1013 | 970 | 12 | 0 | 29 |

### Main results (macro-F1, test split; 95% bootstrap CI over sentences)

| model | dev macro-F1 | test macro-F1 | 95% CI | test accuracy | external macro-F1 | external accuracy |
|---|---|---|---|---|---|---|
| majority | 0.114 | 0.113 | 0.106 to 0.119 | 0.392 | 0.074 | 0.227 |
| word_lr | 0.754 | 0.687 | 0.659 to 0.718 | 0.742 | 0.219 | 0.324 |
| char_nb | 0.737 | 0.684 | 0.652 to 0.714 | 0.753 | 0.202 | 0.393 |
| char_svm | 0.794 | 0.731 | 0.700 to 0.759 | 0.786 | 0.203 | 0.342 |
| char_lr | 0.791 | 0.736 | 0.706 to 0.764 | 0.787 | 0.204 | 0.316 |
| wordchar_svm | 0.784 | 0.733 | 0.702 to 0.762 | 0.788 | 0.221 | 0.375 |
| wordchar_lr | 0.788 | 0.736 | 0.707 to 0.765 | 0.788 | 0.212 | 0.321 |
| camelbert_da_top2 (partial FT) | 0.723 | 0.693 | 0.662 to 0.721 | 0.755 | 0.346 | 0.575 |

### Per-class results of the dev-selected classical model (`char_svm`), test split

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| EGY | 0.96 | 0.98 | 0.97 | 380 |
| GLF | 0.64 | 0.58 | 0.61 | 162 |
| LAV | 0.62 | 0.59 | 0.60 | 169 |
| NOR | 0.75 | 0.71 | 0.73 | 161 |
| MSA | 0.67 | 0.84 | 0.74 | 98 |

### Per-class results, transformer, test split

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| EGY | 0.97 | 0.97 | 0.97 | 380 |
| GLF | 0.58 | 0.52 | 0.55 | 162 |
| LAV | 0.62 | 0.51 | 0.56 | 169 |
| NOR | 0.62 | 0.64 | 0.63 | 161 |
| MSA | 0.64 | 0.92 | 0.75 | 98 |

### Normalisation ablation (`char_svm`)

| normalisation | test macro-F1 | external macro-F1 |
|---|---|---|
| none | 0.729 | 0.169 |
| light | 0.731 | 0.203 |
| heavy | 0.722 | 0.230 |

### Shortcut ablation (cue removed from train and test, model retrained)

| variant | test macro-F1 | 95% CI | F1 per class | cue removed at test time only |
|---|---|---|---|---|
| baseline (light) | 0.731 | 0.700 to 0.759 | {'EGY': 0.97, 'GLF': 0.61, 'LAV': 0.602, 'NOR': 0.73, 'MSA': 0.742} | 0.731 |
| no punctuation | 0.726 | 0.697 to 0.756 | {'EGY': 0.963, 'GLF': 0.612, 'LAV': 0.592, 'NOR': 0.728, 'MSA': 0.735} | 0.724 |
| places masked | 0.722 | 0.690 to 0.750 | {'EGY': 0.97, 'GLF': 0.587, 'LAV': 0.603, 'NOR': 0.711, 'MSA': 0.739} | 0.725 |
| no punctuation + places masked | 0.723 | 0.692 to 0.751 | {'EGY': 0.966, 'GLF': 0.591, 'LAV': 0.608, 'NOR': 0.715, 'MSA': 0.735} | 0.719 |

## How to read these numbers
- In-domain (El-Haj test, n=970): the best classical models reach about 0.73 macro-F1 (CIs overlap across the char/word-char models, so they are not distinguishable). Egyptian is easy (F1 0.97). Gulf vs Levantine is the main confusion (see `results/figures/cm_test_classical.png`), which matches linguistic expectation.
- The partially fine-tuned CAMeLBERT-DA did not beat the char n-gram SVM here. It trained only the top 2 layers for 2 epochs on 7.8k sentences, on CPU. That is not a fair test of what full fine-tuning would do, and no claim is made about it.
- Short text is hard: accuracy rises with length (see `results/analysis.json`).
- External test (ArSarcasm tweets, n=8,167): macro-F1 collapses to about 0.2 for the classical models. Part of this is domain shift (news comments to tweets), part is that ArSarcasm's dialect labels follow a different annotation process and the set is 67% MSA. The partially fine-tuned CAMeLBERT-DA holds up better out of domain (external macro-F1 0.346, CI 0.333 to 0.358) even though it is worse in-domain. That is a single-seed observation. Treat this set as a robustness check, not a benchmark.
- Shortcut check: removing punctuation and country names changes test macro-F1 by at most about 1 point (within the CIs). I expected the Gulf class to lean on "Kuwait" (it is a top Gulf feature), but the ablation does not show a large dependence.

## Limitations
- Yemeni is not a class. No openly licensed real-text Yemeni corpus was found (docs/DATA.md). `docs/NATIVE_EVAL.md` defines a native-speaker probe; until that file exists no Yemeni result is claimed.
- The five classes are broad families, not countries or cities. The corpus is small (about 8k training sentences) and its labels come from source-level assignment.
- The El-Haj corpus is a third-party re-upload with a CC-BY-4.0 tag and a research-only statement. It is not redistributed here.
- One run, one seed for the transformer. No significance test between models beyond the bootstrap CIs.

## Reproduce
```bash
pip install -e .[dev]
python scripts/run_baselines.py        # about 10 min on 2 CPU cores
python scripts/shortcut_ablation.py
python scripts/analyze.py
pip install torch transformers && python scripts/run_transformer.py 2   # about 17 min on CPU
python scripts/make_report.py
pytest -q
python -m dialectid.predict "شلونك اليوم؟"
pip install gradio && python app.py
```

## Next steps
Collect the native-speaker set (Yemeni, Gulf, Egyptian), add a Yemeni class if licensed data is found, full fine-tuning on a GPU, and city-level labels.

## Citation of data
El-Haj, Rayson, Aboelezz (2018), Arabic Dialect Identification in the Context of Bivalency and Code-Switching, LREC. Abu Farha and Magdy (2020), From Arabic Sentiment Analysis to Sarcasm Detection: The ArSarcasm Dataset.
