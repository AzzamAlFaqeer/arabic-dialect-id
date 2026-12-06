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
