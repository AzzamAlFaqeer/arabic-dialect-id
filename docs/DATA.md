# Data sources and licence verification

Checked live on the Hugging Face Hub on 6 December 2026. Nothing from these datasets is copied into
this repository; `scripts/run_baselines.py` downloads them. Always re-check the licence on the source
page before redistributing anything.

| Role | Source | Licence as stated on the page | Notes |
|---|---|---|---|
| Train / dev / test | `drelhaj/Arabic-Dialects` (https://huggingface.co/datasets/drelhaj/Arabic-Dialects) | metadata tag CC-BY-4.0; the dataset card also says "released for research purposes only" | Re-upload of the corpus of El-Haj, Rayson and Aboelezz, LREC 2018 (UCREL, Lancaster). EGY, GLF, LAV, NOR, MSA. 10,102 rows in the published CSVs. The two statements differ, so this project uses it for research only and does not redistribute it. |
| External test only | `iabufarha/ar_sarcasm` (https://huggingface.co/datasets/iabufarha/ar_sarcasm) | MIT (card metadata) | ArSarcasm tweets (Abu Farha and Magdy, 2020) with a dialect field (egypt, gulf, levant, magreb, msa). Never trained on. Its dialect labels follow a different annotation process. |
| Pretrained encoder | `CAMeL-Lab/bert-base-arabic-camelbert-da` (https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-da) | Apache-2.0 | Pretrained on dialectal Arabic. |

## Not used, and why

- Yemeni text. No openly licensed, real-text, dialect-labelled Yemeni corpus was found. `eng7mi/yemeni-sentiment` is
  described as a private repository with licence "other" and unclear provenance. `lahga/arabic-dialects` states that
  more than half of its forms were first drafted by a language model, with Yemeni batches flagged for review.
  `saeedbark/hadrami-arabic-dialect-dataset` is a 1,000-entry lexicon, not running text.
  Consequence: Yemeni is not a trained class. See docs/NATIVE_EVAL.md for how it is probed.
- `Abdulrhman472001/Multi-Task-Arabic-Dialects-Dataset`: its card says the records are produced by a rule-based generator, so it is synthetic.
- MADAR, NADI text data: access is by licence agreement or tweet-ID rehydration, which is not available to a free, automated pipeline.
- Datasets with non-commercial or gated licences were not mixed in.

## Cleaning (counts in `results/data_audit.json`)

Rows under 3 or over 1,000 characters are dropped; duplicates are removed after normalisation; any dev/test row that
also appears in train is removed. The published split contained such overlap; removing it lowers scores but makes them honest.
