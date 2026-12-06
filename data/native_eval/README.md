# Native-speaker evaluation set (to be written by a native speaker)

This folder holds the format for a small held-out set written and labelled by a native speaker of
Yemeni, Gulf and Egyptian Arabic. **No such file is committed yet.** Until a real file exists,
no result on Yemeni text is claimed anywhere in this repository.

Protocol (see docs/NATIVE_EVAL.md): sentences are written fresh (not copied from public datasets
or social media), 1 to 2 sentences each, everyday topics, and never used for training or tuning.

Columns of `native_eval.csv`: `text`, `dialect` (YEM, GLF, EGY), `variety` (optional free text, for
example Sanaani, Adeni, Hadrami, Najdi, Hijazi, Cairene), `topic`.
