# Native-speaker evaluation protocol

Why: the public corpora contain no openly licensed real Yemeni text, and their labels were assigned by
heuristics at the source level. A small set written by a native speaker gives an independent check.

Rules
1. Write sentences yourself. Do not copy from datasets, tweets or chats.
2. 30 to 50 sentences per dialect (Yemeni, Gulf, Egyptian), 1 to 2 sentences each, everyday topics
   (food, travel, work, family, studies, complaints, questions). Include some short ones (4 to 6 words).
3. Label the dialect and, if you know it, the regional variety.
4. Do not look at the model's outputs while writing. These rows are never used for training or
   tuning. They are scored once.
5. Report n per class and the confidence interval. With n=40 a single sentence moves recall by 2.5 points,
   so differences smaller than about 10 points are not meaningful.

Reading the result
- GLF and EGY: recall of the correct class.
- YEM: the model has no Yemeni class. The table shows which classes Yemeni sentences are assigned to.
  That is a description of the model's blind spot, not an accuracy.
