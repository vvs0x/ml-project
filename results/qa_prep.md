# Q&A preparation: likely questions and short answers

Backup slides in `slides/FDA_CAERS_final.pptx` that support an answer: B1 per-outcome results (Q14),
B2 training and early stopping, B3 threshold and confusion matrix, B4 robustness (Q10, Q11, Q12, Q13),
B5 clusters (Q17).

**1. Why SapBERT?**
SapBERT is PubMedBERT (a BERT model pretrained on biomedical papers) further trained on the UMLS
medical thesaurus, so that different names of the same medical concept get nearby vectors. Our
symptoms are standardised MedDRA terms (short medical phrases), which is exactly what it was built
for. The nearest-neighbour check confirms it: SEPSIS → septic shock, bacteraemia. A general sentence
model knows far less medicine. BioLORD was our fallback, but it wasn't needed.

**2. Why a temporal split and not a random one?**
In practice the model is trained on past reports and applied to new ones. A random split would mix
2016 reports into training, so the model would "know the future" (e.g. the talc / ovarian-cancer
wave), and the score would be too optimistic. The temporal split tests what we actually care about:
does it still work next year?

**3. Why AUC and not accuracy?**
The labels are rare: only ~6% of test reports involve death. A model that always says "no death" is
94% accurate and useless. ROC-AUC measures ranking: the probability that a random positive report
is scored above a random negative one (0.5 = chance). That matches triage, which is about putting
the serious reports first. PR-AUC focuses on the positives and is more sensitive for rare labels.

**4. What is an embedding?**
A list of numbers (a vector) that represents a piece of text, learned so that texts with similar
meaning get similar vectors. SapBERT gives each symptom 768 numbers. "Urticaria" and "pruritus" end
up close together, "urticaria" and "fracture" far apart. The network then works with those numbers
instead of with the words.

**5. Why one row per report?**
The raw file has one row per *product*, so a report with three products appears three times with the
same symptoms and outcomes. Keeping that would count the same person's outcome several times and
give more weight to multi-product reports. We keep one row per report, use the Suspect product, and
keep the number of products as a feature. (With a temporal split, all rows of a report are in the
same year anyway, but de-duplication is still needed for correct weighting.)

**6. What is target leakage, and what did you do about it?**
Leakage is when an input contains the answer. Some "symptoms" are really outcomes: DEATH,
HOSPITALISATION, COMPLETED SUICIDE, INTENSIVE CARE, INTUBATION. A model would learn "symptom DEATH →
outcome DEATH" and look excellent while being useless for a new report. We scanned the whole symptom
vocabulary with keywords, reviewed every match by hand, and removed 34 terms. The full list and reasons
are in `results/leak_scan.csv`. We kept genuine clinical conditions such as cardiac arrest and coma.

**7. Why `pos_weight`?**
With 1.5% positives for a label, a network minimising plain cross-entropy can get a low loss by
always predicting "no". `pos_weight` = #negatives / #positives multiplies the loss on positive
examples, so missing one death costs as much as many false alarms. It is the network version of
`class_weight="balanced"` in the logistic regression.

**8. What can the model NOT tell us?**
It cannot say whether a product is dangerous or causes an outcome. We only see people who had a
reaction *and* reported it. There is no information about the millions who used the product without
problems, and reporting is influenced by media and lawsuits (talc). It finds associations inside
reports, so it can rank incoming reports but cannot assess product safety.

**9. Did you use the test set for anything except the final evaluation?**
No. Hyperparameters, the pooling method, early stopping and the ANY_SERIOUS threshold were all
chosen on the 2015 validation year. The vocabulary, scalers, age median and the rare-symptom
threshold were fitted on training data only. Test numbers were only reported.

**10. How do you know the NN's advantage is not just luck?**
We bootstrapped the test set: we resampled the 8,449 reports with replacement 1,000 times and
recomputed the AUC difference each time. The 95% interval for macro-AUC is [+0.018, +0.037]. It
excludes 0, so the advantage is robust to the particular test sample. For ANY_SERIOUS alone the
interval [−0.002, +0.018] includes 0, and we say so.

**11. Isn't the rare-symptom result just the ovarian-cancer reports?**
We checked. Removing all ovarian-cancer reports from the rare group makes the NN's advantage
*larger* (+0.055 instead of +0.037). The DEATH improvement also survives: 0.814 → 0.881 without them.

**12. Is the comparison fair? The NN gets product names and LogReg doesn't.**
Good point, so we ran ablation (d): the NN with symptoms + tabular features only, the same
information as LogReg. It scores 0.761 vs 0.737, so most of the gain comes from the representation
and model, not from the product names. Product embeddings added only +0.003 on test.

**13. Why did product embeddings help on validation but not on test?**
Products change over time. In 2015 many products were similar to those seen before 2015; in 2016–17
there are new products and many redacted names (the talc reports). Knowledge about specific products
transfers poorly to the future, while knowledge about symptoms is stable.

**14. Why is the NN worse on DISABILITY?**
DISABILITY has few positives (491 in train) and its patterns seem to change between years. The
larger, more flexible NN can fit training-period patterns that do not hold later, while the simpler
LogReg is more stable. We report it honestly rather than hiding it inside the macro average.

**15. Why mean pooling, and what does it lose?**
A report has a variable number of symptoms, but the network needs a fixed-size input, so we average
the symptom vectors. We also tried mean + max (to keep the most extreme symptom). It was not better
on validation, so we kept the simpler one. The mean forgets which symptoms co-occur, and a single
severe symptom gets diluted among mild ones. Attention-based pooling would be a natural next step.

**16. Why logistic regression as the baseline?**
It is the standard, well-understood model for binary outcomes. It trains in seconds, and its
coefficients can be read directly (e.g. necrotising colitis, cardiac arrest and botulism raise the
risk of a serious outcome). A good baseline keeps the comparison honest: if a complex model cannot
beat it, the complexity isn't worth it.

**17. What do the clusters add?**
They show, without using labels, that the symptom embeddings group reports into meaningful types:
allergic/skin, gastrointestinal, systemic, choking, cancer. These types differ in serious rate (11%
to 35%). The silhouette score is low (0.17), meaning the groups overlap. This is a descriptive view,
not part of the prediction.
