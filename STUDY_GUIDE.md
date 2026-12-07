# Study guide: understand our project from zero

This guide is for presenting the project confidently **without having taken the module**. It explains
every idea in plain words, connects each idea to the slides, and tells you where to find things in the
code or notebook if the teacher asks to see them.

**How to use it this week**

1. Read **Part 1** (the story, 5 minutes). If you only read one part, read this one.
2. Read **Part 2** (the concepts) slowly, once. Every term on the slides is explained there.
3. Read **Part 4** (slide by slide) for the slides you present, then practise with the speaker notes
   in `slides/FDA_CAERS_final.pptx` (in PowerPoint: View → Notes). That's the deck we present:
   5 slides for the talk, then 5 **backup slides** (B1–B5) that we only show if a question needs a chart.
   (`slides/FDA_CAERS_5min.pptx` is the previous version without the network diagram and backups;
   it's kept just in case.)
4. Keep **Part 5** (where to find things) and **Part 7** (numbers) open during practice.

---

## Part 1: the whole project as a story (read this first)

The FDA (the US food and drug authority) collects **reports from people who had a bad reaction** after
eating a food, taking a dietary supplement, or using a cosmetic. A report lists the **symptoms**
(e.g. vomiting, rash), the **product**, its **category** (e.g. supplements, cosmetics), the person's
**age and gender**, and the **outcome**: what happened afterwards (visited a doctor, went to the ER,
went to hospital, died, …).

Some reports are serious, most are not. Reviewers can't read everything at once. **Our question:
can a computer predict, from a new report, how likely each outcome is, so the serious ones can be read
first?** That is the "learning task" (slide 1).

We got 50,000 rows of this data. We **cleaned it** (slide 2): merged rows belonging to the same report,
fixed messy fields, and removed "symptoms" like DEATH that would give away the answer.

We had an **idea (hypothesis)** (slide 3). A simple classic model only learns from symptoms it has seen
many times. A symptom that appears only 3 times in the data is basically invisible to it. But there are
AI models that have already "read" huge amounts of medical text and know that, for example, *sepsis* is
similar to *septic shock*. If we use such a model to describe the symptoms, our predictor should do better,
**especially on rare symptoms**.

We built **two models**: the simple classic one (baseline) and our AI-based one. We trained both on old
reports (up to 2014) and **tested them on newer reports (2016–17)** that they had never seen (slide 4).

**Result:** our model is better overall (score 0.764 vs 0.737), and, exactly as predicted, the
improvement comes from reports with **rare symptoms**. On reports with only common symptoms, both
models are equally good.

**Limits** (slide 5): the model finds patterns, not causes. And because only people who had a problem
send reports, it cannot say whether a product is safe. It can only help decide which reports to read first.

That's the whole project. Everything below explains the pieces.

---

## Part 2: the concepts, explained from zero

### Machine learning in one paragraph
Instead of writing rules by hand ("if symptom = X then serious"), we give the computer many **examples
with the correct answer** and it **learns the rules itself**. Later, it applies what it learned to new
examples it has never seen.

### Features and labels
- **Features** = the inputs the model looks at: symptoms, product, category, age, gender.
- **Labels** (or targets) = the answers we want it to predict: the outcomes (ER visit yes/no, death yes/no, …).

### Supervised learning
Learning from examples **where the correct answer is known** (we know the outcome of every past report).
The opposite, **unsupervised learning**, finds structure without answers (our clustering extra, see below).

### Classification, and what "multi-label" means
- **Classification** = predicting a category (here: yes/no) rather than a number.
- **Multi-class** = pick exactly ONE answer out of several (like "which animal is in the photo").
- **Multi-label** = several independent yes/no questions at once. One report can be ER visit = yes
  AND hospitalisation = yes AND death = no. **Ours is multi-label**, with 8 labels.

### Our 8 labels
Visited a health-care provider · visited an ER · hospitalisation · life-threatening · death ·
disability · required intervention (to prevent permanent damage) · **ANY_SERIOUS**: our own label,
"yes" if any serious outcome happened (hospital, death, life-threatening, disability, intervention,
or congenital anomaly). We kept only outcomes with at least 200 "yes" examples in training, because
the model can't learn from too few examples. All 8 passed.

### Probability and threshold
The model doesn't just say yes/no; it gives a **probability** (e.g. "ER visit: 62%"). To turn that
into a decision we choose a **threshold** (e.g. "flag everything above 42%").

### Training, validation and test sets
We split the data into three parts:
- **Training set**: the examples the model learns from.
- **Validation set**: used to make choices (which settings work best) and to decide when to stop training.
- **Test set**: kept locked away until the very end, used **once** to measure the final quality.

Why? If you test on data that influenced your choices, the score looks better than it really is,
like a student who has seen the exam questions in advance.

### Temporal split (ours) vs. random split
We split **by time**: train = reports up to 2014, validation = 2015, test = 2016–2017. This mimics real
use: you learn from the past and predict the future. A random split would mix future reports into
training and make the score look too good.

### Target leakage
When an input secretly contains the answer. Some "symptoms" in the data are really outcomes, e.g.
"DEATH" or "HOSPITALISATION". With them, the model would "predict" death from the word *death*: a
perfect score, and useless in practice. We found and removed **34** such terms.

### One-hot encoding (used by the baseline)
Turning categories into 0/1 columns. For symptoms: one column per symptom, 1 if the report mentions
it, else 0. Problem: we only make columns for symptoms seen **at least 20 times** in training (419 of
them), because the model can't learn anything reliable from fewer examples. **Rarer symptoms have no
column, so the baseline ignores them.** This is the weakness our hypothesis targets.

### Logistic regression (our baseline model)
A classic, simple model. It gives every feature a **weight** (how much it pushes towards "yes" or
"no"), adds them up, and squeezes the sum into a probability between 0 and 1 with an S-shaped
function called the **sigmoid**. We train one logistic regression per label (8 in total).
"Balanced class weights" means rare "yes" examples count as much as the many "no" examples.
Why it's the baseline: standard, fast, easy to interpret, the bar a fancier model must beat.

### Embedding
A way to turn a word or phrase into a **list of numbers** such that **similar meanings get similar
numbers**. Picture a map where "sepsis" and "septic shock" are close together and "rash" is far away.
Each symptom becomes 768 numbers. The computer can then see that a rare symptom is "close to" common
ones it knows well.

### Language model, BERT, SapBERT, MiniLM
- A **language model** is an AI trained on huge amounts of text, which learned how words relate.
- **BERT** is a famous type of language model.
- **SapBERT** is a BERT trained on medical research papers and then specifically on **medical synonyms**,
  so terms meaning the same thing get very similar numbers. Perfect for our symptom names.
- **MiniLM** is a small general language model; we use it for **product names** (384 numbers each).
  It mostly recognises different spellings of the same product.
- We **did not train these models**; we only used them to turn text into numbers ("pretrained").

### Neural network (our model)
A model made of **layers of simple calculation units ("neurons")**. Each neuron takes numbers in,
multiplies them by weights, adds them up and passes the result on. Stacking layers lets the network
learn complicated patterns that a single logistic regression can't.

Ours (a "multi-layer perceptron", MLP) looks like this:

```
1,200 input numbers  →  512 neurons  →  128 neurons  →  8 outputs (one per outcome)
(768 symptom + 384 product + 48 other features)
```

- **ReLU**: a simple rule inside each neuron: negative values become 0. It is what lets the network learn non-straight-line patterns.
- **Dropout (0.3)**: during training, randomly switch off 30% of neurons each time, so the network
  can't rely on memorising; it's forced to learn general patterns.
- **Sigmoid outputs**: each of the 8 outputs is squeezed into a probability (0–1), independently,
  because the outcomes are independent yes/no questions.
- In fact, a logistic regression is the simplest possible neural network: inputs → one output with a sigmoid.

### How a neural network learns: loss, gradient descent, Adam, epochs
- The **loss** measures how wrong the predictions are (ours: "binary cross-entropy", the standard
  loss for yes/no predictions).
- **Gradient descent** nudges all weights a tiny bit in the direction that reduces the loss, over and
  over. **Adam** is a popular, smarter version of gradient descent.
- One **epoch** = one pass over all training examples.

### Weighted loss (`pos_weight`)
Deaths are only 2.6% of reports. A network could get a low loss by always answering "no death". So
we make **mistakes on the rare "yes" cases count more** (weight = number of no's ÷ number of yes's).

### Overfitting and early stopping
**Overfitting** = memorising the training data instead of learning general patterns, like memorising
the answers of the practice exam. After each epoch we check the score on the validation year; when it
stops improving (5 epochs in a row) we **stop and keep the best version**. That's **early stopping**.
Backup slide B2 shows it: the training error keeps falling for 12 epochs, but the validation score peaks
at epoch 7 (0.772) and then drops, so we keep epoch 7.

### Hyperparameters and the search
Settings we choose rather than learn: layer sizes, dropout, learning rate (how big each nudge is).
We tried **12 combinations** and picked the best on validation. All 12 scored within 0.01 of each other,
so the result doesn't depend on lucky settings.

### ROC-AUC (our main score)
**Why not accuracy?** If only 2.6% of reports involve a death, a model that always says "no death" is
97% accurate and completely useless.
**ROC-AUC** asks: if I take one report WITH the outcome and one WITHOUT it, how often does the model give
the first one the higher score? **0.5 = coin flip, 1.0 = perfect.** It measures how well the model
**ranks** reports, which is exactly what triage needs.
**Macro-AUC** = the average AUC over our 8 outcomes, so rare outcomes count as much as common ones.
(PR-AUC is a related score that focuses on the "yes" cases; it's in the notebook, not on the slides.)

### Bootstrap and confidence interval ("is the difference real?")
Our test set is one sample of reports; another sample would give slightly different scores. So we
**randomly re-drew the test reports 1,000 times** (with replacement), recomputed the difference each
time, and looked at the middle 95% of those differences: the **95% confidence interval**. Ours is
+0.018 to +0.037. **It doesn't include 0**, so the improvement is very unlikely to be luck.

### Ablation
Testing what each part contributes by **adding or removing one input at a time** (symptoms only →
+ product → + age/gender/category). It shows which pieces matter. Backup slide B4 shows the result.

### Clustering, k-means, silhouette, UMAP (unsupervised extra, backup slide B5)
- **Clustering** groups similar reports without using the answers.
- **k-means** splits data into *k* groups around *k* centre points.
- The **silhouette score** measures how well separated the groups are; we tried k = 4 to 10 and k = 5 was best.
- **UMAP** squeezes the 768 numbers per report into 2 so we can draw them as a map.
- We found 5 groups: allergic/skin, gastrointestinal, systemic (heart/liver/hair), choking, cancer.

---

## Part 3: what the project did, step by step (and where it is)

The whole project runs in one notebook, `notebooks/project.ipynb`, which calls the Python files in
`src/`. The notebook has numbered sections; the table below matches them.

| # | Step | What & why (plain words) | Notebook section | Code |
|---|---|---|---|---|
| 1 | Load & clean | Merge product rows into one row per report (so a person isn't counted 3×), convert ages to years, fix gender spellings, fill missing categories | "1. Data preparation" | `src/data.py`: `clean_rows` (line 68), `collapse_reports` (93) |
| 2 | Labels | Make the 8 yes/no answer columns from the outcomes text | "Labels" (in section 1) | `src/data.py`: `build_labels` (115); label list in `src/config.py` line 26 |
| 3 | Remove leakage | Find symptom terms that are really outcomes and remove them (34 terms) | "Target leakage" (in section 1) | list + reasons: `src/config.py` `LEAK_TERMS` (line 68); `src/data.py` `remove_leaks` (136); full table `results/leak_scan.csv` |
| 4 | Time split | Train ≤ 2014, validation 2015, test 2016–17 | section 1 (printed counts) | `src/data.py`: `temporal_split` (146) |
| 5 | Explore data | Charts: reports per year, age, outcome frequency, serious rate by category, top symptoms | "2. Exploratory data analysis" | `src/eda.py`; images in `figures/eda_*.png` |
| 6 | Baseline | One-hot symptoms + other features → logistic regression | "3. Baseline" | `src/baseline.py`: `build_symptom_vocab` (25), `fit_logreg` (69) |
| 7 | Embeddings | SapBERT for symptoms, MiniLM for products; check that similar terms are close | "4. Embeddings" (neighbour table) | `src/embeddings.py`: `symptom_term_vectors` (58), `nearest_neighbours` (126); `results/embedding_neighbours.csv` |
| 8 | Neural network | Build and train the network; try 12 settings; ablations | "5. Neural network" | `src/model_nn.py`: `MLP` (48), `train_mlp` (78, weighted loss at line 89), `SEARCH_GRID` (124) |
| 9 | Evaluate | Scores on 2016–17, rare vs. common symptoms, bootstrap, triage threshold | "6. Evaluation on the test set" | `src/evaluate.py`: `rare_symptom_mask` (49), `bootstrap_difference` (69) |
| 10 | Clusters (extra) | Group reports by symptom similarity | "7. Unsupervised extra" | `src/clusters.py` |
| 11 | Save results | All numbers to CSV files | "8. Save the final numbers" | `results/metrics.csv`, `results/key_numbers.json` |

---

## Part 4: slide by slide, what you're saying and what it means

The word-for-word script for each slide is in the **speaker notes** of `slides/FDA_CAERS_final.pptx`
(each about 1 minute; 5 minutes total), followed by "IF ASKED" answers.

### Slide 1: "Which reports should the FDA read first?" → learning task
- **What it shows:** input (a report) → model → output (8 probabilities); "multi-label".
- **What you need to understand:** features vs. labels, multi-label, why triage is the motivation (Part 2).
- **If she wants to see it:** the 8 labels are in `src/config.py` (line 26); the label counts are in
  notebook section 1, "Labels".

### Slide 2: "38,987 reports. One in four is serious." → understanding the data
- **The chart:** % of reports that are serious, per product category. Supplements 36%, nuts 8%:
  so the category matters, which is why it's a feature.
- **"50k → 39k":** 50,000 rows were one row per *product*; we merged them into 38,987 *reports*.
- **"34":** symptoms removed because they leak the answer (target leakage).
- **"11 → 1,769":** ovarian-cancer reports (linked to talc powder lawsuits): 11 in the training
  years, 1,769 in the test years. Shows that reporting changes over time, and it makes these
  symptoms "rare" for the model.
- **If she wants to see it:** notebook section 2 (all charts), `figures/eda_serious_by_category.png`,
  the removed-terms table in notebook section 1 or `results/leak_scan.csv`.

### Slide 3: "Medical AI should help most on rare symptoms" → hypothesis & model
- **Left card (baseline):** one-hot + logistic regression; ignores symptoms seen fewer than 20 times.
- **Right card (ours):** SapBERT embeddings + neural network; "SEPSIS ≈ septic shock (0.77)" means
  their embeddings are very similar (0.77 on a scale where 1 = identical direction).
- **The network diagram (how to read it, left to right):**
  - *The three input chips:* each report becomes 1,200 numbers: 768 from SapBERT for the symptoms
    (the average of the report's symptom vectors), 384 from MiniLM for the product name, and 48 for
    age, gender, product category and a few counts.
  - *The circles:* the layers of the network. The circles are only a drawing; the real sizes are the
    numbers underneath: **1,200 inputs → 512 → 128 → 8 outputs**. Each grey line is a weight, a number
    the network learns. Every unit in a layer is connected to every unit in the layer before.
  - *The 8 lime circles:* one probability per outcome (ER visit, hospital, death, … any serious).
  - *If she asks "what happens inside one circle?":* it takes a weighted sum of everything in the layer
    before, then applies ReLU (negative → 0). The outputs use a sigmoid, which turns a number into a
    probability between 0 and 1. "Training" = adjusting all the weights so the probabilities match
    the real outcomes of the 25,876 training reports.
- **The "why" line:** SapBERT is built for medical terms; the neural network can learn from 1,200 numbers;
  the weighted loss stops it from always saying "no" to rare outcomes.
- **If she wants to see it:** the neighbour table in notebook section 4; the network in
  `src/model_nn.py` (class `MLP`, line 48); training in `train_mlp` (line 78).

### Slide 4: "It works, and exactly where we predicted" → validation
- **The coloured bar:** the time split (train ≤ 2014 / tune 2015 / test 2016–17).
- **0.764 vs 0.737:** average AUC over the 8 outcomes on the test years: ours vs. baseline.
  "Significant (bootstrap)" = the 1,000-resample check says it's not luck.
- **The chart:** test reports split into "has a rare symptom" vs. "only common symptoms".
  Ours wins clearly on rare (+0.037), and both models tie on common (+0.001). That's the hypothesis confirmed.
- **If she wants to see it:** notebook section 6: "Rare-symptom analysis" and "Is the difference
  real? Bootstrap", plus `results/rare_symptom_groups.csv` and `results/bootstrap_ci.csv`.

### Slide 5: "Medical AI helps exactly where our data is thin" → conclusion
- **+0.027:** overall improvement in AUC.
- **"≠ cause":** the model finds patterns in reports, not causes; only reactions get reported, so it
  says nothing about whether a product is safe.
- **"Retrain":** reporting changes over time (the talc wave), so a real system must be updated regularly.
  "Smarter symptom pooling": we average a report's symptom numbers; a smarter model could weight the important ones.
- **If she wants to see it:** limitations are written out in `results/summary.md` (end).

### Backup slides B1–B5 (after "Thank you. Questions?", only if asked)
We don't present these, but they're the "real ML statistics" in case a question needs a chart. Each
backup slide's notes start with **WHEN TO SHOW** (which question it answers) and a ~30-second **SCRIPT**.
**How to jump there during the slide show:** type the slide number and press Enter (B1 = 7, B2 = 8,
B3 = 9, B4 = 10, B5 = 11), or press Esc and click the slide. To go back, type 5 + Enter.

- **B1, results per outcome (slide 7):** the AUC for each of the 8 outcomes, baseline (grey) vs. ours
  (lime). Ours is better on 6 of 8. Biggest gain: death, 0.69 → 0.87. Worse: disability, 0.68 → 0.60.
  About equal: health-care visit. The average of the 8 is the 0.764 vs. 0.737 from slide 4.
- **B2, training (slide 8):** left: the training error ("loss") goes down every epoch. Right: the
  score on the 2015 validation year goes up, peaks at epoch 7 (0.772) and then drops. That drop is
  **overfitting** (memorising the training reports). Early stopping keeps the weights from epoch 7.
- **B3, as a triage tool (slide 9):** a **confusion matrix** for "any serious" on the test years.
  The threshold 0.42 was chosen on 2015 and then applied unchanged. Of 2,106 serious reports, ours
  catches 1,370 (65%, the **recall**) and misses 736. It flags 40% of all reports, and 41% of the
  flagged ones are really serious (the **precision**), vs. 25% overall, so a reviewer finds serious
  cases about 1.6× as often as in random order. Be honest: the baseline catches a bit more (69%) but
  flags more reports (45%); for this one label the two models are about equal.
- **B4, is the gain real? (slide 10):** the chart is the **ablation**: the network with fewer inputs.
  The important bar is "final without product" (0.761): same information as the baseline (0.737) and
  it still wins, so the comparison is fair. "Symptoms only" (0.727) is below the baseline because the
  baseline also gets age, gender and category. Right side: the bootstrap range (+0.018 to +0.037,
  never 0, so not luck), the rare-symptom gain without ovarian-cancer reports (+0.055, so not just
  the talc wave), and all 12 hyperparameter settings within 0.764–0.772 (so not lucky tuning).
- **B5, report types (slide 11):** unsupervised, so no labels were used. Each dot on the map is a
  report; UMAP squeezes its 768 numbers into 2 so we can draw it. The colours are the 5 groups k-means
  found. The map is zoomed to the centre (81% of the dots), because the cancer reports form small
  separate islands at the edge (full map: `figures/clusters_umap_kmeans.png`). The bars show that the
  types differ a lot in how often they're serious: 11% (choking) to 35% (systemic). Silhouette 0.17
  means the groups overlap, so this describes the data and isn't part of the prediction.

These charts are drawn in the slide style, but they're the same numbers as the notebook figures
(`figures/eval_per_label_auc.png`, `nn_training_curve.png`, `eval_confusion_any_serious.png`,
`eval_ablation.png`, `clusters_umap_kmeans.png`).

---

## Part 5: "Can you show me …?" (quick lookup)

First choice: jump to the backup slide if there is one (type its number + Enter). Use the notebook
only if she wants to see code or a table.

| She asks to see… | Backup slide | Open this |
|---|---|---|
| the code overall | – | `notebooks/project.ipynb`, already run, all outputs visible; scroll to the section |
| how you cleaned the data | – | notebook section 1; `src/data.py` |
| which symptoms you removed and why | – | notebook section 1 "Target leakage", or `results/leak_scan.csv` |
| more plots of the data | – | notebook section 2, or the `figures/` folder (`eda_*.png`) |
| the baseline model | – | notebook section 3; `src/baseline.py` line 69 |
| that the embeddings make sense | – | notebook section 4, neighbour table (SEPSIS, VOMITING, URTICARIA, products) |
| the neural network | slide 3 (diagram) | `src/model_nn.py`: `MLP` (line 48), `train_mlp` (line 78) |
| how the network was trained / overfitting | B2 | notebook section 5, training-curve cell; `figures/nn_training_curve.png`; `src/model_nn.py` `train_mlp` (line 78) |
| the hyperparameter search | B4 | notebook section 5; `results/hparam_search.csv` |
| what each input contributes (ablation) | B4 | notebook section 5 "Final model and ablations"; `figures/eval_ablation.png` |
| scores per outcome | B1 | notebook section 6, first table; `figures/eval_per_label_auc.png` |
| the rare-symptom test | slide 4 | notebook section 6 "Rare-symptom analysis"; `figures/eval_rare_vs_common.png` |
| the confidence intervals | B4 | notebook section 6 "Bootstrap"; `results/bootstrap_ci.csv` |
| a yes/no decision / confusion matrix | B3 | notebook section 6 "ANY_SERIOUS: the triage view"; `figures/eval_confusion_any_serious.png` |
| which features raise the risk | – | notebook section 6 "Interpretation"; `figures/eval_logreg_coefficients.png` |
| the clustering | B5 | notebook section 7; `figures/clusters_umap_kmeans.png` |
| all final numbers | – | `results/summary.md` (written summary) or `results/metrics.csv` |

Tip: before presenting, open the notebook in Jupyter or VS Code (it shows all outputs without running
anything) and keep it in a second window.

---

## Part 6: how to use the project yourself

1. **Look without running anything:** open `notebooks/project.ipynb` in VS Code, or on GitHub in the
   browser. All outputs and charts are saved in it.
2. **Run it yourself** (takes about 8 minutes, see `README.md`):
   ```bash
   uv sync                     # installs everything (once)
   cd notebooks
   uv run jupyter notebook project.ipynb    # then "Run All"
   ```
3. **Change something and see what happens** (good for learning). Do this in a **copy of the project
   folder**, because rerunning overwrites the results, figures and notebook that match the slides. In the
   copy's `src/config.py`, change `MIN_SYMPTOM_FREQ = 20` (line 59) to e.g. 50, rerun, and compare the new
   numbers in `results/` with the originals (this changes both how many symptoms the baseline knows and
   which symptoms count as "rare").
4. **Written results:** `results/summary.md` has all numbers in tables; `results/qa_prep.md` has
   17 likely questions with answers.

---

## Part 7: numbers cheat sheet

| What | Number |
|---|---|
| Raw rows → reports | 50,000 → 38,987 |
| Train / validation / test reports | 25,876 (≤ 2014) / 4,662 (2015) / 8,449 (2016–17) |
| Outcomes predicted | 8 |
| Serious reports overall | 25% (one in four) |
| Reports involving a death | 2.6% |
| Leaking symptom terms removed | 34 |
| Symptoms the baseline knows (seen ≥ 20× in training) | 419 |
| Numbers per symptom (SapBERT) / per product (MiniLM) | 768 / 384 |
| Network | 1,200 inputs → 512 → 128 → 8 outputs |
| Overall test AUC: ours vs. baseline | **0.764 vs 0.737** (+0.027, 95% CI +0.018 to +0.037) |
| Gain on reports with a rare symptom | **+0.037** (CI +0.022 to +0.054) |
| Gain on reports with only common symptoms | +0.001 (no real difference) |
| Rare-symptom gain without ovarian-cancer reports | +0.055 |
| Without product names (fair comparison) | 0.761 vs 0.737 |
| Weak spots | Disability worse (0.60 vs 0.68); "any serious" alone +0.008, not significant |
| Ovarian-cancer (talc) reports: train vs. test years | 11 vs 1,769 |
| Serious rate: supplements vs. nuts | 36% vs 8% |
| Outcomes where ours is better (B1) | 6 of 8; death 0.69 → 0.87; disability 0.68 → 0.60 |
| Early stopping (B2) | best epoch 7 of 12, validation AUC 0.772 |
| Triage, "any serious", threshold 0.42 (B3) | catches 65% (1,370 of 2,106), flags 40% of reports, 41% of flagged are serious, 1.6× |
| Ablation (B4) | symptoms only 0.727 · + product 0.733 · final 0.764 · final without product 0.761 |
| Hyperparameter settings (B4) | 12 tried, validation AUC 0.764–0.772 |
| Clusters (B5) | 5 types, serious 11% (choking) to 35% (systemic), silhouette 0.17 |

---

## Part 8: a simple plan for this week

1. **Day 1:** read Parts 1 and 2. Write down every word you still don't get and ask (a teammate, or me).
2. **Day 2:** read Part 4 for your slides, then read your slide's script aloud 3 times. After that,
   say it in your own words without reading.
3. **Day 3:** do a full timed run-through together (target: 5 minutes). Then quiz each other with the
   table of "why" questions in `results/qa_prep.md`. Practise jumping to a backup slide in slide show
   (type 7 + Enter, then 5 + Enter to go back) and explaining it in 30 seconds.
4. **On the day:** presenter view on, notebook open in a second window, and say the weak spots
   yourselves before she asks. It shows you understand your results.

**If you can explain these four things in two sentences each, you're ready:** what an embedding is,
what AUC measures and why not accuracy, why we split by time, and what target leakage is.
