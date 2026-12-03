# Predicting Outcomes in Food and Cosmetic Event Reports

**Project draft**

**Team:** Aisosa Omokaro, Valentin Schwarz, and Phineas Berdelis

## Research question

Can we use age, gender, product categories, symptoms, and product names to predict which outcomes are recorded in a report? Do embeddings from a pre-trained language model improve predictions compared with simple word features?

Our hypothesis is that embeddings capture similarities between related product names, even when the names use different words. For example, the model might represent `VITAMIN D` and `CHOLECALCIFEROL` in a similar way. We will test whether these similarities help predict outcomes, especially for names that were absent from the training data.

## Data and prediction task

[food_events.csv](food_events.csv) contains **50,000 rows and 38,987 unique reports**. A report can list more than one product, so we group rows by `report_id` before training and testing. We explore the data in [food_events.ipynb](food_events.ipynb).

We predict all **12 outcome labels** in the dataset. For each label, the training target is `1` if it appears in the report's `outcomes` field and `0` if it is absent from a recorded outcome list. We keep the explicit label `NONE` and check missing outcome values separately.

A report can have several outcomes at once. This is called **multi-label classification**. For example, a model could predict a 70% probability of an emergency room visit and a 55% probability of hospitalization for the same report. These are example values. The probabilities describe separate outcomes and do not have to add up to 100%.

## What the model uses

- **Age and gender:** Convert age to a common unit and account for missing values.
- **Product categories:** Record which product categories appear in each report.
- **Symptoms:** Split the symptom list into separate entries. Keep phrases such as `FEELING ABNORMAL` together as single symptoms.
- **Product names:** Use a pre-trained language model to turn each available name into an **embedding**, a list of numbers representing the text. If a report lists several product names, average their embeddings. Track whether a usable name is available.

The pre-trained model creates the product-name embeddings. We then train our own prediction model on those embeddings together with the other report features.

## What we compare

| Version | Inputs | What it tells us |
| --- | --- | --- |
| Baseline | Age, gender, product categories, and symptoms | How much can we predict without product names? |
| Product-name words | Baseline inputs plus words and word pairs from product names, weighted with TF-IDF | Do the words in product names improve predictions? |
| Product-name embeddings | Baseline inputs plus embeddings from the pre-trained model | Do pre-trained embeddings improve on the word features? |

We use **logistic regression** in all three versions and train one classifier per outcome. Keeping the classifier the same helps us measure the effect of changing the product-name features. Logistic regression produces probabilities. We can turn a probability into a yes/no prediction by choosing a threshold.

## How we evaluate the results

1. **Describe the data.** Plot how often each outcome occurs and use a heatmap to show which of the 12 outcomes appear together. Show how often age and product names are missing.
2. **Use the same test reports for all three versions.** Split the data after grouping by report ID. Fit TF-IDF and any preprocessing that learns from the data using the training reports only.
3. **Report results for all 12 labels.** Compare average precision for each label and show how many positive test cases it has. Some labels are rare. For example, congenital anomaly appears in only 34 reports in the full dataset, so its test result will be less stable.
4. **Check the probabilities.** Use a calibration plot for a common outcome such as hospitalization. If the model is well calibrated, about 30% of reports given a probability near 30% should have a recorded hospitalization.
5. **Look at unfamiliar names.** Compare results for reports with product names seen during training and reports with new names, where there are enough positive cases.

The results describe outcomes documented in the reports. Estimating the risk of an outcome for someone using a particular product would require data on how many people used it.

## Proposed team split

1. **Data and symptoms:** Prepare the reports and visualize symptoms and outcomes.
2. **Product names:** Build the TF-IDF features and embeddings, then inspect examples of similar names.
3. **Models and evaluation:** Train the three versions and compare their predictions and probability estimates.
