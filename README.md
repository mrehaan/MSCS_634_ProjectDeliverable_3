# MSCS-634 Project Deliverable 3

## Classification, clustering, and pattern mining

Mohammed Rehaan  
University of the Cumberlands | MSCS-634-B01: Advanced Big Data and Data Mining  
2026 Fall, Second Bi-term | Dr. Penmatsa

## Dataset and continuity

This phase uses the same UCI Bank Marketing dataset as Deliverables 1 and 2. The included
`data/processed/bank_marketing_cleaned.csv` is an exact copy of the Deliverable 1 cleaned
file (SHA-256:
`42e56af6dceae7b502beecdc676e95acd7a1d3a3c9b6b338d8fe2aa53e7d350e`).
After 12 exact duplicates were removed from the original 41,188 records, the cleaned
file contained 41,176 records and 21 columns. There were no null cells, while `unknown`
remained an explicit response category rather than an invented value. The outcome
`y=yes` occurred in 4,639 records (11.27%), which is important when interpreting
classification accuracy.

Deliverable 2 modeled `campaign` (current-campaign contact count) as a regression target.
In this phase, `campaign` is the current contact number for a prediction made at
the start of a recorded call, while `duration` is excluded because that value
would not be known until the conversation ended. The resulting analysis concerns
historical contact records rather than customers who have not yet entered a campaign.

Source: Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing*
[Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306

## Classification: held-out test results

An 80/20 stratified split produced 32,940 training records and 8,236 test records,
which kept the subscription share comparable across the two partitions. Numeric
scaling and one-hot encoding were fitted within each pipeline, including its
cross-validation folds, so the test records did not affect preprocessing.
Class-weighted logistic regression provided a linear comparison, while a decision
tree was tuned with three-fold stratified grid search using subscriber F1 as the
selection metric. The grid tested depths of 4, 8 and 12, leaf minimums of 50
and 200 and balanced versus unweighted classes. Balanced weights, depth 4 and
a 200-record leaf minimum gave the tree its highest training cross-validation
F1 of 0.4579; logistic regression reached 0.4500. Both models used the same
0.5 classification threshold on the untouched test partition.

| Model | Accuracy | Precision (yes) | Recall (yes) | F1 (yes) | ROC AUC | False positives | False negatives |
|---|---:|---:|---:|---:|---:|---:|---:|
| Balanced logistic regression | 0.8304 | 0.3593 | 0.6455 | 0.4617 | 0.8001 | 1,068 | 329 |
| Tuned decision tree | 0.8457 | 0.3837 | 0.6099 | 0.4711 | 0.7923 | 909 | 362 |

The tree had the higher subscriber F1 and made 159 fewer false-positive predictions,
whereas logistic regression had higher ROC AUC and recall, identifying 33 more
subscribers. The choice depends on the cost of unnecessary calls compared with
missed interested clients. A classifier that always predicted `no` would have
reached 0.8873 accuracy without identifying a single subscriber, which is why the
notebook reports confusion matrices and ROC curves alongside accuracy and F1.

## Clustering: observed segments

K-Means grouped records using standardized age, current contact number, previous
contact count and Euribor rate, while `y` and `duration` remained outside the
clustering inputs. A fixed sample of 2,000 records was used to compare silhouette
scores for k=2 through 5. The highest sampled score was 0.4497 at k=4, after
which K-Means was fitted on all 41,176 records and PCA was used only to display
the clusters in two dimensions.

| Cluster | Records | Main measured characteristics | Observed subscription rate |
|---|---:|---|---:|
| 0 | 25,387 | Almost no earlier contacts; 2.21 mean campaign contacts; mean Euribor 4.83 | 4.94% |
| 1 | 8,513 | No earlier contacts; 2.07 mean campaign contacts; mean Euribor 1.21 | 21.40% |
| 2 | 5,612 | Earlier contacts present; 1.27 mean prior contacts; mean Euribor 1.49 | 26.69% |
| 3 | 1,664 | 12.70 mean campaign contacts; virtually no earlier contacts; mean Euribor 4.71 | 3.97% |

Clusters 0 and 1 had few earlier contacts but substantially different Euribor
rates, while cluster 2 contained nearly all records with earlier contact histories.
Cluster 3 stood apart because its mean current-campaign contact count was much
higher. Subscription rates were calculated after clustering and were not used
to form the groups, so their differences do not show that changing a client's
cluster would change the outcome. The PCA plot is a two-dimensional view of
a model fitted on four variables and cannot show every part of that separation.

## Association rules and practical relevance

Apriori uses pre-call items derived from `contact`, `poutcome`, `housing`, age band,
current-contact-count band, and whether `previous > 0`, plus the observed outcome
as the consequent. The search uses minimum support of 1% and at most three items, followed by a
confidence threshold of 15% and a lift threshold above 1.2. Only rules with
one or two antecedent items and the single consequent `outcome=yes` are kept,
and a redundant conjunction is removed when it adds no matching records.
Sixteen rules remain under these conditions.
Some examples from the executed notebook:

| Antecedent -> subscribed | Matching records | Support | Confidence | Lift |
|---|---:|---:|---:|---:|
| `poutcome=success` | 894 | 2.17% | 65.11% | 5.78 |
| `contact=cellular AND poutcome=success` | 828 | 2.01% | 65.20% | 5.79 |
| `prior_contact=yes` | 1,499 | 3.64% | 26.65% | 2.37 |
| `age_band=over_55 AND contact=cellular` | 654 | 1.59% | 26.63% | 2.36 |

Confidence is the observed subscription rate among records matching the
antecedent, while lift compares that rate with the full-sample rate of 11.27%.
Support counts the share matching both sides. A prior successful campaign is
associated with later subscription, but the rule does not show that changing a
contact method would cause that result. These patterns could guide aggregate
review of outreach histories or motivate a prospective test, although overlapping
rules are not independent evidence. The top conjunction involving
`poutcome=success` differs little from the single-item success rule.

## Challenges and limitations

- **Sentinel inconsistency:** Although `pdays=999` is often described as "not
  previously contacted," 4,110 records have that value and `previous>0`
  (with `poutcome=failure`). This phase distinguishes `previous>0` (any earlier
  contact) from `pdays!=999` (known days since prior contact). It does not silently
  label all 999 records as never contacted.
- **Imbalance and leakage:** Class weighting, F1-based tuning, precision/recall,
  ROC AUC, and confusion matrices address the minority outcome; excluding
  post-call duration prevents a deceptively strong predictor.
- **Generalization and interpretation:** The data do not provide a reliable
  campaign year for a forward-time holdout. Random-split performance and
  observational rules can reflect economic conditions, campaign policy, and
  customer mix; prospective results may differ. The high-contact group is
  descriptive, not a basis for contacting those clients more often.
- **Ethics:** Age, contact history, and economic context can correlate with
  unequal access or protected characteristics. Before deployment, obtain a
  lawful privacy/consent basis, examine performance across affected groups,
  validate on later campaigns, and avoid using scores to deny services.

## Files and reproducibility

- `Mohammed_Rehaan_MSCS_634_ProjectDeliverable_3.ipynb`: executed notebook
  with source, output tables, detailed explanations, and embedded figures.
- `data/processed/bank_marketing_cleaned.csv`: local snapshot of Deliverable 1
  cleaned data, so the repository runs independently of the earlier repositories.
- `figures/`: five exported classification, clustering, and rule-mining graphics.
- `requirements.txt`: runtime dependencies.

From the project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook Mohammed_Rehaan_MSCS_634_ProjectDeliverable_3.ipynb
```
