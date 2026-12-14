# Model Card: Customer Churn Model

## Intended use
Predicts the probability that an active retail customer has no transactions at all in the next 3 months. It is used to prioritise retention actions, not to make credit decisions.

## Data
Transaction-level history of 12 months and the customer master table. Features are computed point-in-time at the cutoff date (observation window of 9 months, label window of 3 months) to avoid target leakage. Main features: recency, frequency and monetary value (RFM), activity trend over the last 3 versus previous 3 months, monthly activity slope, mobile share, product count, salary account and complaints.

## Validation
A logistic regression baseline and an XGBoost model were compared with stratified 5-fold cross-validation and a 25 percent holdout. The champion is selected by holdout AUC. The champion reached an AUC of about 0.84 (Gini 0.68, KS 0.54) with a top-decile lift of about 4.6. The simpler logistic regression was kept because it performed on par with XGBoost and is easier to explain to model risk.

## Monitoring and retraining
Population Stability Index (PSI) is computed monthly for every feature and for the score distribution. PSI below 0.1 is stable, 0.1 to 0.2 is a moderate shift and above 0.2 is significant. The model must be retrained when any key feature or the score distribution exceeds PSI 0.2, or at least every 6 months.

## Limitations
Customers with no transactions in the observation window are not scored. The model does not explain why a customer churns; reason codes come from coefficient contributions.
