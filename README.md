# E-commerce Customer Purchase Prediction using Logistic Regression

A machine learning project in Python that predicts whether an online visitor will buy, using browsing behaviour. It analyses customer patterns, pre-processes the data, trains and evaluates logistic regression models, and turns the predictions into ideas for improving sales conversion.

**All data is synthetic and for learning only. It is not real customer data.**

## Project goal
Identify likely buyers from their browsing sessions so a business can target follow-ups (such as cart reminders and discounts) at the right people.

## Files
| File | Purpose |
|---|---|
| `purchase_prediction.ipynb` | Full analysis with code, charts and conclusions (open it on GitHub to read it with the results) |
| `ecommerce_purchase_data.csv` | 6,040 synthetic browsing sessions, including 40 duplicate rows and some missing values |
| `generate_data.py` | Script that creates the dataset, so it can be reproduced |
| `requirements.txt` | Python libraries needed |
| `conversion_by_segment.png`, `model_evaluation.png`, `feature_importance.png` | Charts from the notebook |

## Dataset
Each row is one browsing session.

| Column | Meaning |
|---|---|
| age, gender | Visitor details |
| device | Mobile, Desktop or Tablet |
| traffic_source | Organic Search, Paid Ads, Social Media, Email or Direct |
| visitor_type | New or Returning |
| pages_viewed, time_on_site_min, products_viewed | Browsing behaviour |
| items_in_cart, cart_value | Cart activity (Rs.) |
| discount_offered | 1 if a discount was offered |
| previous_purchases | Number of earlier purchases |
| **purchased** | **Target: 1 = bought, 0 = did not buy (about 10% of sessions)** |

## Method
1. **Check the data:** missing values, duplicates and class balance.
2. **Explore patterns:** conversion rate by traffic source, device, visitor type, discount and cart status.
3. **Pre-process:** remove duplicates, split into train and test sets (80/20, stratified), cap extreme time-on-site values, impute missing values (median or most frequent), scale numbers and one-hot encode categories. All of this is fitted on the training data only, to avoid leakage.
4. **Model:** logistic regression, compared with a class-weighted version, using 5-fold cross-validation.
5. **Tune the threshold:** because only 10% of sessions buy, the decision threshold is chosen on training data to maximise F1.
6. **Evaluate:** accuracy, precision, recall, F1, ROC-AUC, confusion matrix and ROC curve.
7. **Interpret and apply:** odds ratios, decile lift table, high-intent non-buyers and a scoring example.

## Results (on the sample data)
| Measure | Value |
|---|---|
| ROC-AUC (test) | 0.81 |
| Plain model at threshold 0.50 | Accuracy 0.90, recall 0.11, F1 0.18 |
| Tuned threshold (0.17) | Accuracy 0.84, precision 0.31, recall 0.52, F1 0.39 |
| Top 10% of sessions by score | 38.3% convert, against 9.9% overall |
| Top 30% of sessions by score | Contain 69.7% of all buyers |

![Evaluation](model_evaluation.png)
![Drivers](feature_importance.png)

**Key findings**
- Items in the cart, being a returning visitor, previous purchases and a discount offer raise the chance of buying the most.
- Email traffic converts best. Social media and paid ads convert worst. Mobile converts less than desktop.
- Accuracy alone is misleading because the data is imbalanced, so recall, precision and F1 matter.

**Recommendations**
1. Send cart reminders to high-score visitors (about 80% of high-intent non-buyers had items in their cart).
2. Offer discounts selectively to high-score visitors who have not had one (about 61%), instead of discounting everyone.
3. Focus retargeting on the top 30% of scored sessions.
4. Invest in email and returning customers, and review social and paid ad targeting.
5. Improve the mobile checkout.

## Run it
```
pip install -r requirements.txt
python generate_data.py        # optional: recreates the CSV
jupyter notebook purchase_prediction.ipynb
```

## Use your own data
Replace `ecommerce_purchase_data.csv` with a file that has the same columns (the target column `purchased` must be 0 or 1), then run the notebook again. Update the conclusions text to match your new results.

## Limitations
The data is synthetic and the model is simple. Next steps: add more features, compare with tree-based models such as random forest, and set the threshold using the real cost of contacting a visitor against the value of a sale.
