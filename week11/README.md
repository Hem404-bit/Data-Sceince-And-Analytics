# Customer Segmentation & Churn Prediction

Week 11 project: group customers into segments with clustering, build a churn prediction model for each segment, tune it, and turn the results into business recommendations.

## Project structure

```
customer-segmentation/
├── customer_segmentation.ipynb     # main notebook (Day 1 → Day 7 + tests)
├── customer_churn.csv              # input data (500 customers)
├── segmentation_data.csv           # input + cluster labels + segment names
├── segment_profiles.md             # profile and strategy for each segment
├── model_evaluation_results.csv    # metrics for every segment and model
├── business_recommendations.pdf    # 2-page report for the business
├── images/                         # charts saved by the notebook
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv venv
venv\Scripts\activate            # Windows  |  source venv/bin/activate (Mac/Linux)
pip install -r requirements.txt
```

Open `customer_segmentation.ipynb` in VS Code, select the `venv` kernel and run all cells (about 2 minutes). Every output file above is regenerated.

## Method

| Step | What was done |
|---|---|
| Clustering features | `MonthlyCharges` and `TotalCharges`, scaled. Tenure is kept out because it is the main churn driver: clustering on it produces segments with no churners |
| Clustering algorithms | **K-Means** (Elbow + Silhouette), **Hierarchical** (Ward, dendrogram), **DBSCAN** (k-distance plot) |
| Choice | K-Means, k = 4: best silhouette (0.41) and Calinski-Harabasz, agrees with hierarchical (ARI 0.69). DBSCAN found no dense structure in this evenly spread data |
| Models | Random Forest per segment, `class_weight="balanced"` for the 10.6% churn rate |
| Tuning | `GridSearchCV` (max_depth, min_samples_leaf, max_features), optimising F1 |
| Evaluation | **Nested 5-fold stratified cross-validation**: every customer is scored by a model that never saw them, and tuning happens inside each fold, so scores aren't inflated |
| Comparison | Default vs tuned segment models vs one global model |

## Results

| Segment | Customers | Avg monthly | Churn rate | Revenue share |
|---|---|---|---|---|
| Premium Spenders | 137 (27%) | 158 | 16.8% | 38% |
| Rising Spenders | 123 (25%) | 155 | 11.4% | 34% |
| Budget Conscious | 124 (25%) | 67 | 7.3% | 15% |
| Loyal Value Seekers | 116 (23%) | 67 | 6.0% | 14% |

| Segment | Tuned segment F1 | Tuned segment ROC-AUC | Global model F1 | Recommended |
|---|---|---|---|---|
| Premium Spenders | 0.94 | 0.99 | 0.92 | Segment model |
| Rising Spenders | 0.80 | 0.97 | 0.82 | Global model |
| Budget Conscious | 0.84 | 0.99 | 0.89 | Global model |
| Loyal Value Seekers | 0.50 | 0.94 | 0.88 | Global model |

- Tuning raised F1 in every segment (by 0.02 to 0.28).
- Segment models win where there are enough churners to learn from; small segments do better with the global model, so a **hybrid** approach is recommended.
- Estimated impact (illustrative assumptions in the PDF): about **82,500** annual revenue at risk, about **24,400** protected, net benefit about **21,900**.

## Testing

The notebook ends with automated checks (cluster count, every segment has churners, metrics between 0 and 1, all output files exist, clustering is reproducible) and scores two new customers end to end: segment assignment → model choice → churn probability.

## Limitations

500 customers and 53 churners is a small dataset, and churn here is almost entirely explained by short tenure, so real-world performance will be lower. Results should be confirmed on more data.

## Screenshots

![Elbow and silhouette](images/02_elbow_silhouette.png)
![Cluster comparison](images/05_cluster_comparison.png)
![Segments](images/06_segments.png)
![ROC curves](images/08_roc_curves.png)
![Feature importance](images/09_feature_importance.png)
