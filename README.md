# Credit Card Fraud Detection: SVM & Threshold Optimization

## Project Overview
This project focuses on detecting highly imbalanced fraudulent credit card transactions (0.17% of the dataset). The primary objective was to maximize **Recall** using a Support Vector Machine (SVM) to ensure malicious transactions are caught, rather than blindly optimizing for accuracy.

## Engineering Challenges & Solutions
1. **The "Distance Domination" Problem:** - **Challenge:** The `Amount` feature had extreme outliers (Max: $25,000+), while PCA features (`V1-V28`) were scaled between roughly -5 and 5. This massive range difference would destroy the Euclidean distance calculations required for SMOTE and the SVM's RBF kernel.
   - **Solution:** Applied a `log1p` transformation to the `Amount` column to compress the power-law distribution, followed by `RobustScaler` on both `Amount` and `Time` to align them with the `V1-V28` PCA features without losing the outlier signal.

2. **Precision-Recall Tradeoff:**
   - **Challenge:** The default SVM decision boundary (0) yielded poor Recall (0.44), missing over 50% of the fraud cases.
   - **Solution:** Extracted the `decision_function` scores and analyzed the Precision-Recall curve. Shifted the classification threshold to prioritize Recall, successfully doubling the fraud detection rate to 78%.

## Tech Stack
* Python, Scikit-Learn, Imbalanced-Learn (SMOTE), Pandas, Seaborn