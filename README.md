# 🛡️ Insurance Risk Analytics — Client Engagement, 

### Emerging Risk Identification, Fraud Detection \& Exposure Modelling

Client analytics project for an insurance sector client at ISB IIDS. Covers
emerging risk signal detection, claims trend analysis, fraud detection ML,
risk segmentation, and a structured client risk insight report.

## Dataset

IBM Watson Auto Insurance Claims + Medical Insurance Cost (Kaggle)

* kaggle.com/datasets/buntyshah/auto-insurance-claims-data
* kaggle.com/datasets/mirichoi0218/insurance

Script ships with 5,000-policy synthetic dataset calibrated to actuarial benchmarks.

## Pipeline

1. Portfolio simulation (Motor, Property, Health, Liability, Cyber, Marine, Travel, Life)
2. Emerging risk signal identification (frequency trend, severity escalation, combined ratio)
3. Fraud detection (Logistic Regression, Random Forest, Gradient Boosting — AUC\~0.78)
4. Policyholder risk segmentation (K-Means → High Risk / High Value / Standard / Low Risk)
5. Client risk insight report with underwriting recommendations

## Setup

```bash
pip install -r requirements.txt
python insurance\_analytics.py
```

