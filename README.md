# COMPAS Dataset Bias Audit

This project performs a comprehensive bias analysis of the COMPAS Recidivism Dataset using IBM's AI Fairness 360 (AIF360) toolkit.

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the analysis script:
```bash
python analyze_compas_bias.py
```

This will:
- Load the COMPAS dataset from AIF360
- Train a baseline logistic regression model
- Analyze racial bias using multiple fairness metrics
- Apply reweighing preprocessing to mitigate bias
- Generate visualizations showing bias disparities
- Save visualizations to `bias_analysis_visualizations.png`

## Output

The script generates:
1. **Console output**: Detailed bias metrics for baseline and mitigated models
2. **Visualizations**: Four plots showing:
   - False Positive Rate by race group
   - True Positive Rate by race group
   - Bias metrics comparison
   - False Positive Rate disparity (main focus)

## Report

See `bias_audit_report.md` for a comprehensive 300-word report summarizing findings and remediation steps.

## Key Metrics Analyzed

- Statistical Parity Difference
- Equal Opportunity Difference
- Average Odds Difference
- False Positive Rate Difference
- False Negative Rate Difference
- True/False Positive Rates by group

## Fairness Interventions

The analysis includes:
- **Reweighing**: Preprocessing technique that adjusts sample weights to balance representation

## References

- AI Fairness 360: https://aif360.mybluemix.net/
- COMPAS Dataset: https://www.propublica.org/datastore/dataset/compas-recidivism-risk-score-data-and-analysis

