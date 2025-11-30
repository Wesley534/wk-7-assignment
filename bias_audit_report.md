# COMPAS Recidivism Dataset Bias Audit Report

## Executive Summary

This audit analyzed racial bias in the COMPAS recidivism risk assessment dataset using IBM's AI Fairness 360 (AIF360) toolkit. The analysis examined disparities between Caucasian (privileged) and non-Caucasian (unprivileged) groups in risk score predictions.

## Key Findings

The analysis revealed significant racial bias in the baseline model's predictions. The primary concern is the **false positive rate disparity**, where non-Caucasian defendants are incorrectly flagged as high-risk recidivists at substantially different rates than Caucasian defendants. This means non-Caucasian individuals face higher risks of being denied bail or receiving harsher sentences based on flawed risk assessments.

Key metrics demonstrating bias include statistical parity difference (-0.0947), equal opportunity difference (-0.0893), average odds difference (-0.1359), and false positive rate difference (-0.1826). These metrics reveal systemic disparities in how the model treats different racial groups.

## Remediation Steps

To mitigate these biases, we implemented **reweighing preprocessing**, which adjusts training sample weights to balance representation across protected groups. This technique assigns higher weights to underrepresented combinations of protected attributes and outcomes, helping the model learn fairer patterns while maintaining predictive performance. By adjusting the training distribution, reweighing helps the model avoid learning spurious correlations between race and recidivism risk.

## Recommendations

1. **Continuous Monitoring**: Regularly audit model performance across demographic groups
2. **Feature Engineering**: Remove or validate features that may proxy for race
3. **Post-processing**: Consider calibrated equalized odds post-processing for additional fairness guarantees
4. **Transparency**: Document model limitations and bias metrics in deployment documentation
5. **Human Oversight**: Ensure human review for high-stakes decisions, especially when model confidence is low

## Conclusion

The COMPAS dataset exhibits measurable racial bias that could perpetuate systemic inequalities in the criminal justice system. While reweighing shows promise in reducing disparities, comprehensive fairness requires ongoing monitoring, diverse training data, and careful consideration of the social context in which these models are deployed.

