# Improved Model Summary

Selected candidate: `regularized_depth5__zero_plus_missing_flags`.

- Feature count: 694
- Derived missing flags: 343
- Primary threshold: 0.5
- Tuned threshold: 0.27

## Validation Metrics

| scope | threshold_mode | threshold | f1 | pr_auc | roc_auc | precision | recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| master_validation_default | default_0_5 | 0.5000 | 0.8655 | 0.9400 | 0.8685 | 0.9038 | 0.8302 |
| master_validation_tuned | validation_f1_tuned | 0.2700 | 0.9027 | 0.9400 | 0.8685 | 0.8515 | 0.9605 |

## Panel External Metrics

| dataset | threshold_mode | threshold | f1 | pr_auc | roc_auc | precision | recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| KANSER | default_0_5 | 0.5000 | 0.7368 | 0.8429 | 0.9198 | 0.6087 | 0.9333 |
| KANSER | validation_f1_tuned | 0.2700 | 0.6977 | 0.8429 | 0.9198 | 0.5357 | 1.0000 |
| KANSER | panel_recommended | 0.5000 | 0.7368 | 0.8429 | 0.9198 | 0.6087 | 0.9333 |
| PAH | default_0_5 | 0.5000 | 0.8182 | 0.8317 | 0.8184 | 0.7326 | 0.9265 |
| PAH | validation_f1_tuned | 0.2700 | 0.8024 | 0.8317 | 0.8184 | 0.6768 | 0.9853 |
| PAH | panel_recommended | 0.5000 | 0.8182 | 0.8317 | 0.8184 | 0.7326 | 0.9265 |
| CFTR | default_0_5 | 0.5000 | 0.9143 | 0.9696 | 0.9689 | 0.8889 | 0.9412 |
| CFTR | validation_f1_tuned | 0.2700 | 0.9189 | 0.9696 | 0.9689 | 0.8500 | 1.0000 |
| CFTR | panel_recommended | 0.2700 | 0.9189 | 0.9696 | 0.9689 | 0.8500 | 1.0000 |
