# Official-like metrics - panel blend

Kaynak run: `ensemble/seyitkaangunes_28.05.2026-01.08`. Bu skorlar hidden test degil; aligned OOF tahminleri uzerinden hesaplanmistir.

## Metrikler
| scope        | threshold_policy     | threshold | accuracy | balanced_accuracy | mcc    | f1     | precision | recall_sensitivity | specificity | roc_auc | pr_auc |
| ------------ | -------------------- | --------- | -------- | ----------------- | ------ | ------ | --------- | ------------------ | ----------- | ------- | ------ |
| cftr         | threshold_0.5        | 0.5000    | 0.8829   | 0.7270            | 0.5726 | 0.9312 | 0.8889    | 0.9778             | 0.4762      | 0.8847  | 0.9704 |
| cftr         | panel_best_threshold | 0.5169    | 0.8919   | 0.7508            | 0.6109 | 0.9362 | 0.8980    | 0.9778             | 0.5238      | 0.8847  | 0.9704 |
| kanser       | threshold_0.5        | 0.5000    | 0.8789   | 0.8456            | 0.7108 | 0.9141 | 0.8961    | 0.9328             | 0.7583      | 0.9100  | 0.9476 |
| kanser       | panel_best_threshold | 0.4991    | 0.8789   | 0.8456            | 0.7108 | 0.9141 | 0.8961    | 0.9328             | 0.7583      | 0.9100  | 0.9476 |
| master       | threshold_0.5        | 0.5000    | 0.8325   | 0.7345            | 0.5393 | 0.8921 | 0.8451    | 0.9446             | 0.5243      | 0.8507  | 0.9264 |
| master       | panel_best_threshold | 0.4223    | 0.8298   | 0.7070            | 0.5273 | 0.8931 | 0.8274    | 0.9702             | 0.4437      | 0.8507  | 0.9264 |
| pah          | threshold_0.5        | 0.5000    | 0.8790   | 0.6629            | 0.4850 | 0.9315 | 0.8818    | 0.9871             | 0.3387      | 0.7876  | 0.9442 |
| pah          | panel_best_threshold | 0.5247    | 0.8763   | 0.6613            | 0.4715 | 0.9299 | 0.8815    | 0.9839             | 0.3387      | 0.7876  | 0.9442 |
| macro_mean   | threshold_0.5        |           | 0.8683   | 0.7425            | 0.5769 | 0.9172 | 0.8780    | 0.9606             | 0.5244      | 0.8582  | 0.9472 |
| macro_mean   | panel_best_threshold |           | 0.8692   | 0.7412            | 0.5801 | 0.9183 | 0.8757    | 0.9662             | 0.5161      | 0.8582  | 0.9472 |
| pooled_micro | threshold_0.5        | 0.5000    | 0.8432   | 0.7447            | 0.5611 | 0.8997 | 0.8551    | 0.9492             | 0.5401      | 0.8538  | 0.9310 |
| pooled_micro | panel_best_threshold |           | 0.8411   | 0.7228            | 0.5512 | 0.9003 | 0.8412    | 0.9684             | 0.4772      | 0.8538  | 0.9310 |

## Kisa okuma
- Macro F1@0.5: `0.9172`, macro MCC@0.5: `0.5769`, macro balanced accuracy@0.5: `0.7425`.
- Panel best threshold ile macro F1: `0.9183`, macro MCC: `0.5801`, macro balanced accuracy: `0.7412`.
- Pooled/micro F1@0.5: `0.8997`, pooled MCC@0.5: `0.5611`.
- Submission 0/1 label istiyorsa ve threshold serbestse panel bazli threshold kullanmak F1 ve MCC tarafinda genelde daha iyi; ama CFTR/PAH gibi kucuk panellerde overfit riski var.
