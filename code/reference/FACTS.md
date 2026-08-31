# Verified experiment facts

The paper-main result distills **Sundial + ECGFounder** on unlabeled MIMIC-IV-ECG and CODE-15 windows. The student dimension is 2048. Distillation runs for 5 epochs with batch size 1024, AdamW learning rate 0.01, weight decay 0.0001, symmetric InfoNCE temperature 0.1, and seed 2026.

The encoder is then frozen. A linear classifier is fitted for 50 epochs on each of CPSC2018, CSN, G12EC, PTB-XL, and PTB using five subject-independent folds, batch size 128, AdamW learning rate 0.0001, weight decay 0.0001, validation ratio 0.25 within each training/validation pool, and early-stopping patience 10. Reported Avg is the arithmetic mean of Accuracy, macro Precision, macro Recall, macro F1, AUROC, and AUPRC. Its displayed mean and spread are computed separately as the arithmetic mean of the six component means and the arithmetic mean of the six component sample standard deviations.

Sundial receives native samples in non-overlapping 512-sample chunks. Token representations are mean-pooled within each chunk, chunk features are averaged, and the 12 lead features are then averaged. Cached Sundial and ECGFounder features are saved as float32. ECGFounder uses its native feature extractor. Both teacher-specific adapters are trained only during distillation; the two teachers and both adapters are absent from downstream inference.

The deployment figure is a separate profile at `d_model=512` and batch size 128. It must not be used as the parameter count of the `d=2048` main-result checkpoint.
