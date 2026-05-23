# Repeat vs Gercek Seri — DL Degerlendirme (10 demo hasta)

| Model | Repeat AUROC | Series AUROC | Repeat Sens@85 | Series Sens@85 | Ort |Δ| |
|-------|--------------|--------------|----------------|----------------|--------|
| lstm | 0.840 | 0.800 | 0.400 | 0.600 | 0.179 |
| gru | 0.840 | 0.920 | 0.200 | 0.800 | 0.108 |
| bigru_attn | 0.880 | 1.000 | 0.400 | 1.000 | 0.146 |
| transformer | 0.680 | 0.840 | 0.200 | 0.400 | 0.244 |