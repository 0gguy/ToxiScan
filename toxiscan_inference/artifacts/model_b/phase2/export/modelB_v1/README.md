# modelB_v1 (R9c) - PROVISIONAL

```python
from toxiscan.model_b.phase2.export_runtime import ToxiScanB
m = ToxiScanB()
m.predict('...')
```

Role: recommended academic model; selection PROVISIONAL (human linguistic review and fresh native-Bangla data pending).
CPU fp32, offline. Inputs: Bangla script only, <= 2,000 characters; > 128 tokens are chunked (stride 64, max-pooled).
Not test-evaluated: the held-out test split is reserved for a coordinated B/C evaluation.
