# ToxiScan Model C export `modelC_v1` (PROVISIONAL recommendation (human review and fresh mixed-script data pending))

Unified dual-script (romanised Banglish + Bangla script) toxicity classifier: binary toxic decision + nine independent categories.
Candidate `C3aug` (`modelC-modelC_union_lr_aug`), CPU fp32, offline.

```python
from toxiscan.model_c.phase2.export_runtime import ToxiScanC
m = ToxiScanC()
m.predict("tui ekta faltu")        # one dict
m.predict(["...", "..."])          # list of dicts
```

* Decision path: original text. N1 script-aware spelling normalisation is reported as an advisory second path only.
* Input policy: {}
* Mixed-script text is accepted but flagged: Model C was trained on single-script texts only; the mixed-script evidence is a
  constructed diagnostic, not natively collected data.
* Calibration: C3 union word+char_wb TF-IDF LR + dual-script augmentation; see model/calibration.json. Thresholds: model/thresholds.json.
* Validation data are reused development data; test results do not exist yet. Human linguistic review and fresh mixed-script
  data are pending. **Advisory only - a human moderator decides; no automatic sanctions.**
