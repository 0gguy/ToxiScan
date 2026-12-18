# ToxiScan — Viva প্রস্তুতি গাইড (বাংলা)

> **Repository note.** These documents were written in the research workspace. In this repository, `CF/` = `research/results/coordinated_final/`, `CR/` = `research/results/coordinated_reporting/`, `docs/final/` = `docs/`, `handover/toxiscan_inference/` = `toxiscan_inference/`. Other `artifacts/…` and `reports/…` paths refer to the **owner's local research archive** and are intentionally not included here (see `research/README.md`).

> এই গাইডের সব সংখ্যা প্রজেক্টের সংরক্ষিত ফলাফল থেকে যাচাই করা (`docs/final/RESEARCH_REPORT.md` দেখুন)। কোনো সংখ্যা মনে না থাকলে অনুমান করে বলবেন না — বলুন "report-এ আছে, আমি দেখে নিশ্চিত করে বলছি"।
> **সৎ থাকুন:** আমরা human-validated ফলাফল বা production-ready system দাবি করি না।

## ১. ৬০ সেকেন্ডের প্রজেক্ট ওভারভিউ (speech)

"আমাদের প্রজেক্টের নাম **ToxiScan**। Banglish হলো ইংরেজি অক্ষরে লেখা বাংলা, যার কোনো স্ট্যান্ডার্ড বানান নেই — যেমন *valo, bhalo, balo*। আমরা দেখেছি বানানের এই ভিন্নতা কীভাবে automated comment moderation-কে প্রভাবিত করে।
আমরা ১০,২৩৪টি Banglish–Bangla comment pair নিয়ে কাজ করেছি; পরিষ্কার করার পর ১০,১৫৮টি pair থাকে এবং একটি shared, leakage-controlled split ব্যবহার করেছি (train ৭,০৯২, validation ১,৫৩২, test ১,৫৩৪)।
তিনটি model বেছে নিয়েছি: **Model A** — Banglish specialist (B4cal, calibrated linear SVM); **Model B** — Bangla specialist (R9c, fine-tuned BanglaBERT); **Model C** — একটিই unified model দুই script-এর জন্য (C3aug, logistic regression + spelling augmentation)।
Held-out test-এ binary macro-F1 ছিল ০.৯৫২–০.৯৬৪; category (multi-label) macro-F1 ০.৬৫–০.৭০। Bangla-তে BanglaBERT specialist **statistically significantly** ভালো; Banglish-এ unified model সংখ্যায় সামান্য এগিয়ে, কিন্তু সেটা statistically প্রমাণিত নয়। Unified model দুই script-এ অনেক বেশি consistent (৯৭.৬% বনাম ৯৪.৬%)।
Spelling variation সত্যিই ক্ষতি করে — moderate স্তরে ০.৪ থেকে ৩.৮ F1 পয়েন্ট। কিন্তু external data-তে সব model অনেক বেশি false positive দেয়, তাই এটা real-world accuracy নয়।
সীমাবদ্ধতা: Bangla data আসলে transliterated, spelling perturbation synthetic, আর fresh-data evaluation আমরা সিদ্ধান্ত নিয়ে **করিনি**। Output শুধু advisory — final সিদ্ধান্ত মানুষ moderator-এর।
Django integration-এর জন্য একটি portable inference package তৈরি ও যাচাই করা হয়েছে।"

## ২. মূল প্রশ্ন ও উত্তর

**১. ToxiScan কোন সমস্যা সমাধান করে?**
Banglish ও Bangla comment-এ toxic/hate content শনাক্ত করে এবং বানানের ভিন্নতা (spelling variation) সেই শনাক্তকরণকে কতটা প্রভাবিত করে তা পরীক্ষা করে।

**২. Banglish কী?**
বাংলা ভাষা ইংরেজি (Latin) অক্ষরে লেখা, যেমন "tumi kemon acho"। নির্দিষ্ট বানানরীতি নেই, তাই একই শব্দের অনেক রূপ হয় (tomar/tmr/tumar)।

**৩. Binary toxicity detection কী?**
একটি comment toxic নাকি non-toxic — শুধু এই হ্যাঁ/না সিদ্ধান্ত। নয়টি category-র যেকোনো একটি থাকলে `is_toxic = 1`।

**৪. Multi-label classification কী?**
একটি comment-এ একসঙ্গে শূন্য, এক বা একাধিক category থাকতে পারে। নয়টি category: Vulgar-based, Religious-Hostility, Troll-based, Insult-based, Loathe-based, Threat-based, Race-based, Sexual-based, Political-Chaos। প্রতিটির আলাদা sigmoid probability থাকে — এগুলো softmax নয়, যোগফল ১ হয় না।

**৫. কেন তিনটি model?**
প্রশ্ন ছিল: specialist (এক script-এ দক্ষ) ভালো, নাকি একটি unified model যথেষ্ট? A = Banglish specialist, B = Bangla specialist, C = দুই script-এর জন্য একটি model। তুলনা করে trade-off দেখা গেছে: specialist-এর accuracy বনাম unified model-এর সরলতা ও consistency।

**৬. প্রতিটি selected model কীভাবে কাজ করে?**
- **A (B4cal):** word + character TF-IDF → linear SVM → Platt calibration → threshold (binary ০.৫, category ০.২৫)।
- **B (R9c):** BanglaBERT fine-tune করা, temperature scaling দিয়ে calibrated, threshold binary ০.৮ ও category ০.৪।
- **C (C3aug):** word + character TF-IDF → logistic regression, ~১৪ হাজার synthetic spelling variant দিয়ে augmented training, Platt calibration, threshold binary ০.৫ ও category ০.৩।

**৭. একটি comment কীভাবে prediction-এ পৌঁছায়?**
Raw comment → input validation (খালি/অতি দীর্ঘ/ভুল script বাদ) → model-specific preprocessing → TF-IDF features বা tokens → classifier score → calibration (probability) → threshold → binary সিদ্ধান্ত + নয়টি category সিদ্ধান্ত → warning ও human-review পরামর্শসহ output।

**৮. TF-IDF কী?**
একটি শব্দ/অক্ষর-খণ্ড document-এ কতবার আছে (TF) এবং পুরো ডেটায় কতটা বিরল (IDF) — এ দুটি মিলিয়ে ওজন দেওয়া হয়, যাতে বিরল-কিন্তু-কার্যকর খণ্ড বেশি গুরুত্ব পায়।

**৯. Spelling variation-এ character feature কেন কাজে লাগে?**
*faltu* আর *faltoo* শব্দ হিসেবে আলাদা, কিন্তু অনেক character n-gram (যেমন "fal", "alt") মেলে। তাই character feature বানান-পরিবর্তনের ক্ষতি কিছুটা কমায়। কিন্তু অনেক স্বর বাদ গেলে বা spacing বদলালে তবু সমস্যা হয়।

**১০. Logistic Regression আর SVM-এর পার্থক্য?**
দুটোই linear classifier। LR probabilistic loss কমায় ও log-odds দেয়; SVM margin বাড়ায় ও margin দেয় — সেটা probability নয়, তাই calibration লাগে। আমাদের তুলনায় দুটো statistically কাছাকাছি।

**১১. এই প্রজেক্টে BanglaBERT কীভাবে কাজ করে?**
Pre-trained BanglaBERT encoder comment-কে sub-word token-এ ভেঙে context-সহ vector বানায়; তার উপরে একটি binary head ও নয়টি category head একসঙ্গে train (fine-tune) করা হয়েছে (১৬ epoch, lr 2e-5, seed 42)। ১২৮ token-এর বেশি হলে overlapping window-তে স্কোর হয়।

**১২. Model A ও C-তে classical ML কেন ভালো করল?**
(Interpretation, সার্বজনীন সত্য নয়) ডেটা ছোট (~৭ হাজার), Banglish multilingual pretraining-এ দুর্বলভাবে আছে, আর character n-gram বানানের টুকরো সরাসরি ধরে। আমরা বলি না classical ML সবসময় deep learning-এর চেয়ে ভালো।

**১৩. Model B-তে BanglaBERT কেন সেরা?**
Bangla-script text-এ Bangla-specific pretraining কাজে লাগে। Validation-এ best classical-এর চেয়ে +০.০২৯ ML-F1 (Holm p = ০.০১০), এবং test-এ R9c, C3aug-এর চেয়ে significantly ভালো (p = ০.০০৬)।

**১৪. Calibration কী?**
Model-এর raw score-কে এমন probability-তে রূপান্তর যাতে "০.৮ মানে প্রায় ৮০% সম্ভাবনা" অর্থপূর্ণ হয়। আমরা Platt scaling (A, C) ও temperature scaling (B) ব্যবহার করেছি। মান মাপা হয় ECE ও Brier দিয়ে।

**১৫. Threshold tuning কী?**
Probability কত হলে "toxic" বলব তা ঠিক করা। Development ডেটায় ঠিক করে freeze করা হয়েছে; test result দেখে বদলানো হয়নি।

**১৬. Macro-F1 কী?**
প্রতিটি class-এর F1 (precision ও recall-এর harmonic mean) বের করে গড়। Category-র ক্ষেত্রে নয়টি F1-এর গড়।

**১৭. Macro-F1 আর accuracy এক নয় কেন?**
Accuracy = মোট সঠিক সিদ্ধান্তের হার; বিরল class ভুল হলেও তা চেপে যেতে পারে। Macro-F1 প্রতিটি class সমান গুরুত্বে দেখে। Test-এর binary অংশ প্রায় balanced (৭৭২ toxic / ৭৬২ non-toxic), তাই সেখানে দুটো কাছাকাছি; category-তে নয়।

**১৮. Held-out test set কী?**
যে ডেটা training, tuning বা selection-এ ব্যবহার হয়নি; শুধু শেষে মূল্যায়নের জন্য (১,৫৩৪ pair)। আমাদের কাছে এটা project-level-এ পুরোপুরি "pristine" নয় (শুরুতে EDA পুরো ডেটায় হয়েছিল) — এটা আমরা report-এ জানিয়েছি।

**১৯. Leakage কীভাবে ঠেকানো হয়েছে?**
Duplicate ও near-duplicate comment (দুই script মিলিয়ে) একই group-এ রেখে পুরো group এক partition-এ দেওয়া হয়েছে (৯,৯৫৯ group; কোনোটি partition পার হয়নি)। একই split তিন model-এ। Test একবারই ব্যবহার, hash-chained ledger-এ লগ।

**২০. Spelling robustness কী?**
বানান বদলালে (synthetic variant: SYN, typing error: TYP) model-এর সিদ্ধান্ত কতটা স্থির থাকে। মাপা হয় clean বনাম perturbed স্কোরের পার্থক্য (degradation) ও কতগুলো সিদ্ধান্ত উল্টে যায়।

**২১. একটি model বেশি robust অথচ absolute performance কম — কীভাবে?**
Robust মানে ক্ষতি কম (degradation কম)। কিন্তু শুরুর স্কোর কম থাকলে noisy ইনপুটেও স্কোর কম থাকতে পারে। উদাহরণ: Bangla-তে R9c বেশি পড়ে (০.৬৯৯ → ০.৬৬৪) তবু C3aug-এর (০.৬৫১) চেয়ে ওপরে থাকে।

**২২. Statistical significance কী?**
পার্থক্য শুধু ভাগ্যে (sampling) হয়ে থাকলে এমন ফল পাওয়ার সম্ভাবনা কম — এটুকু বোঝায়। গুরুত্ব বা আকার নয়। আমরা pair-level bootstrap (২০০০ বার) ও Holm correction ব্যবহার করেছি।

**২৩. Non-significance প্রমাণ করে না যে দুটো সমান — কেন?**
কারণ এই test set পার্থক্য আলাদা করতে পারেনি; পার্থক্য থাকতে পারে। আমরা কোনো equivalence margin আগে ঠিক করিনি। তাই P1, P3, P6 "প্রমাণিত সমান" নয়।

**২৪. R9 কেন promote করা হয়নি?**
R9 (XLM-R) test-এ কয়েকটি মেট্রিকে ভালো ছিল, কিন্তু development-এ আগে-ঘোষিত শর্তে (Banglish binary F1 ও ECE) ব্যর্থ ছিল। Test দেখে নির্বাচন বদলালে test আর test থাকে না। তাই A = B4cal, B = R9c, C = C3aug অপরিবর্তিত।

**২৫. External evaluation-এর সীমাবদ্ধতা কী?**
Label-এর সংজ্ঞা আলাদা ("offensive"/"bully" ≠ ToxiScan toxic); Mendeley dataset আমাদের সঙ্গে উৎস-সম্পর্কিত; Karim v2 overlap-এর কারণে বাদ; Banglish-এ false-positive rate ৫৪–৬৮%। তাই internal স্কোর real-world accuracy নয়।

**২৬. Fresh-data annotation study-তে কী ঘটেছিল?**
১৩৫টি candidate comment (Banglish ৫০, native Bangla ৫০, mixed-script ৩৫)। AI খসড়া annotation → teammate-দের (AI-সহায়তায়) review → কাঠামোগত ভুল ধরা পড়ায় AI-সহায়ক সংশোধন-খসড়া → owner তা গ্রহণ করেছেন। এগুলো **independent human ground truth নয়**। Agreement (binary Fleiss' κ): AI খসড়া ০.৭৯, returned ০.৩৯, final ০.৪৩ — এটা model performance নয়।

**২৭. Fresh-data evaluation কেন করা হয়নি?**
Eligible comment: Banglish ৪৯ (১২ toxic / ৩৭ non-toxic), Bangla ৫০ (৯ / ৪১), mixed ২৫ (৯ / ১৬)। শুধু Banglish কমানো ২৪-comment শর্ত পূরণ করে, native Bangla ও mixed ন্যূনতম class-support পায়নি; মাত্র একটি category-তে (Insult-based) যথেষ্ট positive; label AI-সহায়ক। তাই owner সিদ্ধান্ত নিয়েছেন এটা চালানো হবে না। কোনো model fresh ডেটায় স্কোর করেনি।

**২৮. চূড়ান্ত গবেষণা সিদ্ধান্ত কী?**
Spelling variation ক্ষতি করে; Bangla specialist Bangla-তে significantly ভালো; Banglish-এ unified model প্রমাণিতভাবে ভালো নয়; unified model বেশি consistent ও হালকা; একটি model দিয়ে specialist জোড়া replace করা যায় — তা প্রমাণিত নয়। এটি একটি research prototype।

**২৯. ভবিষ্যৎ কাজ কী?**
Synthetic variant-এর human linguistic review; স্বাধীন native Bangla ও mixed-script ডেটা সংগ্রহ ও মানুষ-annotation; R9/C4 নতুন protocol-এ যাচাই; Troll/Loathe category উন্নয়ন; external false positive কমানো; বহু seed; production-এর আগে serving test।

## ৩. সম্ভাব্য কঠিন প্রশ্ন

- **"Bangla data কি স্বাধীন?"** না — Banglish comment-এর transliteration। তাই দুই script-এর কপি দুটি স্বাধীন observation নয়।
- **"C3aug-এর robustness কি বাড়াবাড়ি দাবি?"** Augmentation আর test perturbation একই ধরনের generator পরিবার থেকে — তাই সুবিধা generator-matched, হয়তো আশাবাদী।
- **"Model A-র test result কীভাবে?"** আগেই একবার চালানো; coordinated run-এ পুনরায় স্কোর হয়নি (saved prediction ব্যবহার)। B ও C প্রথমবার, ঠিক একবার।
- **"Production-ready?"** না। Output advisory; human moderator সিদ্ধান্ত নেবেন। Model B-র weight শুধু non-commercial (CC BY-NC-SA 4.0)।
- **"Django কি শেষ?"** না — Django অন্য teammate-এর কাজ; আমরা শুধু যাচাই-করা inference package দিয়েছি।

## ৪. মুখস্থ রাখার সংখ্যা

| বিষয় | মান |
|---|---|
| Pair (মূল / রাখা / বাদ) | ১০,২৩৪ / ১০,১৫৮ / ৭৬ |
| Split | ৭,০৯২ / ১,৫৩২ / ১,৫৩৪ |
| B4cal (Banglish) binary / ML | ০.৯৫১৮ / ০.৬৫৩২ |
| R9c (Bangla) binary / ML | ০.৯৬৪১ / ০.৬৯৯১ |
| C3aug Banglish binary / ML | ০.৯৫৬৩ / ০.৬৬২৮ |
| C3aug Bangla binary / ML | ০.৯৫৭০ / ০.৬৬৩৫ |
| C3aug balanced ML | ≈ ০.৬৬৩২ |
| A+B বিশ্লেষণাত্মক reference ML | ≈ ০.৬৭৬২ (এটা router/ensemble নয়) |
| P2 (C3aug − R9c, Bangla) | −০.০৩৬, Holm p = ০.০০৬ |
| Consistency (একই binary সিদ্ধান্ত) | C3aug ৯৭.৬% / A+B ৯৪.৬% |
| BOC (Bangla, external) | R9c ০.৮৩১ / C3aug ০.৭৮৬ |
