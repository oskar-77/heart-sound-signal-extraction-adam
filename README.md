# Heart Sound Signal Extraction with Central Filters, Fingerprints, and Adam

مشروع لمعالجة وتصنيف أصوات القلب الحقيقية باستخدام الفلاتر المركزية والبصمات المحلية، مع مقارنة واضحة بين الإصدار الأصلي والإصدارات المحسنة. يعتمد التنفيذ على Python وNumPy وSciPy وpandas وscikit-learn وJupyter، ويطبق Adam يدوياً باستخدام NumPy.

## البيانات والفئات

يستخدم المشروع 1,000 ملف WAV حقيقياً، بمعدل أخذ عينات أصلي 8 kHz، موزعة بالتساوي على خمس فئات:

- `AS`: Aortic Stenosis
- `MR`: Mitral Regurgitation
- `MS`: Mitral Stenosis
- `MVP`: Mitral Valve Prolapse
- `N`: Normal

## أحدث تجربة: v4

يستخدم v4 تقسيمًا طبقيًا بنسبة 40% تدريب و60% اختبار، أي 80 ملف تدريب و120 ملف اختبار لكل فئة. لا تُستخدم ملفات الاختبار في بناء الفلاتر أو تدريب Adam.

| القياس | النتيجة |
|---|---:|
| 5-fold cross-validation على التدريب | 67.0% ± 4.9% |
| baseline للبصمات/الفواصل على الاختبار | 56.7% |
| Adam لأوزان المقاييس على الاختبار | **57.2%** |
| دقة التدريب النهائية | 68.5% |

### v5: Adaptive Local Signature Voting

أضيف في v5 بحث البصمة المحلية، نافذة بحث تتكيف مع الميل وتغير التردد وكثافة النشاط، تصويت موزون، تجميع تعاوني يحافظ على الاستمرارية، ودمج `Small + Medium + Large + Global`. في أول اختبار كامل كانت النتائج: baseline = 36.2%، وAdam fusion = 43.7%، و5-fold CV = 45.5% ± 8.3%. هذه النتيجة أقل من v4، ولذلك تُسجل v5 كإصدار تجريبي صريح لا كتحسين نهائي؛ السبب المرجح أن التطبيع الحالي لدرجات التصويت والبحث المحلي يضيف ضوضاء ويجعل بعض المستويات، خصوصاً global، مهيمنة على القرار. النتائج الكاملة موجودة في `results/v5/`.

### v6: Density-Bounded Connected Filters

ينفذ v6 الوصف الجديد لبناء الفلتر: تمديد زمني محافظ، توحيد السرعة/التردد/السعة والزمن، قص الصمت، ثم 1,024 نقطة موحدة لكل التسجيلات. لكل فئة يحسب المركز، المجال الأدنى/الأعلى، كثافة النقاط، وثقة النقطة (high/medium/low) واتصالها بالنقاط المجاورة. بعد ذلك تطبق الفلاتر الخمسة على كل صوت، ويتعلم Adam بالدفعات الصغيرة أوزان المركز والمجال والكثافة والاستمرارية والشكل والطيف.

| قياس v6 | النتيجة |
|---|---:|
| v6 baseline | 46.7% |
| v6 Adam mini-batch | **60.3%** |
| v6 5-fold CV | 58.0% ± 7.5% |

حقق v6 تحسناً قدره 3.1 نقاط مئوية على v4 في الاختبار نفسه، مع 238 خطأ من 600. لا يزال الفرق بين CV والاختبار يتطلب مزيداً من التحقق، لذلك تم حفظ v6 كتجربة قابلة لإعادة التشغيل في `results/v6/`.

هذه النتيجة أكثر تحفظاً من تجربة الإصدار السابق ذات تقسيم 80/20، وتوضح أن خفض بيانات التدريب مع اختبار أكبر يقلل خطر إخفاء التعميم الضعيف. عدد أخطاء v4 هو 257 من أصل 600 ملف اختبار. لا تمثل النتائج تشخيصاً طبياً.

## ما الذي يفعله v4؟

1. يحول التسجيل إلى mono، يزيل الانحياز البطيء، يطبع السعة، يمرر band-pass تقريبيًا 25–1000 Hz، ويحسب غلاف Hilbert وغلاف الطاقة الناعم.
2. يحدد بداية النشاط الصوتي ويقص الصمت. يستخدم كاشف قمم مستوحى من عائلة Springer/Schmidt، مع fallback قائم على فترة غلاف الطاقة عند عدم كفاية القمم.
3. يقدّر الفترة وBPM ومدة ثلاث نبضات، ثم يعيد أخذ العينات إلى محور زمني موحد من 1024 نقطة.
4. يبني لكل فئة بصمة مركزية ونطاقات min/max وquantile من أصوات التدريب فقط.
5. يقيس البصمة بمقاييس متعددة: `local_shape`, `phase_axis`, `amplitude`, `derivative`, `interval`, `spectral`. كما يستخدم بصمات محلية متعددة المقاييس بأحجام `[7, 15, 31, 63, 127]` نقطة.
6. يدرّب أوزان المقاييس الخاصة بكل فئة باستخدام Adam، ثم يقارن baseline بالنتيجة المتعلمة ويصدر مصفوفة الالتباس وتحليل الملفات الملتبسة.

> تقسيم Springer/Schmidt في v4 هو تنفيذ Python مستوحى من العائلة المنهجية مع fallback عملي، وليس تشغيل MATLAB HSMM الأصلي حرفياً. الكود الأصلي محفوظ في `data/archives/Code.rar`.

## بنية المستودع

```text
notebooks/04_v4_fingerprint_springer_schmidt_cv.ipynb
notebooks/04_v4_fingerprint_springer_schmidt_cv_executed.ipynb
results/v4/                         # CSV وJSON للمعالجة وCV والأخطاء والأوزان
results/                             # نتائج الإصدارات السابقة
 data/archives/                       # أرشيفات البيانات والكود الأصلي
 docs/algorithm.md                    # الشرح الرياضي والتشغيلي
 scripts/                             # سكربتات الاستخراج والتشغيل
 requirements.txt
```

## التثبيت

```bash
git clone https://github.com/oskar-77/heart-sound-signal-extraction-adam.git
cd heart-sound-signal-extraction-adam
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name heart-sound-adam
```

استخرج الأرشيفات إلى `data/extracted/` عبر:

```bash
bash scripts/extract_dataset.sh
```

أو عيّن مسار البيانات:

```bash
export HEART_SOUND_DATA_ROOT="$PWD/data/extracted"
```

## التشغيل

```bash
jupyter lab
```

افتح دفتر v4 المنفذ أو أعد تشغيل `04_v4_fingerprint_springer_schmidt_cv.ipynb`. ينتج الدفتر الرسومات الأصلية الخاصة بالمقارنة، ورسومات المعالجة والبصمات، ومنحنى Adam، ومصفوفة الالتباس، وتحليل الأخطاء، والملفات التالية داخل `results/v4/`:

- `v4_preprocessing_metrics.csv`
- `v4_cross_validation.csv`
- `v4_learned_metric_weights.csv`
- `v4_error_analysis.csv`
- `v4_train_manifest.csv` و`v4_test_manifest.csv`
- `v4_adam_history.csv`
- `v4_summary.json`

## المصدر والتنبيه

المصدر الأصلي للبيانات والكود هو [المستودع الأصلي](https://github.com/yaseen21khan/Classification-of-Heart-Sound-Signal-Using-Multiple-Features-) والبحث: Yaseen, Son, and Kwon, *Applied Sciences*, 2018, 8(12), 2344. يرجى احترام شروط النشر وإعادة التوزيع. المشروع بحثي وتعليمي فقط وليس جهازًا طبياً ولا يقدم تشخيصاً.
