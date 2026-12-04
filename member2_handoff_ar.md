# دليل Member 2 — Phase 2: تجهيز البيانات

## مسؤوليتك
تنفيذ Data Pipeline موحد وقابل لإعادة التشغيل. Member 1 يراجع الـEDA والـFeatures والـShapes ويعتمد الدمج. لا تعدلي ملفات النماذج أو Baselines الخاصة بالأعضاء الآخرين.

## ما الذي تثبته الداتا المرفقة؟
- 35,040 صفًا و11 عمودًا خامًا.
- التاريخ في `date`، والفاصل 15 دقيقة.
- الهدف `Usage_kWh`.
- لا توجد Missing Values أو صفوف مكررة في نسخة CSV التي اختُبرت.
- لا توجد فجوات غير 15 دقيقة بعد ترتيب الوقت في النسخة التي اختُبرت.

## تمييز ضروري حول عدد الـFeatures
الـCSV الخام يحتوي 11 عمودًا، لكن هذا لا يعني أن الأعمدة الـ11 كلها تدخل الموديل. مدخل الموديل في هذه الخطة يتكون من 11 قناة مشتقة:
1. ست قنوات رقمية تاريخية: `Usage_kWh` والخمس قياسات الرقمية الأخرى.
2. خمس قنوات تقويمية مشتقة من التاريخ: `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `is_weekend`.

يُستبعد `Load_Type` و`NSM` و`WeekStatus` و`Day_of_week` كمدخلات مباشرة. `Load_Type` لا يُستخدم لأنه ليس مضمونًا أن يكون معروفًا مسبقًا عند التنبؤ بالمستقبل.

## خطوات التشغيل
```bash
pip install -r requirements.txt
python run_preprocessing.py --csv PATH_TO/Steel_industry_data.csv --output outputs
```

## النتائج المتوقعة لنسخة الـCSV ذات 35,040 صفًا
- Train rows = 24,528; train sequences = 24,337.
- Validation rows = 5,256; validation sequences = 53.
- Test rows = 5,256; test sequences = 53.
- كل X: `(samples, 96, 11)`.
- كل y: `(samples, 96)`.

## اختبارات منع التسرب
- تقسيم زمني قبل إنشاء النوافذ.
- كل نافذة تُنشأ داخل جزء واحد فقط؛ لا تعبر حدود Train/Validation/Test.
- StandardScaler يتعلم المتوسط والانحراف المعياري من صفوف Train فقط.
- Validation/Test يُحوّلان باستخدام نفس معاملات Train.
- `Load_Type` لا يدخل في Features.

## التسليم إلى Member 1
1. `src/data.py`
2. `configs/config.yaml`
3. `notebooks/02_preprocessing.ipynb` بعد تشغيلها من أول خلية لآخر خلية.
4. `outputs/preprocessing_report.json`
5. `outputs/prepared_sequences.npz` عند الحاجة لتسليم بيانات التدريب (ملف مولد وليس داتا خام).
6. `outputs/scaler_parameters.npz` إذا احتاج الفريق إعادة تحويل التوقعات إلى kWh.

Member 1 يراجع Feature list، الإعدادات، الرسومات، الأشكال، ثم يعتمد النسخة المشتركة قبل أن يبدأ Member 3 التدريب.
