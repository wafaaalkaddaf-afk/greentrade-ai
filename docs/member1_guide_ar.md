# دليل Member 1 — GreenTrade AI (بالعربي)

## دورك
أنتِ Tech Lead + EDA + Baselines. مسؤولة عن تعريف المشروع، توثيق اختيار الداتا، التأكد من اتساق إعدادات الفريق، تشغيل EDA، تشغيل الـBaselines، وتجميع الأدلة في GitHub. لا يلزمك تدريب SimpleRNN/LSTM/GRU بنفسك إذا كانت موزعة على أعضاء آخرين.

## فكرة المشروع ببساطة
مصنع الحديد يحتاج تخطيط استهلاك الكهرباء. المشروع يتوقع استهلاك `Usage_kWh` خلال الـ24 ساعة القادمة من آخر 24 ساعة من القراءات. بعد ذلك يمكن استخدام التوقع في محاكاة سيناريوهات توفير الطاقة والتكلفة والانبعاثات. هذه محاكاة دعم قرار وليست إثباتًا لتوفير فعلي أو حسابًا رسميًا لالتزامات CBAM.

## ما أثبته ملف CSV الذي فحصناه
- 35,040 صفًا و11 عمودًا خامًا.
- الفترة من 2018-01-01 00:15 إلى 2019-01-01 00:00 (بعد إصلاح صفوف منتصف الليل: الملف الخام يؤرّخ قراءة 00:00 بتاريخ اليوم السابق، فنزوّد يوم لهذه الصفوف باستخدام NSM).
- جميع الفواصل بين القراءات 15 دقيقة (35,039 فاصلًا).
- لا توجد Missing Values أو صفوف مكررة أو تواريخ مكررة.
- `Usage_kWh` هو Target.
- الأعمدة النصية: `WeekStatus`, `Day_of_week`, `Load_Type`.
- 328 قيمة يحددها IQR كـstatistical outliers (0.936%). لا نحذفها تلقائيًا؛ نفحصها ونوثق أنها قد تمثل قمم تشغيل حقيقية.

## إعداد المهمة المتفق عليه
- 96 قراءة تاريخية × 15 دقيقة = 24 ساعة.
- التنبؤ بالـ96 قراءة التالية = 24 ساعة.
- F = 11: ست قنوات رقمية تاريخية (بما فيها Usage_kWh) + خمس ميزات زمنية.
- الميزات الزمنية: hour sin/cos، day-of-week sin/cos، weekend flag.
- لا نستخدم `Load_Type` كمدخل لأنه مشتق من مستوى الحمل وغير معروف للمستقبل.
- لا ندخل أي قياسات مستقبلية للموديل.
- التقسيم 70% / 15% / 15% حسب الزمن، دون Shuffle.
- نعمل النوافذ داخل كل تقسيم، وScaler يتعلم من Train فقط.
- Training stride = 1، Validation/Test stride = 96.
- MAE هو المقياس الأساسي، وRMSE وR² ثانويان.

## نتائج Baselines التي أُعيد تشغيلها على CSV المرفق
- Seasonal Naive: MAE 15.4546 kWh، RMSE 29.0386، R² 0.1070.
- Last Value: MAE 31.0561 kWh، RMSE 41.6237، R² -0.8347.
- Ridge Regression: MAE 12.5798 kWh، RMSE 18.8115، R² 0.6253.

هذه Validation results وليست Test results. تم التقييم على 53 نافذة يومية غير متداخلة. لا تخلطيها مع الأرقام القديمة في `baseline_results.csv`؛ الأرقام المعاد إنتاجها في `baseline_results_reproduced.csv`.

## الملفات التي ترفعينها من شغلك
- `README.md`
- `configs/config.yaml` إذا عدلتي الإعدادات
- `docs/model design.md`
- `docs/member1_work_package.md`
- `experiments/fixed_settings.md`
- `notebooks/01_eda.ipynb`
- `notebooks/02_preprocessing.ipynb`
- `src/data.py`
- `src/run_baselines.py`
- `experiments/baseline_results_reproduced.csv`
- `experiments/experiment_log_reproduced.csv`

لا تستبدلي `src/models.py` أو `src/evaluate.py` دون تنسيق مع الفريق؛ هذه الملفات مشتركة مع أصحاب النماذج والتقييم. لا ترفعي `data/raw/Steel_industry_data.csv`؛ مجلد `data/raw/` مستثنى في `.gitignore`.

## التشغيل قبل الرفع
من Terminal داخل مجلد المشروع:
```bash
pip install -r requirements.txt
python -m src.run_baselines --author "Your Name"
```
يجب أن ينتهي الأمر دون Error، ويحدّث ملفي النتائج. افتحي Notebook الـEDA وشغّلي كل الخلايا بالترتيب بعد التأكد من وجود CSV في `data/raw/`.

## الرفع عبر GitHub
### باستخدام GitHub Desktop
1. افتحي مجلد المشروع الصحيح في GitHub Desktop.
2. راجعي قائمة Changes، ولا تختاري ملفات الداتا الخام.
3. اكتبي Summary مثل: `Complete Member 1 EDA and baseline deliverables`.
4. اضغطي Commit to main (أو فرع العمل المتفق عليه).
5. اضغطي Push origin.
6. افتحي GitHub من المتصفح وتأكدي أن الملفات ظهرت.

### باستخدام Terminal
```bash
git status
git add README.md configs/config.yaml "docs/model design.md" docs/member1_work_package.md
git add experiments/fixed_settings.md notebooks/01_eda.ipynb notebooks/02_preprocessing.ipynb
git add src/data.py src/run_baselines.py
git add experiments/baseline_results_reproduced.csv experiments/experiment_log_reproduced.csv
git commit -m "Complete Member 1 EDA and baseline deliverables"
git push
```
إذا كان الفريق يستخدم branch غير `main`، اعملي push للفرع المتفق عليه بدل main. لا تعملي `git add .` قبل مراجعة الملفات حتى لا ترفعي CSV أو ملفات شخصية بالخطأ.

## قبل التسليم للدكتور
- ارفقي صور/outputs من EDA مع استنتاج تحت كل رسم.
- ارفقي جدول نتائج Baselines الناتج من تشغيل الكود.
- اكتبي أن UCI يصف الداتا بأنها 35,040 instances، بينما ملف CSV المحلي به 11 عمودًا خامًا؛ لا تقولي إن UCI لديه 11 predictive features.
- لا تدعي أن هناك Missing Values؛ الفحص وجد صفرًا.
- لا تستخدمي `CO2(tCO2)` كمعامل انبعاثات شبكة الكهرباء. تعريفه/وحدته يحتاجان مصدرًا مستقلًا.
- اتفقي مع باقي الفريق على F=11 وstride=96 قبل تدريب الشبكات. أي تغيير يعني إعادة تشغيل كل الـBaselines والموديلات بنفس الإعدادات.
