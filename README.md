---
title: Deep Learning Study Buddy
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
short_description: مساعد مذاكرة Deep Learning بالعربي
---

# Deep Learning Study Buddy (دليف)

مساعد مذاكرة تفاعلي لمادة **Deep Learning** باللغة العربية (لهجة مصرية مبسطة)، مبني بـ **LangChain** ويقدّم تجربة محادثة طبيعية مع **ذاكرة جلسة** و**Streaming** للردود.

> يركز على مفاهيم المادة: Neural Networks، Backpropagation، Optimizers، CNNs، LLMs، LangChain — ويشرح و يوجّه بدل ما يقدّم حلول واجبات جاهزة.

## أبرز ما يقدّمه

- **System Prompt مضبوط**: دور واضح، أسلوب مبسط، تنسيق Markdown، أمثلة (few-shot)، قواعد دقة، وتعامل صريح مع الذاكرة.
- **Memory داخل المحادثة**: يعيد بناء سياق الحوار في كل Turn ويستخدم `trim_messages` للحفاظ على System Prompt وآخر الرسائل المهمة.
- **Streaming**: الرد يظهر تدريجيًا (token/chunk by chunk) لتجربة استخدام أفضل.
- **Guardrails عملية**: يرفض الخروج خارج نطاق المادة، لا يختلق معلومات، ويطلب التحقق عند عدم التأكد.
- **واجهتان بنفس المنطق**: `app.py` (Gradio) و `streamlit_app.py` (Streamlit) يشتركان في نفس الـ prompt والذاكرة والتدفق.
- **جاهز للنشر**: إعدادات Hugging Face Spaces + مسار نشر بديل على Streamlit Community Cloud + Demo عبر Colab.

## جرّب/انشر بسرعة

| الخيار | الأنسب عندما | الملف/الطريقة |
|---|---|---|
| Streamlit Community Cloud | تريد رابط دائم وسهل المشاركة | `streamlit_app.py` |
| Google Colab Demo | تريد Demo سريع بدون إعداد نشر دائم | `Colab_Demo.ipynb` |
| Hugging Face Space (ZeroGPU) | الحساب مؤهل لمساحات Gradio المجانية | `app.py` + `README.md` |

## ابدأ من هنا

مساعدك لفهم ومراجعة منهج Deep Learning.

**جرّب أن تسأله:**
1. اشرح لي Backpropagation ببساطة.
2. ما الفرق بين SGD و Adam؟
3. كيف تتعرف CNN على الصور؟
4. قيّم فهمي في الجزء السابق.

- تقدر تسأل أسئلة متابعة؛ المساعد يتذكر سياق المحادثة الحالية فقط.
- يقدر ينشئ أسئلة ويصححها.
- لا تسأل عن موضوع خارج المنهج.

## كيف يعمل داخليًا

1. المستخدم يرسل رسالة من الواجهة (Gradio أو Streamlit).
2. التطبيق يبني الرسائل: `SystemMessage` + تاريخ المحادثة + رسالة المستخدم الجديدة.
3. يتم تطبيق `trim_messages` (مع الحفاظ على الـ System Prompt) لتقليل طول السياق بدون فقدان التعليمات.
4. يتم استدعاء نموذج Groq عبر LangChain (`init_chat_model`) مع **streaming**.
5. الرد يُعاد تدريجيًا للواجهة، ويُحفظ في history للجلسة الحالية فقط (لا يوجد تخزين دائم).

## التشغيل محليًا

### 1) تثبيت المتطلبات

```bash
pip install -r requirements.txt
```

### 2) ضبط مفتاح Groq

أنشئ مفتاحًا من [Groq Console](https://console.groq.com/keys) ثم ضعه في متغير بيئة (لا تضعه داخل الكود).

**Windows (PowerShell):**
```powershell
$env:GROQ_API_KEY="gsk_your_real_key_here"
```

**Linux / macOS:**
```bash
export GROQ_API_KEY="gsk_your_real_key_here"
```

### 3) تشغيل التطبيق

**Gradio:**
```bash
python app.py
```
ثم افتح الرابط الذي يطبعه Gradio (غالبًا `http://127.0.0.1:7860`).

**Streamlit:**
```bash
streamlit run streamlit_app.py
```

> ملاحظة: ضع مفتاحًا حقيقيًا. القيمة الوهمية مثل `gsk_...` ستُرفض برسالة واضحة.

## النشر على Streamlit Community Cloud (موصى به للرابط الدائم)

1. أنشئ GitHub repo جديد (Public) مثل `dl-task2-chatbot`.
2. ارفع الملفات التالية على الأقل:
   - `app.py`
   - `streamlit_app.py`
   - `requirements.txt`
3. افتح [share.streamlit.io](https://share.streamlit.io) واختر **New app**.
4. اختر الـ repo والـ branch (`main`) والملف الرئيسي: `streamlit_app.py`.
5. من **Advanced settings → Secrets** أضف:

```toml
GROQ_API_KEY = "gsk_your_real_key_here"

# اختياري (LangSmith tracing)
# LANGSMITH_API_KEY = "lsv2_..."
# LANGSMITH_TRACING = "true"
# LANGSMITH_PROJECT = "dl-task-2"
```

6. اضغط **Deploy**.

> بعد النشر ستحصل على رابط مثل: `https://<app-name>.streamlit.app`  
> ملاحظة: تطبيقات Community Cloud قد تدخل وضع السكون بعد فترة خمول.

## بديل سريع: Demo على Google Colab

مناسب إذا كان المطلوب عرضًا سريعًا للـ Gradio demo بدون نشر دائم.

1. افتح [`Colab_Demo.ipynb`](Colab_Demo.ipynb) في Google Colab.
2. ارفع `app.py` و `requirements.txt` في نفس بيئة الـ notebook.
3. شغّل الخلايا بالترتيب.
4. أدخل `GROQ_API_KEY` عند الطلب (يُطلب عبر `getpass`).
5. سيتم تشغيل `demo.launch(share=True)` للحصول على رابط مؤقت.

> رابط Colab المؤقت يتوقف بانتهاء الجلسة.

## النشر على Hugging Face Spaces (Gradio)

> **ملاحظة (سياسة Hugging Face 2026):** إنشاء Gradio Space على `cpu-basic` قد يتطلب خطة مدفوعة.  
> الحسابات المجانية المؤهلة (إيميل مؤكد + عمر الحساب أكثر من 30 يوم) يمكنها استضافة مساحات Gradio على **ZeroGPU** مجانًا (حسب الحصة المتاحة).

### الخطوات

1. أنشئ Space جديد: **SDK = Gradio** و **Hardware = ZeroGPU** (إن كان متاحًا).
2. ارفع الملفات: `app.py`, `requirements.txt`, `README.md` (والـ notebook اختياري).
3. من **Settings → Variables and secrets** أضف Secret:
   - Name: `GROQ_API_KEY`
   - Value: مفتاح Groq الخاص بك
4. (اختياري) أضف Variable:
   - `GROQ_MODEL=groq:openai/gpt-oss-120b`

### CLI (اختياري)

```bash
pip install -U huggingface_hub
hf auth login
hf repos create <username>/deep-learning-study-buddy --repo-type space --sdk gradio --flavor zero-a10g --exist-ok
hf upload <username>/deep-learning-study-buddy . --repo-type space
hf spaces secrets add <username>/deep-learning-study-buddy -s GROQ_API_KEY
hf spaces restart <username>/deep-learning-study-buddy
```

إذا ظهر خطأ `cpu-basic quota`، فغالبًا تم إنشاء Space على CPU بدل ZeroGPU. غيّر Hardware إلى ZeroGPU أو أنشئ Space جديدًا بـ `--flavor zero-a10g` (إن كان الحساب مؤهلًا).

## الاختبارات

### اختبار سريع (يدوي)

جرّب هذا السيناريو داخل نفس الجلسة:

1. `أنا اسمي عبدالله أبو زيد وأنا في سنة رابعة.`
2. `أنا اسمي إيه؟`
3. `أنا في سنة كام؟`
4. `اشرحلي overfitting باختصار.`
5. `اختبرني في اللي شرحته.`

### اختبارات آلية (بدون API حقيقي)

```bash
python smoke_test.py
python smoke_test.py --gradio
python streamlit_smoke_test.py
```

### اختبار حي (يتطلب مفتاح Groq)

```bash
python smoke_test.py --live
```

راجع [`TESTING.md`](TESTING.md) للتفاصيل وسيناريوهات التحقق (memory, streaming, guardrails, errors).

## تغطية متطلبات Task 2

| المطلوب | أين تم تنفيذه |
|---|---|
| Chatbot باستخدام LangChain | `app.py` (`init_chat_model`, LangChain messages) |
| System Prompt قوي | `SYSTEM_PROMPT` في `app.py` (role + قواعد + تنسيق + few-shot + memory rules) |
| Memory | إعادة بناء الرسائل من history + `trim_messages` |
| Streaming | `respond()` يولّد الرد تدريجيًا عبر `yield` |
| واجهة نشر/تشغيل | Gradio (`app.py`) + بدائل Streamlit/Colab |
| Assignment 2 extras | `Task2_LangChain_Chatbot.ipynb` (Pydantic schema + أمثلة) |

## هيكل المشروع

```text
.
├── app.py                         # تطبيق Gradio الأساسي (LangChain + memory + streaming)
├── streamlit_app.py               # واجهة Streamlit تعيد استخدام منطق app.py
├── requirements.txt               # المتطلبات
├── README.md                      # هذا الملف
├── TESTING.md                     # دليل الاختبار
├── smoke_test.py                  # اختبارات منطق/ذاكرة/streaming (offline)
├── streamlit_smoke_test.py        # اختبار واجهة Streamlit (offline)
├── Task2_LangChain_Chatbot.ipynb  # نسخة شرح/تجارب مطابقة لخطوات المحاضرة
├── Colab_Demo.ipynb               # Demo سريع على Colab (share link)
└── .gitignore
```

## ملاحظات مهمة

- الموديل الافتراضي: `groq:openai/gpt-oss-120b` (ويمكن تغييره عبر `GROQ_MODEL`).
- لا تضع `GROQ_API_KEY` داخل الكود أو داخل GitHub repo. استخدم Secrets/Environment Variables فقط.
- لا يوجد تخزين دائم للمحادثات؛ الذاكرة ضمن الجلسة الحالية فقط.
- `@spaces.GPU` موجود للتوافق مع إعدادات ZeroGPU في Spaces، بينما الاستدلال نفسه يتم عبر Groq API.

## LangSmith (اختياري)

إذا فعّلت LangSmith، يمكنك إضافة لقطة Trace هنا قبل التسليم:

<!-- ![LangSmith trace](langsmith_trace.png) -->
