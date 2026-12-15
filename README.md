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

# 🧠 Deep Learning Study Buddy

مساعد مذاكرة تفاعلي لموضوعات **Deep Learning**، يشرح بالعربية المصرية المبسطة.

## ماذا يقدم؟

- شرح مفاهيم مثل Neural Networks وBackpropagation وOptimizers وCNNs وLLMs.
- محادثة تتابعية تحتفظ بسياق الجلسة الحالية.
- عرض الرد تدريجيًا باستخدام Streaming.
- أسئلة متابعة وأمثلة مبسطة للمساعدة على الفهم.

## جرّب أن تسأل

- اشرح لي Backpropagation ببساطة.
- ما الفرق بين SGD وAdam؟
- كيف تتعرف CNN على الصور؟
- اختبر فهمي في الموضوع السابق.

## التشغيل محليًا

ثبّت المتطلبات:

```bash
pip install -r requirements.txt
```

أضف مفتاح Groq إلى متغير البيئة `GROQ_API_KEY`، ثم شغّل الواجهة المناسبة:

```bash
python app.py
```

أو لواجهة Streamlit:

```bash
streamlit run streamlit_app.py
```

## النشر

النشر على **Streamlit Community Cloud** مقبول للتكليف. اختر `streamlit_app.py` كملف التشغيل، وأضف `GROQ_API_KEY` في إعدادات Secrets.

يمكن أيضًا النشر على **Hugging Face Spaces** باستخدام Gradio وملف `app.py`. أضف المفتاح في **Settings → Variables and secrets**، ولا تكتبه داخل الكود أو المستودع.

## متطلبات Task 2

- System Prompt مناسب للموضوع ويستخدم ثلاثة أساليب على الأقل من أساليب كتابة الـPrompt في المحاضرة.
- Memory للمحادثة وStreaming للردود.
- Pydantic Schema مناسب للموضوع، مع تجربته على خمس رسائل.
- تفعيل LangSmith وإضافة لقطة شاشة لتتبّع واحد من الشات بوت.
- نشر التطبيق على Streamlit Community Cloud أو Hugging Face Spaces.

### LangSmith Trace

أضف هنا صورة التتبّع بعد التقاطها من LangSmith.

## ملاحظة

المحادثات محفوظة في ذاكرة الجلسة الحالية فقط. مفتاح Groq مطلوب للتشغيل، ويُضاف بأمان من إعدادات المنصة أو متغيرات البيئة.
