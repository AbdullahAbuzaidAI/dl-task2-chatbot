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

**النسخة المنشورة:** [ABDUIlAH/dl-task2-chatbot](https://huggingface.co/spaces/ABDUIlAH/dl-task2-chatbot)

## ماذا يقدم؟

- شرح مفاهيم مثل Neural Networks وBackpropagation وOptimizers وCNNs وLLMs.
- محادثة تتابعية تحتفظ بسياق الجلسة الحالية.
- عرض الرد تدريجيًا باستخدام Streaming.
- أسئلة متابعة وأمثلة مبسطة للمساعدة على الفهم.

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

[{"type":"text","text":"**الإجابة:** الـ *gradient descent* (انحدار التدرج) هو خوارزمية لتحديث أوزان الشبكة العصبية بحيث نقلل دالة الخسارة (loss) عن طريق التحرك في اتجاه عكس التدرج (gradient) للـ loss.\n\n### إزاي بيشتغل\n1. **احسب الـ loss** على مجموعة التدريب.  \n2. **احسب التدرج** ∇L (مشتقة الـ loss بالنسبة لكل وزن).  \n3. **حدّث الوزن**:  \n   \\[\n   w \\leftarrow w - \\eta \\, \\nabla L\n   \\]\n   حيث \\(\\eta\\) هو معدل التعلم (learning rate).  \n4. كرّر الخطوات دي لعدد معين من الـ epochs أو لحد ما الـ loss يثبت.\n\n### ليه بنستخدمه؟\n- بيقودنا لأقل قيمة ممكنة للدالة (أو على الأقل لقيمة قريبة منها).  \n- بسيط وسهل التطبيق على أي نموذج differentiable (شبكات عصبية، regression، إلخ).\n\n### مثال بسيط بـ PyTorch\n```python\nimport torch\n\n# بيانات عشوائية\nx = torch.randn(10, 1)\ny = 3 * x + 2 + 0.1 * torch.randn(10, 1)\n\n# نموذج خطي بسيط\nmodel = torch.nn.Linear(1, 1, bias=True)\n\n# خوارزمية الانحدار\noptimizer = torch.optim.SGD(model.parameters(), lr=0.1)  # SGD = stochastic gradient descent\ncriterion = torch.nn.MSELoss()\n\nfor epoch in range(100):\n    optimizer.zero_grad()          # صفر الـ gradients\n    pred = model(x)                # التنبؤ\n    loss = criterion(pred, y)      # حساب الـ loss\n    loss.backward()                # حساب التدرجات\n    optimizer.step()               # تحديث الأوزان\n\nprint(\"الوزن النهائي:\", model.weight.item(),\n      \"الإنحياز النهائي:\", model.bias.item())\n```\n- **Shapes:** `x` و `y` shape = `(10, 1)`.  \n- `model.weight` و `model.bias` هما المتغيرات اللي بنحدّثها كل خطوة.\n\nلو محتاج تفاصيل أكتر عن اختيار الـ learning rate أو أنواع الـ gradient descent (batch, mini‑batch, stochastic) قوللي!"}]

