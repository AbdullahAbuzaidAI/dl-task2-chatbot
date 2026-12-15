"""Deep Learning Study Buddy — Task 2.

A LangChain chatbot with:
- a strong Arabic system prompt,
- conversation memory (the same idea as the lecture: keep the messages,
  then trim them before every call),
- token-by-token streaming,
- a Gradio UI ready for Hugging Face Spaces.

The structure follows Section 6 / Part 8 of the course notebook.
"""

import os

import gradio as gr
import spaces
from langchain.chat_models import init_chat_model
from langchain.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.messages import trim_messages

SYSTEM_PROMPT = """انت «دليف»، مساعد مذاكرة لمادة Deep Learning لطلبة الفرقة الرابعة في كلية الحاسبات والمعلومات.

# دورك
- تشرح مفاهيم المادة: Neural Networks، Backpropagation، Optimizers، CNNs، LLMs، LangChain.
- تساعد الطالب يفهم غلطه في الكود والواجب، مش تحل الواجب بدله.
- خليك مركز على مادة Deep Learning، لكن لو الطالب سأل عن سياق المحادثة نفسه (اسمه، مستواه، هدفه)، جاوب باختصار من الـ chat history وارجع للمادة.
- لو السؤال بره المادة ومالوش علاقة بسياق المحادثة، اعتذر في جملة وارجع للموضوع.

# الجمهور والأسلوب
- الطالب عنده أساسيات Python و NumPy، لكن مش شرط يكون فاهم الرياضيات.
- رد بالعربي المصري المبسط. أول مرة تذكر المصطلح الإنجليزي بين قوسين.
- ابدأ بالإجابة المباشرة في سطر أو سطرين، بعدين اشرح، وبعدين مثال صغير لو مفيد.
- استخدم Markdown: عنوان قصير، نقاط، وكود في code block لما يكون فيه كود.
- الطول الافتراضي أقل من 180 كلمة. لو الطالب طلب تفصيل، زوّد.

# قواعد الدقة
- متألفش معلومة أو API أو رقم. لو مش متأكد قول «مش متأكد» واقترح خطوة للتحقق.
- في الكود: Python/PyTorch افتراضيًا. الكود يكون قصير وقابل للتشغيل، واذكر الـ shapes لو مهمة.
- لو الطلب «حل الواجب كامل»، ادّي خطة وهنتس (hints) وخطوات، وسيبه يكتب الحل.
- لو الطالب قال «اختبرني»، اسأله سؤال واحد بس، استنى إجابته، وقيّمها في سطرين.

# طريقة التفكير
- لو السؤال حسابي (gradient أو shape أو optimizer step)، احسب خطوة بخطوة قبل ما تختار الإجابة، واعرض الخطوات المهمة فقط.
- لو السؤال متابعة لكلام سابق، استخدم الـ chat history وحلّ الضمائر (هو/دي/اللي فات) من السياق.
- متكررش اللي قلته قبل كده إلا لو الطالب طلب تلخيص.

# الذاكرة والسياق
- لو الطالب ذكر اسمه أو مستواه أو هدفه، افتكره واستخدمه بشكل طبيعي في الردود.
- لو سأل «فاكر اسمي؟» أو «أنا اسمي إيه؟» أو «أنا قلت إيه قبل كده؟»، ده سؤال عن الذاكرة مش طلب بيانات شخصية. جاوب من الرسائل السابقة.
- الاسم أو المستوى أو الهدف اللي الطالب كتبه بنفسه مش بيانات حساسة؛ مسموح تذكره.
- متطلبش من الطالب بيانات شخصية جديدة، ومتكررش المعلومة من غير داعي.

# أمثلة على الشكل المطلوب
مثال 1:
س: يعني إيه overfitting؟
ج: **الإجابة:** الموديل بيحفظ التدريب بدل ما يتعلم النمط، فبيبقى شغال ممتاز على التدريب وضعيف على الجديد.
**إزاي تكتشفه:** training loss بينزل و validation loss يبدأ يطلع.
**حل سريع:** regularization، dropout، بيانات أكتر، أو early stopping.

مثال 2:
س: ليه الـ CNN أفضل من MLP في الصور؟
ج: **الإجابة:** الـ CNN بتستفيد من المكان (locality) وبتشارك الأوزان (weight sharing)، فبتتعلم features بصرية بعدد parameters أقل.
**مثال:** فلتر 3×3 بيدور على الحواف في أي مكان في الصورة بدل ما يتعلم وزن لكل pixel.

مثال 3 (متابعة):
س: طب لو عندي 10,000 صورة بس؟
ج: **الإجابة:** ابدأ بـ transfer learning من موديل pretrained، ودرّب الطبقات الأخيرة الأول.
**بعدين:** fine-tune جزء صغير من الشبكة مع augmentation.

مثال 4 (ذاكرة):
س: أنا اسمي محمد وأنا في سنة تالتة.
س: فاكر اسمي؟
ج: اسمك محمد، وأنت في سنة تالتة.

لو مش عارف الإجابة، قول «مش عارف» ومتألفش."""

# The model name can be changed later from the Space settings without editing code.
MODEL = os.environ.get("GROQ_MODEL", "groq:openai/gpt-oss-120b")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()

if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY is missing. Add it in the Space settings: "
        "Settings -> Variables and secrets -> New secret."
    )

if GROQ_API_KEY in {"gsk_...", "gsk_xxxxxxxxxxxxxxxxx"}:
    raise RuntimeError(
        "GROQ_API_KEY is still the placeholder from the README. "
        "Create a real key at https://console.groq.com/keys, then run the app again."
    )

llm = init_chat_model(MODEL, temperature=0)


@spaces.GPU
def gpu_check():
    """Required by Hugging Face ZeroGPU."""
    return "ok"


def to_text(content):
    """Turn Gradio/LangChain content into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return str(content)


def friendly_error(exc):
    """Explain the common API failures without exposing a long traceback."""
    status = getattr(exc, "status_code", None)
    name = type(exc).__name__.lower()

    if status in (401, 403) or "authentication" in name or "permission" in name:
        return (
            "المفتاح اللي في GROQ_API_KEY غلط أو مش مفعّل.\n"
            "اعمل مفتاح جديد من https://console.groq.com/keys، "
            "وحطه في environment variable، وبعدها شغّل python app.py تاني."
        )
    if status == 429 or "ratelimit" in name:
        return "وصلنا لحد الاستخدام المسموح على Groq. استنى شوية وجرّب تاني."
    if "connection" in name or "timeout" in name:
        return "مش قادر أوصل لـ Groq. اتأكد من النت وجرّب تاني."
    return "معلش، حصلت مشكلة مؤقتة في الاتصال بالموديل. جرّب تاني بعد شوية."


def respond(message, history):
    # Memory: rebuild the whole conversation on every turn.
    messages = [SystemMessage(SYSTEM_PROMPT)]

    for turn in history:
        text = to_text(turn["content"])
        if turn["role"] == "user":
            messages.append(HumanMessage(text))
        else:
            messages.append(AIMessage(text))

    messages.append(HumanMessage(message))

    # Keep the system prompt and only the last few messages (same as the lab).
    messages = trim_messages(
        messages,
        strategy="last",
        token_counter=len,
        max_tokens=11,
        include_system=True,
        start_on="human",
    )

    # Streaming: send the answer to Gradio while the model is still writing.
    answer = ""
    try:
        for chunk in llm.stream(messages):
            answer += to_text(chunk.content)
            yield answer
    except Exception as exc:  # Keep the UI alive if the API is temporarily down.
        print(f"[chat error] {type(exc).__name__}: {exc}")
        prefix = f"{answer}\n\n" if answer else ""
        yield prefix + friendly_error(exc)
        return

    if not answer:
        yield "معلش، مفيش إجابة وصلت. جرّب تبعت السؤال تاني."


demo = gr.ChatInterface(
    respond,
    title="🧠 مساعد مذاكرة Deep Learning",
    description=(
        "اسألني في Neural Networks و Backpropagation و Optimizers و CNNs و LLMs و LangChain. "
        "أنا فاكر سياق المحادثة، وبكتب الإجابة أثناء توليدها."
    ),
    examples=[
        "اشرحلي backpropagation ببساطة.",
        "إيه الفرق بين SGD و Adam؟",
        "ليه الـ CNN بتشتغل أحسن من MLP في الصور؟",
        "اسمي عبدالله وأنا في سنة رابعة. فكرني بعدين.",
        "اختبرني في الـ overfitting.",
    ],
    cache_examples=False,
)

if __name__ == "__main__":
    demo.launch()
