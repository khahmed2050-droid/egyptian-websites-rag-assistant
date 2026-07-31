"""Streamlit interface for the Egyptian Websites RAG Assistant."""

from __future__ import annotations

import json
import os
from pathlib import Path

import streamlit as st

from rag_utils import load_numbered_module

BASE_DIR = Path(__file__).resolve().parent
RUNTIME_CONFIG_FILE = BASE_DIR / "data" / "runtime_config.json"

st.set_page_config(
    page_title="Egyptian Websites RAG Assistant",
    page_icon="🔎",
    layout="wide",
)


@st.cache_resource(show_spinner="جاري تحميل محرك الاسترجاع...")
def load_runtime():
    retrieval_module = load_numbered_module(
        "06_retrieve_context.py", "streamlit_retrieval_module"
    )
    prompting_module = load_numbered_module(
        "07_prompting.py", "streamlit_prompting_module"
    )
    if not RUNTIME_CONFIG_FILE.is_file():
        raise FileNotFoundError(
            "data/runtime_config.json غير موجود. شغّل evaluation/evaluate_retrieval.py أولا."
        )
    with RUNTIME_CONFIG_FILE.open("r", encoding="utf-8") as file:
        runtime_config = json.load(file)
    index = retrieval_module.RetrievalIndex()
    return retrieval_module, prompting_module, index, runtime_config


def get_secret(name: str, default: str = "") -> str:
    try:
        value = st.secrets.get(name, default)
    except Exception:
        value = default
    return str(value or os.getenv(name, default))


def render_sources(sources: list[dict]) -> None:
    st.subheader("المصادر المسترجعة")
    if not sources:
        st.info("لم يتم اختيار مصادر لهذا السؤال.")
        return
    for source in sources:
        label = f"Source {source['rank']} — {source['website_name']}"
        with st.expander(label, expanded=False):
            st.write(f"**المجال:** {source['category_ar']} / {source['category_en']}")
            st.write(f"**القسم:** {source['section_title']}")
            st.write(f"**درجة الاسترجاع:** {source['score']:.4f}")
            if source.get("checked_on"):
                st.write(f"**تاريخ التحقق في الداتا:** {source['checked_on']}")
            st.write(source["chunk_text"])
            st.link_button("فتح الموقع الرسمي", source["url"])


def main() -> None:
    st.title("🔎 مساعد المواقع المصرية")
    st.caption(
        "نظام RAG يجيب عن أسئلة وترشيحات تخص 140 موقعا مرتبطا بمصر عبر 14 مجالا، "
        "ويعرض الأدلة والروابط التي استخدمها."
    )

    with st.sidebar:
        st.header("عن النظام")
        st.write("الاسترجاع النهائي: Hybrid (Semantic + BM25)")
        st.write("الإجابات تعتمد على الداتا المسترجعة فقط.")
        st.warning(
            "الأسعار والمخزون والمواعيد والمعلومات اللحظية قد تتغير. راجع الموقع الرسمي دائما."
        )

    try:
        retrieval_module, prompting_module, index, config = load_runtime()
    except Exception as exc:
        st.error(f"تعذر تحميل المشروع: {exc}")
        st.stop()

    with st.sidebar:
        st.metric("عدد المواقع", 140)
        st.metric("عدد الـChunks", len(index.chunks))
        st.write(f"Alpha المعتمدة: {config['hybrid_alpha']}")
        st.write(f"Embedding backend: {index.embedding_config['backend']}")

    examples = [
        "ما المواقع المناسبة للبحث عن وظائف في مصر؟",
        "رشح لي مواقع مصرية لشراء الإلكترونيات",
        "أريد موقعا للبحث عن شقق للبيع أو الإيجار",
        "ما المنصات المناسبة لحجز الأطباء أو طلب الأدوية؟",
    ]
    selected_example = st.selectbox("مثال سريع", ["اختر مثالا..."] + examples)
    default_query = "" if selected_example == "اختر مثالا..." else selected_example

    with st.form("question_form"):
        query = st.text_area(
            "اكتب سؤالك",
            value=default_query,
            height=110,
            placeholder="مثال: ما أفضل المواقع المصرية للبحث عن وظائف؟",
        )
        submitted = st.form_submit_button("ابحث وأجب", use_container_width=True)

    if not submitted:
        return
    if not query.strip():
        st.warning("اكتب سؤالا أولا.")
        return

    try:
        with st.spinner("جاري استرجاع أفضل المصادر..."):
            context_package = retrieval_module.build_context_package(
                index,
                query,
                retriever=config.get("retriever", "hybrid"),
                alpha=float(config["hybrid_alpha"]),
                retrieval_k=int(config["retrieval_k"]),
                max_context_chunks=int(config["max_context_chunks"]),
                max_chunks_per_document=int(config["max_chunks_per_document"]),
            )
    except Exception as exc:
        st.error(f"حدث خطأ أثناء الاسترجاع: {exc}")
        return

    api_key = get_secret("OPENROUTER_API_KEY")
    model = get_secret("OPENROUTER_MODEL", prompting_module.DEFAULT_MODEL)
    with st.spinner("جاري بناء الإجابة المؤسسة على المصادر..."):
        result = prompting_module.generate_answer(
            query,
            context_package,
            style=config.get("prompt_style", "strict"),
            model=model,
            api_key=api_key,
        )

    st.subheader("الإجابة")
    if result.status in {"success", "insufficient_context"}:
        st.markdown(result.answer)
    elif result.status == "configuration_error":
        st.error(result.error)
        st.info("تم تنفيذ الاسترجاع بنجاح، ويمكنك مراجعة المصادر أدناه.")
    else:
        st.error(result.error or "تعذر إنشاء الإجابة.")

    render_sources(context_package["sources"])

    with st.expander("تفاصيل الاسترجاع"):
        st.json(
            {
                "query_raw": context_package["query_raw"],
                "query_clean": context_package["query_clean"],
                "retriever": context_package["retriever"],
                "alpha": context_package["alpha"],
                "num_candidates": context_package["num_candidates"],
                "num_sources": context_package["num_sources"],
            }
        )


if __name__ == "__main__":
    main()
