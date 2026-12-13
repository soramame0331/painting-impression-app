import streamlit  as st

st.set_page_config(
    page_title="絵画印象分析アプリ",
    page_icon="🎨"
)

st.title("🎨 絵画印象分析アプリ")

st.write(
    "絵画の画像を解析し、"
    "色彩や明るさから受ける印象を文章で説明します。"
)

uploaded_file = st.file_uploader(
    "解析したい絵画を選択してください",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    st.image(
        uploaded_file,
        caption="選択した絵画",
        use_container_width=True
    )

    st.info("画像の解析機能は、次の段階で追加します。")