import streamlit as st
import tempfile
from pathlib import Path

from painting_impression5 import (
    extract_features,
    analyze_impression,
    load_rules,
    load_combination_rules,
)

st.set_page_config(
    page_title="絵画印象分析アプリ",
    page_icon="🎨"
)

st.title("🎨 絵画印象分析アプリ")
st.subheader("絵画を、言葉からもっと身近に。")

st.write(
    "このアプリは、絵画の色彩や明るさなどの視覚的な特徴を"
    "画像解析によって調べ、作品から受ける印象を言葉で表現するものです。"
)

st.write(
    "作者や作品の知識がなくても、絵画の特徴や雰囲気を知ることができます。"
    "絵画を鑑賞する新しい視点を見つけ、"
    "作品への理解や関心を深めるきっかけとなることを目指しています。"
)


st.subheader("鑑賞スタイルを選択")

view_mode = st.radio(
    "絵画鑑賞の経験に合わせて選んでください",
    [
        "はじめての方",
        "詳しく知りたい方"
    ]
)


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

    if st.button("印象を解析する"):

        with st.spinner("画像を解析しています..."):

            # アップロード画像を一時保存
            with tempfile.TemporaryDirectory() as tmpdir:
                image_path = Path(tmpdir) / uploaded_file.name

                image_path.write_bytes(
                    uploaded_file.getvalue()
                )

                # CSVを読み込む
                rules = load_rules("taiou.csv")
                combination_rules = load_combination_rules(
                    "taiou_combination.csv"
                )

                # 画像解析
                features = extract_features(image_path)

                # 印象説明文を生成
                (
                    matched,
                    words,
                    selected,
                    description,
                    combination_rule,
                ) = analyze_impression(
                    features,
                    rules,
                    combination_rules,
                )

        st.subheader("🎨 絵画から受ける印象")
        st.write(description)

        if view_mode == "詳しく知りたい方":

            st.subheader("🔍 画像解析の詳細")

            st.write("画像から抽出した特徴量を表示します。")

            st.metric(
                "平均明度（明るさ）",
                round(features["avg_v"], 1)
            )
                        # 平均明度の判定
            avg_v = features["avg_v"]

            if avg_v < 70:
                brightness_label = "非常に暗い"
            elif avg_v < 110:
                brightness_label = "やや暗い"
            elif avg_v < 160:
                brightness_label = "中程度の明るさ"
            elif avg_v < 205:
                brightness_label = "明るい"
            else:
                brightness_label = "非常に明るい"

            st.write(f"**判定：{brightness_label}**")

            st.caption(
                "平均明度は0〜255の数値で表されます。"
                "数値が高いほど画像全体が明るく、"
                "低いほど暗いことを示します。"
            )

            st.metric(
                "平均彩度（鮮やかさ）",
                round(features["avg_s"], 1)
            )

                        # 平均彩度の判定
            avg_s = features["avg_s"]

            if avg_s < 51:
                saturation_label = "非常に低い"
            elif avg_s < 102:
                saturation_label = "低い"
            elif avg_s < 153:
                saturation_label = "中程度"
            elif avg_s < 204:
                saturation_label = "高い"
            else:
                saturation_label = "非常に高い"

            st.write(f"**判定：彩度が{saturation_label}**")

            st.caption(
                "平均彩度は0〜255の数値で表されます。"
                "数値が高いほど色が鮮やかで、"
                "低いほど灰色に近い色になります。"
            )

            st.write(
                "主要色相：",
                features["dominant_hue"] or "判定なし"
            )

            st.caption(
    "平均明度は画像全体の明るさ、"
    "平均彩度は色の鮮やかさを表します。"
    "主要色相は、画像内で比較的多く見られる色の系統です。"
)

