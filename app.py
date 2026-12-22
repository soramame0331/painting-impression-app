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

# 解析結果を一時的に記憶する
if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None

# 鑑賞記録を一時的に保存する
if "analysis_history" not in st.session_state:
    st.session_state.analysis_history = []

# スマートフォンでも見やすい文字サイズに調整
st.markdown("""
<style>
/* アプリのタイトル */
h1 {
    font-size: 1.8rem !important;
    line-height: 1.4 !important;
}

/* 大きな見出し */
h2 {
    font-size: 1.4rem !important;
    line-height: 1.5 !important;
}

/* 小見出し */
h3 {
    font-size: 1.2rem !important;
    line-height: 1.5 !important;
}
</style>
""", unsafe_allow_html=True)


st.title("🎨 絵画印象分析アプリ")
page = st.sidebar.radio(
    "メニュー",
    ["🎨 絵画の解析", "📖 鑑賞記録"]
)

import csv
import io


if page == "📖 鑑賞記録":
    st.title("📖 鑑賞記録")

    st.write(
        "これまでに解析した絵画と、"
        "自分が書いた感想を振り返るページです。"
    )

    if not st.session_state.analysis_history:
        st.info("まだ鑑賞記録がありません。")
    else:

            # 鑑賞記録をCSVに変換
        output = io.StringIO()
        writer = csv.writer(output)

        writer.writerow([
            "絵画名",
            "元の画像ファイル名",
            "画像解析による印象",
            "解析前の感想",
            "比較後の感想"
        ])

        for record in st.session_state.analysis_history:
            writer.writerow([
                record.get("title", record["image_name"]),
                record["image_name"],
                record["description"],
                record["comment"],
                record.get("comparison_comment", "")
            ])

        # CSVダウンロードボタン
        st.download_button(
            label="📥 鑑賞記録をダウンロード",
            data=output.getvalue().encode("utf-8-sig"),
            file_name="鑑賞記録.csv",
            mime="text/csv"
        ) 

        for index, record in enumerate(st.session_state.analysis_history):

            # 鑑賞記録で表示する名前
            if "title" not in record:
                record["title"] = record["image_name"]

            with st.expander(record["title"]):

                new_title = st.text_input(
                    "この絵画の名前を変更",
                    value=record["title"],
                    key=f"title_{index}"
                )

                if st.button(
                    "名前を保存",
                    key=f"save_title_{index}"
                ):
                    if new_title.strip():
                        record["title"] = new_title.strip()
                        st.rerun()
                    else:
                        st.warning("名前を入力してください。")
                                # 絵画画像を表示
                if record.get("image_data"):
                    st.image(
                        record["image_data"],
                        caption=record["title"],
                        use_container_width=True
                    )

                # 画像解析による印象
                st.markdown("**🎨 画像解析による印象**")
                st.write(record["description"])

                # 利用者自身の感想
                st.markdown("**📝 あなたの感想**")
                st.write(record["comment"])

                st.markdown("**💭 比較後に感じたこと・考えたこと**")
                st.write(
                    record.get("comparison_comment", "")
                    or "記入なし"
                )

                # 個別削除
                if st.button(
                    "🗑️ この記録を削除",
                    key=f"delete_{index}"
                ):
                    st.session_state.analysis_history.pop(index)
                    st.rerun()

    st.stop()


st.subheader("画像解析を通じて、絵画の印象を言葉にする。")

st.write(
    "本アプリは、絵画の作者や美術史的な知識に依存せず、"
    "画像そのものが持つ色彩・明るさ・描画上の特徴を分析し、"
    "作品の印象を文章で提示します。"
)

st.write(
    "生成された説明文を鑑賞の手がかりとすることで、"
    "利用者が作品を自分なりに捉え、"
    "理解を深めることを目的としています。"
)

st.divider()

st.subheader("🎨 STEP 1：鑑賞スタイルを選択")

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

st.divider()

st.subheader("🖼️ STEP 2：絵画画像を選択")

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
    
    st.divider()

    st.subheader("📝 STEP 3：自分の印象を記入")

    st.write(
        "画像解析の結果を見る前に、"
        "絵画を見て感じたことを自由に書いてください。")

    user_comment = st.text_area(
        "あなたが感じた印象",
        placeholder="例：静かで落ち着いた雰囲気を感じました。",
        height=120,
        key="user_comment")



    if st.button(
        "印象を解析する",
        disabled=not user_comment.strip()
    ):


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

                 # 解析結果を一時的に記憶
                st.session_state.analysis_result = {
                    "description": description,
                    "features": features,
                    "image_name": uploaded_file.name,
                }

            # 記憶した解析結果を取得
    result = st.session_state.analysis_result

    if result is not None:

        description = result["description"]
        features = result["features"]

        st.divider()

        st.subheader("🎨 STEP 4：画像解析による印象")
        st.write(description)

        st.divider()

        st.subheader("📝 解析前にあなたが感じた印象")

        st.write(user_comment)


        if st.button("感想を比較する"):

            if user_comment.strip():

                st.divider()

                st.subheader("🔍 STEP 5：印象を比較")

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("**🎨 画像解析による印象**")
                    st.write(description)

                with col2:
                    st.markdown("**📝 あなたが感じた印象**")
                    st.write(user_comment)

            else:
                st.warning("感想を入力してください.")

                st.divider()

                st.subheader("📝 STEP 6：比較して感じたこと・考えたこと")

        st.write(
            "自分が最初に感じた印象と、画像解析による説明文を"
            "見比べて、気づいたことや考えたことを書いてください。"
        )

        comparison_comment = st.text_area(
            "比較後の感想",
            placeholder=(
                "例：自分とは違う視点があり、"
                "絵画の新しい特徴に気づきました。"
            ),
            height=120,
            key="comparison_comment"
        )

        st.divider()
        st.subheader("📖 STEP 7：鑑賞記録に保存")
        
        if st.button("📖 鑑賞記録に追加する"):
            if user_comment.strip():
                st.session_state.analysis_history.append({
                     "image_name": result["image_name"],
                     "image_data": uploaded_file.getvalue(),
                        "description": description,
                       "comment": user_comment.strip(),
                       "comparison_comment": comparison_comment.strip(),
        
                     })


                
                st.success("鑑賞記録に追加しました！")
            else:
                st.warning("先に感想を入力してください。") 
                
                       

        if view_mode == "詳しく知りたい方":

            with st.expander("🔍 画像解析の詳細を見る"):

                st.write("画像から抽出した特徴量を表示します。")

                # 平均明度
                st.metric(
                    "平均明度（明るさ）",
                    round(features["avg_v"], 1)
                )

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

                # 平均彩度
                st.metric(
                    "平均彩度（鮮やかさ）",
                    round(features["avg_s"], 1)
                )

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

                # 主要色相
                st.write(
                    "主要色相：",
                    features["dominant_hue"] or "判定なし"
                )

                st.caption(
                    "主要色相は、画像内の有彩色で"
                    "比較的多く見られる色の系統です。"
                )