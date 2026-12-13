import argparse
import csv
import json
import sys
from pathlib import Path
import cv2
import numpy as np

SIZE = 1024
ACCENT_MAX_AREA_PERCENT = 10.0  # 小面積とみなす暫定上限（含まない）
HUE_NAMES = ['赤系', '橙・黄系', '緑系', '青系', '紫系']
# OpenCV HSV: H=0..179, S/V=0..255。色相を５系統に分類
HUE_RANGES = {'赤系': [(0, 10), (170, 180)], '橙・黄系': [(10, 35)],
              '緑系': [(35, 85)], '青系': [(85, 130)], '紫系': [(130, 170)]}

def hue_name(h): #色相分析
    if h is None: return '判定不可'
    for name, spans in HUE_RANGES.items():
        if any(lo <= h < hi for lo, hi in spans): return name
    return '判定不可'

def hue_distance(a, b):  #二つの色相がどの程度離れているのかを計算
    d = abs(float(a) - float(b))
    return min(d, 180 - d)

def circular_hue_mean(h, mask):  #平均色相を計算する関数
    """色相は円環なので角度に変換して平均。無彩色を除く。"""
    vals = h[mask].astype(np.float64)
    if vals.size == 0: return None, 0.0
    angles = vals * (2 * np.pi / 180)
    x, y = np.cos(angles).mean(), np.sin(angles).mean()
    concentration = float(np.hypot(x, y))
    if concentration < 0.05: return None, concentration
    return float(np.arctan2(y, x) % (2 * np.pi) * 180 / (2 * np.pi)), concentration

def ratios_for_hue(h, mask):  #画像に含められる各色相の割合を計算する関数
    total = int(mask.sum())
    if total == 0: return {name: 0.0 for name in HUE_NAMES}
    return {name: float(sum(np.count_nonzero(mask & (h >= lo) & (h < hi))
                             for lo, hi in spans) * 100 / total)
            for name, spans in HUE_RANGES.items()}

def ratio(mask): return float(np.count_nonzero(mask) * 100 / mask.size)
#彩度・明度を分析する関数。指定した画素の割合を計算

def bands(a):  #彩度や明度を三段階に分ける関数
    return {'低': ratio(a < 86), '中': ratio((a >= 86) & (a < 171)), '高': ratio(a >= 171)}


def cluster_colors(bgr, n=6, sample_max=25000):
    """OpenCV K-means: 全画像から等間隔サンプルで学習し全画素を最寄り代表色に割当。
    BGR画像をRGBに変換する。
    最大25,000画素を抽出してK-meansを実行する。
    6つの代表色を求める。
    画像内の全画素を最も近い代表色に割り当てる。
    各代表色の割合を求める。割合が大きい順に並べる。"""

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pixels = rgb.reshape(-1, 3).astype(np.float32)
    stride = max(1, len(pixels) // sample_max)
    sample = np.ascontiguousarray(pixels[::stride][:sample_max])
    k = min(n, len(sample))
    cv2.setRNGSeed(0)
    _, _, centers = cv2.kmeans(sample, k, None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 35, 0.3),
        5, cv2.KMEANS_PP_CENTERS)
    # 全画素の最近傍をチャンク単位で計算しメモリを抑える
    counts = np.zeros(k, dtype=np.int64)
    for start in range(0, len(pixels), 50000):
        chunk = pixels[start:start+50000]
        dist = ((chunk[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        counts += np.bincount(np.argmin(dist, axis=1), minlength=k)
    colors = []
    for i in range(k):
        rgb8 = np.clip(np.rint(centers[i]), 0, 255).astype(np.uint8)
        hsv = cv2.cvtColor(rgb8.reshape(1, 1, 3), cv2.COLOR_RGB2HSV)[0, 0]
        H, S, V = map(int, hsv)
        name = ('黒系' if V < 50 else '白系' if S < 30 and V >= 200
                else '灰色系' if S < 30 else hue_name(H))
        colors.append({'rgb': list(map(int, rgb8)), 'h': H, 's': S, 'v': V,
                       'name': name, 'ratio': round(float(counts[i] * 100 / len(pixels)), 3)})
    return sorted(colors, key=lambda z: z['ratio'], reverse=True)

def select_accent(colors):
    """小面積・彩度・主色との色差を使う暫定的なアクセント候補。
    面積割合1%以上かつ暫定上限未満、彩度40以上、明度50以上、主色が有彩色の場合、主色との色相差が一定以上"""
    if len(colors) < 2: return None
    main = colors[0]
    candidates = []
    for c in colors[1:]:
        if not 1.0 <= c['ratio'] < ACCENT_MAX_AREA_PERCENT:
            continue
        if c['s'] < 40 or c['v'] < 50:
            continue
        if main['s'] < 30 or main['v'] < 50:
            # 主色が無彩色なら色相差でなく有彩色としての目立ちやすさを評価
            contrast = c['s'] / 255
        else:
            contrast = hue_distance(main['h'], c['h']) / 90
            if contrast < 0.20: continue
        score = contrast * np.sqrt(c['ratio']) * np.sqrt(c['s'] / 255)
        candidates.append((score, c))
    return max(candidates, key=lambda t: t[0])[1] if candidates else None

def extract_features(path):
    """1枚の画像から特徴量を抽出。戻り値はJSON化できる辞書。"""
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None: raise ValueError(f'画像を読み込めません: {path}')
    original_h, original_w = img.shape[:2]
    resized = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    white = (s < 30) & (v >= 200)
    gray = (s < 30) & (v >= 50) & (v < 200)
    black = v < 50
    chromatic = (s >= 30) & (v >= 50)
    hue_mean, hue_concentration = circular_hue_mean(h, chromatic)
    hue_ratios = ratios_for_hue(h, chromatic)
    gray_img = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray_img, 100, 200)
    # 追加特徴①: エッジ方向の優勢度（線方向を45度ごとに4分類）
    # Sobel勾配に90度を加えることで、エッジ線そのものの方向を求める。
    gx = cv2.Sobel(gray_img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_img, cv2.CV_32F, 0, 1, ksize=3)
    edge_mask = edges > 0
    if np.any(edge_mask):
        directions = (np.degrees(np.arctan2(gy[edge_mask], gx[edge_mask])) + 90) % 180
        counts, _ = np.histogram(directions, bins=[0, 45, 90, 135, 180])
        edge_orientation_dominance = float(counts.max() * 100 / counts.sum())
    else:
        edge_orientation_dominance = None  # エッジがない画像では判定できない

    # 追加特徴②: 画像を4分割した各領域のエッジ密度の最大差（単位: %ポイント）
    half = SIZE // 2
    quadrant_ratios = [ratio(edge_mask[y:y+half, x:x+half])
                       for y in (0, half) for x in (0, half)]
    edge_quadrant_gap = max(quadrant_ratios) - min(quadrant_ratios)
    colors = cluster_colors(resized)
    accent = select_accent(colors)
    ordered_hues = sorted(hue_ratios.items(), key=lambda kv: kv[1], reverse=True)
    return {
        'file': Path(path).name, 'original_size': [original_w, original_h],
        'size': [SIZE, SIZE], 'avg_h_arithmetic_reference_only': round(float(h.mean()), 3),
        'avg_h_circular_chromatic': None if hue_mean is None else round(hue_mean, 3),
        'hue_concentration': round(hue_concentration, 4),
        'avg_s': round(float(s.mean()), 3), 'avg_v': round(float(v.mean()), 3),
        'hue_ratios_chromatic': {k: round(z, 3) for k, z in hue_ratios.items()},
        'dominant_hue': ordered_hues[0][0] if ratio(chromatic) >= 5 and ordered_hues[0][1] >= 25 else None,
        'hue_top_gap': round(ordered_hues[0][1] - ordered_hues[1][1], 3),
        'saturation_ratios': {k: round(z, 3) for k, z in bands(s).items()},
        'value_ratios': {k: round(z, 3) for k, z in bands(v).items()},
        'white_ratio': round(ratio(white), 3), 'gray_ratio': round(ratio(gray), 3),
        'black_ratio': round(ratio(black), 3), 'chromatic_ratio': round(ratio(chromatic), 3),
        'edge_density_percent': round(float(np.count_nonzero(edges) * 100 / edges.size), 3),
        'edge_orientation_dominance': None if edge_orientation_dominance is None else round(edge_orientation_dominance, 3),
        'edge_quadrant_gap': round(edge_quadrant_gap, 3),
        'sharpness_laplacian_variance': round(float(cv2.Laplacian(gray_img, cv2.CV_64F).var()), 3),
        'colors': colors, 'main_color': colors[0], 'accent_color': accent,
    }


def feature_values(f):
    #画像解析結果をCSVの特徴量キーと一致させる。
    accent = f.get('accent_color')
    has_accent = accent is not None and 1.0 <= accent['ratio'] < ACCENT_MAX_AREA_PERCENT
    values = {
        'accent_color_present': int(has_accent),
        'accent_color_hue': accent.get('h') if has_accent else None,
        'avg_s': f['avg_s'], 'avg_v': f['avg_v'],
        'white_ratio': f['white_ratio'], 'gray_ratio': f['gray_ratio'],
        'black_ratio': f['black_ratio'], 'color_pixel_ratio': f['chromatic_ratio'],
        'mean_hue_circular': f['avg_h_circular_chromatic'],
        'hue_concentration': f['hue_concentration'],
        'hue_top_gap': f['hue_top_gap'],
        'edge_density_percent': f['edge_density_percent'],
        'sharpness': f['sharpness_laplacian_variance'],
        'edge_orientation_dominance': f['edge_orientation_dominance'],
        'edge_quadrant_gap': f['edge_quadrant_gap'],
    }
    for jp, en in [('低', 'low'), ('中', 'mid'), ('高', 'high')]:
        values[f'{en}_sat_ratio'] = f['saturation_ratios'][jp]
        values[f'{en}_val_ratio'] = f['value_ratios'][jp]
    for name, value in f['hue_ratios_chromatic'].items():
        values[f'hue_ratio:{name}'] = value
    return values


def load_rules(csv_path):
    #CSVの判定表を読み込み、数値範囲を検証する。
    with open(csv_path, encoding='utf-8-sig', newline='') as fp:
        rules = list(csv.DictReader(fp))
    required = {'分類', '特徴量キー', '下限（含む）', '上限（含まない）',
                '特徴ラベル', '印象語候補', '優先順位', '根拠・注意'}
    if not rules or not required.issubset(rules[0]):
        raise ValueError('CSVの見出しが想定と異なります')
    supported = set(feature_values({
        'avg_s': 0, 'avg_v': 0, 'white_ratio': 0, 'gray_ratio': 0,
        'black_ratio': 0, 'chromatic_ratio': 0, 'avg_h_circular_chromatic': 0,
        'hue_concentration': 0, 'hue_top_gap': 0, 'edge_density_percent': 0,
        'sharpness_laplacian_variance': 0,
         'edge_orientation_dominance': 0, 'edge_quadrant_gap': 0,
        'saturation_ratios': {'低': 0, '中': 0, '高': 0},
        'value_ratios': {'低': 0, '中': 0, '高': 0},
        'hue_ratios_chromatic': {name: 0 for name in HUE_NAMES}
    }))
    for line, r in enumerate(rules, 2):
        if r['特徴量キー'] not in supported:
            raise ValueError(f'CSV {line}行目: 未対応の特徴量キー {r["特徴量キー"]}')
        try:
            r['_priority'] = int(r['優先順位'])
        except ValueError:
            raise ValueError(f'CSV {line}行目: 優先順位は整数にしてください')
        if r['下限（含む）'] == '要比較' and r['上限（含まない）'] == '要比較':
            r['_lo'] = r['_hi'] = None  # 固定閾値なし、出力は保留
        else:
            try:
                r['_lo'] = float(r['下限（含む）'])
                r['_hi'] = float(r['上限（含まない）'])
            except ValueError:
                raise ValueError(f'CSV {line}行目: 上下限は数値にしてください')
            if r['_lo'] >= r['_hi']:
                raise ValueError(f'CSV {line}行目: 下限は上限より小さくしてください')
    return rules

def load_combination_rules(csv_path):
    """特徴の組み合わせに対応する文章テンプレートを読み込む。"""
    with open(csv_path, encoding="utf-8-sig", newline="") as fp:
        rules = list(csv.DictReader(fp))

    required = {
        "特徴量キー1",
        "特徴ラベル1",
        "特徴量キー2",
        "特徴ラベル2",
        "印象語",
        "文章テンプレート",
    }

    if not rules:
        raise ValueError("組み合わせCSVにデータがありません")

    if not required.issubset(rules[0].keys()):
        raise ValueError("組み合わせCSVの見出しが想定と異なります")

    for line_number, rule in enumerate(rules, start=2):
        for column in required:
            if not rule.get(column, "").strip():
                raise ValueError(
                    f"組み合わせCSV {line_number}行目："
                    f"{column}が空欄です"
                )

    return rules

def find_combination_rule(matched, combination_rules):
    """判定済みの特徴から、一致する組み合わせを1件探す。"""

    matched_pairs = {
        (item["feature"], item["label"])
        for item in matched
    }

    for rule in combination_rules:
        pair1 = (
            rule["特徴量キー1"].strip(),
            rule["特徴ラベル1"].strip(),
        )
        pair2 = (
            rule["特徴量キー2"].strip(),
            rule["特徴ラベル2"].strip(),
        )

        if pair1 in matched_pairs and pair2 in matched_pairs:
            return rule

    return None

def generate_combination_description(matched, combination_rules):
    """一致した組み合わせから印象説明文を生成する。"""

    rule = find_combination_rule(matched, combination_rules)

    if rule is None:
        return None, None

    impression_word = rule["印象語"].strip()
    template = rule["文章テンプレート"].strip()

    description = template.replace("{印象語}", impression_word)

    return rule, description



# 描画特徴を「数値＋CSV判定ラベル」でまとめて表示するための設定
EDGE_ITEMS = [
    ('edge_density_percent', 'エッジ量', '%'),
    ('sharpness', 'シャープさ（Laplacian分散）', ''),
    ('edge_orientation_dominance', 'エッジ方向の優勢度', '%'),
    ('edge_quadrant_gap', 'エッジの領域差', 'ポイント'),
]

def edge_rows(f, matched):
    """CSVに一致した描画特徴のラベルと抽出数値を1行ずつ返す。"""
    values = feature_values(f)
    labels = {m['feature']: m['label'] for m in matched}
    rows = []
    for key, display_name, unit in EDGE_ITEMS:
        value = values.get(key)
        if value is None:
            value_string = '判定不可'
        else:
            value_string = f'{value:.3f}{unit}'
        if key == 'edge_orientation_dominance' and f['edge_density_percent'] < 0.5:
            label = 'エッジが少ないため方向判定を保留'
        else:
            label = labels.get(key, 'CSVに一致する分類なし')
        rows.append({'項目': display_name, '数値': value_string, '特徴ラベル': label,
                     '特徴量キー': key})
    return rows

def edge_report(f, matched):
    lines = ['【描画特徴の解析結果】']
    for item in edge_rows(f, matched):
        lines.append(f"{item['項目']}：{item['数値']} ／ {item['特徴ラベル']}")
    return '\n'.join(lines)

def impression_candidates(rule):
    """対応表の一行から印象語候補を順に取り出す。"""
    return [
        word.strip()
        for word in rule['impression_candidates'].replace('、', '，').split('，')
        if word.strip()
    ]


# 同じ観点の印象語は一つに絞る。観点の順番は文章の並び順。
IMPRESSION_GROUPS = {
    '明るさ': ('avg_v', 'white_ratio', 'black_ratio', 'low_val_ratio', 'high_val_ratio'),
    '鮮やかさ': ('avg_s', 'gray_ratio', 'low_sat_ratio', 'high_sat_ratio'),
    '色合い': tuple(f'hue_ratio:{name}' for name in HUE_NAMES) + ('color_pixel_ratio',),
    'アクセントカラー': ('accent_color_hue', 'accent_color_present'),
}

FEATURE_PHRASES = {
    '小面積の差し色がある': '小面積の差し色が主となる色と対比をつくる',
    '平均彩度 Sが非常に低い': '全体に色味がかなり抑えられている',
    '平均彩度 Sが低い': '全体に色味がやや抑えられている',
    '平均彩度 Sが中程度': '全体の彩度は中程度である',
    '平均彩度 Sが高い': '全体に色の鮮やかさが目立つ',
    '平均彩度 Sが非常に高い': '全体の色がはっきりと鮮やかである',
    '平均明度 Vが非常に暗い': '画面全体の明度がかなり低い',
    '平均明度 Vが暗め': '画面全体の色調がやや暗い',
    '平均明度 Vが中程度': '全体の明るさは中程度である',
    '平均明度 Vが明るめ': '画面全体の色調が明るい',
    '平均明度 Vが非常に明るい': '画面全体の色調がかなり明るい',
}

AREA_SUBJECTS = {
    'white_ratio': '白に近い部分',
    'gray_ratio': '灰色に近い部分',
    'black_ratio': '黒に近い部分',
    'low_sat_ratio': '色味を抑えた部分',
    'high_sat_ratio': '色が鮮やかな部分',
    'low_val_ratio': '明度の低い部分',
    'high_val_ratio': '明度の高い部分',
    'color_pixel_ratio': '色味のある部分',
}


def select_impressions(matched):
    """特徴ラベルに対応した候補を選び、採用の根拠と一緒に返す。"""
    selected = []
    used_words = set()
    for group, keys in IMPRESSION_GROUPS.items():
        candidates = [
            rule for rule in matched
            if rule['feature'] in keys and impression_candidates(rule)
        ]
        # 平均値と画素割合が同順位の場合は平均値を優先する。
        # 割合同士が同順位の場合は面積の広い特徴を優先する。
        candidates.sort(key=lambda rule: (
            rule['feature'] == 'color_pixel_ratio',  # 色相の判定があれば優先する
            rule['priority'],
            not rule['feature'].startswith('avg_'),
            -rule['value'],
            rule['feature'],
        ))
        if not candidates:
            continue
        rule = candidates[0]
        word = impression_candidates(rule)[0]
        if word in used_words:
            continue
        selected.append({'group': group, 'word': word, 'rule': rule})
        used_words.add(word)
    return selected


def impression_evidence_phrase(rule):
    """採用した印象語を支える特徴ラベルを読みやすい表現にする。"""
    key = rule['feature']
    label = rule['label']
    if label in FEATURE_PHRASES:
        return FEATURE_PHRASES[label]
    if key.startswith('hue_ratio:'):
        hue = key.split(':', 1)[1]
        return f'色味のある部分では{hue}の色が目立つ'
    if key in AREA_SUBJECTS:
        subject = AREA_SUBJECTS[key]
        if label.endswith('大部分を占める'):
            return f'{subject}が画面の大部分を占める'
        if label.endswith('非常に多い'):
            return f'{subject}が画面の広い範囲を占める'
        if label.endswith('多い'):
            return f'{subject}が画面に多く見られる'
    return f'「{label}」という特徴がある'

def generate_color_sentence(f):
    """画像解析値から、色彩と明るさを表す第1文を作る。"""

    avg_v = f["avg_v"]
    avg_s = f["avg_s"]
    dominant_hue = f.get("dominant_hue")

    # 明るさの表現
    if avg_v < 70:
        brightness = "深く暗い"
    elif avg_v < 110:
        brightness = "やや暗く落ち着いた"
    elif avg_v < 160:
        brightness = "穏やかな明るさをもつ"
    elif avg_v < 205:
        brightness = "明るくやわらかな"
    else:
        brightness = "光を含んだような明るい"

    # 彩度の表現（taiou.csvと基準を統一）
    if avg_s < 51:
        color_quality = "色味を抑えた静かな色彩"
    elif avg_s < 102:
        color_quality = "やわらかく控えめな色彩"
    elif avg_s < 153:
        color_quality = "ほどよい鮮やかさをもつ色彩"
    elif avg_s < 204:
        color_quality = "鮮やかで存在感のある色彩"
    else:
        color_quality = "強く鮮烈な色彩"

    # 主要色相の表現
    hue_phrases = {
        "赤系": "赤系の色彩が、画面の色調を特徴づけています",
        "橙・黄系": "橙・黄系の色彩が、画面の色調を特徴づけています",
        "緑系": "緑系の色彩が、画面の色調を特徴づけています",
        "青系": "青系の色彩が、画面の色調を特徴づけています",
        "紫系": "紫系の色彩が、画面の色調を特徴づけています",
    }

    first_part = (
    f"{brightness}色調の中に、"
    f"{color_quality}が見られます。"
)

    hue_part = hue_phrases.get(dominant_hue)

    if hue_part:
        return first_part + hue_part + "。"

    return first_part


def generate_description(matched, selected=None):
    """選択された印象語を自然な日本語の説明文に整える。"""

    if selected is None:
        selected = select_impressions(matched)

    words = [
        item["word"].strip()
        for item in selected
        if item.get("word", "").strip()
    ]

    # 同じ印象語を削除し、最大3語に絞る
    words = list(dict.fromkeys(words))[:3]

    if not words:
        return "画像の特徴から、明確な印象を判定できませんでした。"

    # 単語ごとの自然な言い換え
    sentence_parts = {
        "控えめな": "控えめで",
        "落ち着いた": "落ち着きがあり",
        "少し落ち着いた": "やや落ち着きがあり",
        "軽やかな": "軽やかで",
        "やや軽やかな": "やや軽やかで",
        "重みのある": "重みがあり",
        "静かな": "静けさがあり",
        "穏やかな": "穏やかで",
        "明るい": "明るく",
        "華やかな": "華やかで",
        "鮮やかな": "鮮やかで",
        "力強い": "力強く",
        "すっきりした": "すっきりとしており",
        "すっきりとした": "すっきりとしており",
        "すっきりした印象が強い": "すっきりとしており",
        "少し引き締まった": "やや引き締まっており",
        "引き締まった": "引き締まっており",
        "中間的な明るさ": "明るさが中程度で",
        "明るさが控えめ": "明るさが抑えられており",
        "色の主張が少なめな": "色の主張が控えめで",
        "暖かみがある": "暖かみが感じられ",
        "暖かみのある": "暖かみが感じられ",
        "温もりを感じる": "温もりが感じられ",
        "ぬくもりのある": "ぬくもりが感じられ",
        "涼しげな": "涼しさが感じられ",
        "メリハリがある": "画面にメリハリがあり",
        "くっきりとした": "輪郭がくっきりとしており",
    }

    def convert_word(word):
        """登録済みの印象語を文中で使える形に変える。"""
        return sentence_parts.get(
            word,
            f"「{word}」という特徴があり"
        )

    parts = [convert_word(word) for word in words]

    if len(parts) == 1:
        text = parts[0]

    elif len(parts) == 2:
        text = f"{parts[0]}、{parts[1]}"

    else:
        text = f"{parts[0]}、{parts[1]}、さらに{parts[2]}"

       # 文末を自然な日本語に整える
    if text.endswith("感じられ"):
        text += "ます。"
    elif text.endswith("おり"):
        text += "ます。"
    elif text.endswith("あり"):
        text += "ます。"
    elif text.endswith("で"):
        text = text[:-1] + "な印象です。"
    elif text.endswith("く"):
        text += "感じられます。"
    else:
        text += "。"

    return "全体として、" + text



def match_rules(f, rules):
    """数値をCSVの [下限, 上限) と照合し、該当する特徴ラベルを返す。"""
    values = feature_values(f)
    matched = []
    for rule in rules:
        key = rule['特徴量キー']
        value = values[key]
        if value is None or rule['_lo'] is None:
            continue
        # 有彩色がほとんどない画像では色相からの印象を出さない。
        if key.startswith('hue_ratio:') or key in {'mean_hue_circular', 'hue_concentration', 'hue_top_gap'}:
            if f['chromatic_ratio'] < 10:
                continue
        if key == 'mean_hue_circular' and f['hue_concentration'] < 0.2:
            continue
        # エッジがごく少ない画像では方向の比率を不安定とみなし保留する。
        if key == 'edge_orientation_dominance' and f['edge_density_percent'] < 0.5:
            continue
        if rule['_lo'] <= value < rule['_hi']:
            matched.append({
                'category': rule['分類'], 'feature': key, 'value': round(value, 3),
                'label': rule['特徴ラベル'], 'impression_candidates': rule['印象語候補'],
                'priority': rule['_priority'], 'basis': rule['根拠・注意']
            })
    matched.sort(key=lambda r: (r['priority'], r['feature']))
    return matched



def analyze_impression(f, rules, combination_rules=None):
    matched = match_rules(f, rules)
    selected = select_impressions(matched)

    words = list(dict.fromkeys(
        word
        for rule in matched
        for word in impression_candidates(rule)
    ))

    combination_rule = None
    description = None

    if combination_rules:
        combination_rule, description = (
            generate_combination_description(
                matched,
                combination_rules
            )
        )

    if description is None:
        color_sentence = generate_color_sentence(f)
        impression_sentence = generate_description(
            matched,
            selected
        )

        description = (
            color_sentence
            + impression_sentence
        )

    else:
        color_sentence = generate_color_sentence(f)

        # 組み合わせルールから印象語を取得
        impression_word = combination_rule["印象語"].strip()

        # 色彩説明と印象を自然につなげる
        description = (
            color_sentence
            + f"全体として、{impression_word}印象を与えています。"
        )
      

    return (
        matched,
        words,
        selected,
        description,
        combination_rule,
    )

def interpret_from_csv(f, rules):
    matched, words, _, description = analyze_impression(f, rules)
    return matched, words, description


def save_csv(path, rows, fields):
    with open(path, 'w', encoding='utf-8-sig', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def run(inputs, out_dir, rules_path, combination_rules_path):
    rules = load_rules(rules_path)
    combination_rules = load_combination_rules(
    combination_rules_path )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    source = Path(inputs)
    is_batch = source.is_dir()
    paths = sorted(p for p in source.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}) if is_batch else [source]
    if not paths:
        raise ValueError('画像がありません')
    summary = []
    for p in paths:
        try:
            f = extract_features(p)
            (
               rows,
               words,
               selected,
               description,
                combination_rule,
             ) = analyze_impression(
                  f,
                  rules,
                  combination_rules,
                 )
            selected_words = [item['word'] for item in selected]
            result = {'features': f, 'matched_rules': rows, 'impression_words': words,
                      'selected_impressions': selected,
                      'description': description, 'rules_csv': str(rules_path),
                      "combination_rule": combination_rule,
                      "combination_rules_csv": str(combination_rules_path),
                      'caution': '閾値と印象語は仮説であり、評価実験による検証が必要です。'}
            with open(out / (p.stem + '_結果.json'), 'w', encoding='utf-8') as fp:
                json.dump(result, fp, ensure_ascii=False, indent=2)
            save_csv(out / (p.stem + '_対応結果.csv'), rows,
                     ['category', 'feature', 'value', 'label', 'impression_candidates', 'priority', 'basis'])
            summary.append({'file': p.name, 'avg_h_circular': f['avg_h_circular_chromatic'],
                            'avg_s': f['avg_s'], 'avg_v': f['avg_v'],
                            'chromatic_ratio': f['chromatic_ratio'],
                            'dominant_hue': f['dominant_hue'],
                            'edge_density_percent': f['edge_density_percent'],
                            'sharpness': f['sharpness_laplacian_variance'],
                            'edge_orientation_dominance': f['edge_orientation_dominance'],
                            'edge_quadrant_gap': f['edge_quadrant_gap'],
                            'edge_density_label': edge_rows(f, rows)[0]['特徴ラベル'],
                            'sharpness_label': edge_rows(f, rows)[1]['特徴ラベル'],
                            'edge_orientation_label': edge_rows(f, rows)[2]['特徴ラベル'],
                            'edge_quadrant_label': edge_rows(f, rows)[3]['特徴ラベル'],
                            'impression_words': '、'.join(words),
                            'selected_impression_words': '、'.join(selected_words),
                            'description': description})
            print(f'{p.name} ｜ {description}' if is_batch else description)
        except Exception as exc:
            print('ERROR:', p, exc, file=sys.stderr)
    if summary:
        save_csv(out / '画像比較一覧.csv', summary, list(summary[0].keys()))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="絵画画像の特徴を解析し、印象説明文を生成します"
    )

    parser.add_argument(
        "input",
        nargs="?",
        help="解析する画像またはフォルダ",
    )

    parser.add_argument(
        "--rules",
        default="/content/drive/MyDrive/研究室/taiou.csv",
        help="対応表CSVのパス",
    )

    parser.add_argument(
        "--combination-rules",
        dest="combination_rules",
        default="/content/drive/MyDrive/研究室/taiou_combination.csv",
        help="組み合わせ対応表CSVのパス",
    )

    parser.add_argument(
        "--out",
        default="/content/drive/MyDrive/研究室/results",
        help="出力先フォルダ",
    )

    args = parser.parse_args()

    run(
        args.input,
        args.out,
        args.rules,
        args.combination_rules,
    )
