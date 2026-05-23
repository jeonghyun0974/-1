# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import os
import urllib.request

# ══════════════════════════════════════════════════════════
#  페이지 설정
# ══════════════════════════════════════════════════════════
st.set_page_config(
    page_title="당뇨병 위험도 진단 시스템",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════
#  전역 CSS
# ══════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;500;700;900&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Noto Sans KR', sans-serif !important;
}

/* ── 배경 ── */
.stApp { background: #f4f7f4; }

/* ── 사이드바 ── */
section[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 2px solid #e2ede7;
}
section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    color: #1a6b4a;
}

/* ── 사이드바 라벨 ── */
section[data-testid="stSidebar"] label {
    font-size: 0.97rem !important;
    font-weight: 600 !important;
    color: #2d4a3a !important;
}

/* ── 사이드바 분석 버튼 ── */
section[data-testid="stSidebar"] .stButton > button {
    background: linear-gradient(135deg, #1a6b4a, #2e9e72) !important;
    color: #fff !important;
    font-size: 1.1rem !important;
    font-weight: 700 !important;
    border-radius: 14px !important;
    border: none !important;
    padding: 14px 0 !important;
    width: 100% !important;
    margin-top: 8px;
    box-shadow: 0 4px 14px rgba(30,107,74,0.25) !important;
    transition: all 0.2s !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 7px 20px rgba(30,107,74,0.35) !important;
}

/* ── 라디오 ── */
.stRadio > div { gap: 10px; flex-wrap: wrap; }
.stRadio > div > label {
    font-size: 1rem !important;
    font-weight: 500 !important;
    padding: 8px 18px !important;
    border-radius: 50px !important;
    border: 2px solid #c8e6d4 !important;
    background: #f2fbf6 !important;
    cursor: pointer;
    transition: all 0.2s;
}
.stRadio > div > label:hover { border-color: #2e9e72 !important; }

/* ── 메인 헤더 ── */
.top-header {
    background: linear-gradient(120deg, #1a6b4a 0%, #279460 55%, #3dba82 100%);
    border-radius: 20px;
    padding: 34px 44px 30px;
    margin-bottom: 28px;
    box-shadow: 0 6px 28px rgba(26,107,74,0.18);
    position: relative;
    overflow: hidden;
}
.top-header::after {
    content: "🩺";
    font-size: 130px;
    position: absolute;
    right: 36px; top: -10px;
    opacity: 0.1; line-height: 1;
}
.top-title { font-size: 2.2rem; font-weight: 900; color: #fff; margin: 0 0 6px; letter-spacing: -0.5px; }
.top-sub   { font-size: 1rem;   color: rgba(255,255,255,0.87); margin: 0; line-height: 1.6; }

/* ── 카드 ── */
.card {
    background: #ffffff;
    border-radius: 18px;
    padding: 28px 30px;
    margin-bottom: 20px;
    box-shadow: 0 2px 14px rgba(0,0,0,0.06);
    border: 1.5px solid #deeee6;
}
.card-title {
    font-size: 1.15rem; font-weight: 700;
    color: #1a6b4a; margin: 0 0 18px;
    display: flex; align-items: center; gap: 7px;
}

/* ── 결과 메트릭 그리드 ── */
.metric-row { display: grid; grid-template-columns: repeat(3,1fr); gap: 14px; margin: 14px 0; }
.metric-box {
    background: #f5faf7; border-radius: 14px;
    padding: 18px 14px; text-align: center;
    border: 2px solid #cde8d8;
}
.m-label { font-size: 0.82rem; color: #5a7a68; font-weight: 600; margin-bottom: 5px; }
.m-value { font-size: 1.8rem; font-weight: 900; color: #1a6b4a; line-height: 1.1; }
.m-sub   { font-size: 0.82rem; color: #7a9a88; margin-top: 3px; }
.c-safe    { color: #1a8f5a !important; }
.c-caution { color: #d97706 !important; }
.c-danger  { color: #dc2626 !important; }

/* ── 알림 박스 ── */
.abox {
    border-radius: 13px; padding: 14px 18px;
    font-size: 0.97rem; font-weight: 500;
    line-height: 1.65; margin: 10px 0;
}
.abox-safe    { background:#ecfdf5; border-left:5px solid #10b981; color:#065f46; }
.abox-caution { background:#fffbeb; border-left:5px solid #f59e0b; color:#78350f; }
.abox-danger  { background:#fef2f2; border-left:5px solid #ef4444; color:#7f1d1d; }
.abox-info    { background:#eff6ff; border-left:5px solid #3b82f6; color:#1e3a5f; }

/* ── 가이드 아이템 ── */
.gitem {
    background: #f8fffc; border-radius: 11px;
    padding: 14px 18px; margin: 9px 0;
    border: 1.5px solid #daf0e6;
    font-size: 0.97rem; line-height: 1.7; color: #2d3748;
}
.gitem strong { color: #1a6b4a; }

/* ── 의학용어 ── */
.dict-card {
    background: #f0faf5; border-radius: 14px;
    padding: 20px 24px; border: 2px solid #9fd4b5;
    margin: 12px 0; font-size: 1rem;
    line-height: 1.75; color: #1a3d2a;
}
.dict-term { font-size: 1.15rem; font-weight: 700; color: #1a6b4a; margin-bottom: 7px; }
.dict-none {
    background: #fefce8; border-radius: 13px;
    padding: 14px 18px; border: 2px solid #fde68a;
    color: #713f12; font-size: 0.97rem;
}

/* ── 힌트 태그 ── */
.hint-tag {
    display: inline-block;
    background: #e6f5ee; color: #1a6b4a;
    border: 1.5px solid #9fd4b5; border-radius: 50px;
    padding: 5px 15px; font-size: 0.9rem;
    font-weight: 600; margin: 4px;
}

/* ── 탭 ── */
.stTabs [data-baseweb="tab-list"] { gap: 4px; background: transparent; }
.stTabs [data-baseweb="tab"] {
    font-size: 0.97rem !important; font-weight: 600 !important;
    padding: 9px 20px !important; border-radius: 11px !important;
    color: #4a7a60 !important; background: #dff0e8 !important;
    border: none !important;
}
.stTabs [aria-selected="true"] {
    background: #1a6b4a !important; color: #fff !important;
}

/* ── 면책 ── */
.disclaimer {
    background: #f5f5f5; border-radius: 11px;
    padding: 12px 16px; font-size: 0.82rem;
    color: #999; text-align: center;
    margin-top: 28px; line-height: 1.6;
}

/* ── 대기 화면 ── */
.waiting-box {
    text-align: center; padding: 60px 20px;
    color: #7a9a80;
}
.waiting-box .w-icon { font-size: 3.5rem; }
.waiting-box .w-title { font-size: 1.15rem; font-weight: 700; margin-top: 14px; }
.waiting-box .w-sub   { font-size: 0.95rem; color: #aaa; margin-top: 6px; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
#  한글 폰트 — Streamlit Cloud 완전 지원
#  NanumGothic을 직접 다운로드해 matplotlib에 등록합니다
# ══════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def setup_korean_font():
    """
    Streamlit Cloud(리눅스)에는 한글 폰트가 없어 깨집니다.
    NanumGothic TTF를 직접 내려받아 matplotlib에 등록하면 해결됩니다.
    """
    font_path = "/tmp/NanumGothic.ttf"
    font_url  = (
        "https://github.com/googlefonts/nanum/raw/main/src/"
        "NanumGothic/NanumGothic-Regular.ttf"
    )

    # 1) 폰트 파일 다운로드 (없을 때만)
    if not os.path.exists(font_path):
        try:
            urllib.request.urlretrieve(font_url, font_path)
        except Exception:
            # 네트워크 실패 → 시스템 폰트 중 한글 지원 폰트로 대체
            for name in ["NanumGothic", "NanumBarunGothic", "Malgun Gothic",
                         "Apple SD Gothic Neo", "UnDotum", "Baekmuk Gulim"]:
                if name in {f.name for f in fm.fontManager.ttflist}:
                    plt.rc("font", family=name)
                    plt.rcParams["axes.unicode_minus"] = False
                    return name
            plt.rcParams["axes.unicode_minus"] = False
            return "default"

    # 2) matplotlib 폰트 매니저에 등록
    fm.fontManager.addfont(font_path)
    prop = fm.FontProperties(fname=font_path)
    font_name = prop.get_name()

    plt.rc("font", family=font_name)
    plt.rcParams["axes.unicode_minus"] = False
    return font_name

FONT_NAME = setup_korean_font()


# ══════════════════════════════════════════════════════════
#  의학 용어 사전
# ══════════════════════════════════════════════════════════
MEDICAL_DICTIONARY = {
    "수축기 혈압": "심장이 피를 온몸으로 짜낼 때, 혈관이 받는 '가장 높은 압력'이에요. 흔히 '최고 혈압' 또는 '앞에 혈압'이라고도 불러요.",
    "이완기 혈압": "심장이 피를 다 짜내고 다시 쉴 때, 혈관에 남은 '가장 낮은 압력'이에요. 흔히 '최저 혈압' 또는 '뒤에 혈압'이라고 해요.",
    "공복 혈당": "아침에 일어나서 아무것도 먹지 않은 빈속(8시간 이상)일 때 측정한 피 속의 설탕 수치예요. 당뇨를 진단하는 중요한 기준이 됩니다.",
    "당화혈색소": "최근 2~3달 동안 내 몸속의 평균 혈당이 어땠는지 보여주는 성적표예요. 하루 이틀 굶는다고 속일 수 없는 아주 정확한 당뇨 점수랍니다.",
    "체질량지수(BMI)": "내 키에 비해서 몸무게가 적당한지, 혹은 뚱뚱한지를 숫자로 계산해 본 '비만도 성적표'예요.",
    "고혈압": "혈관의 압력이 정상보다 높아서 혈관 벽이 지치고 있는 상태예요. 방치하면 혈관이 막힐 수 있어 약이나 식단으로 꼭 낮춰야 해요.",
    "대사증후군": "배가 많이 나오고, 혈압도 높고, 혈당도 높고, 피에 기름기도 끼는 증상들이 한꺼번에 찾아온 상태예요. 만성질환의 종합선물세트 같아서 관리가 필요해요.",
    "중성지방": "우리가 밥이나 빵을 먹고 남은 에너지가 뱃살이나 핏속에 기름 형태로 저장된 거예요. 너무 많으면 피가 끈적해져서 안 좋아요.",
    "콜레스테롤": "핏속을 돌아다니는 기름기 성분이에요. 좋은 콜레스테롤(HDL)은 혈관을 청소해 주고, 나쁜 콜레스테롤(LDL)은 혈관을 막히게 해요.",
    "당뇨병": "몸속에서 인슐린이라는 열쇠가 제대로 작동하지 않아, 밥을 먹어도 기운으로 가지 못하고 오줌으로 설탕(당)이 섞여 나오는 병이에요.",
}


# ══════════════════════════════════════════════════════════
#  모델 학습 (캐싱)
# ══════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def load_and_train():
    def try_load(fname):
        for base in [".", "data"]:
            p = os.path.join(base, fname)
            if os.path.exists(p):
                return pd.read_csv(p)
        return None

    dfs = []
    df1 = try_load("diabetes.csv")
    if df1 is not None:
        dfs.append(pd.DataFrame({
            "Age": df1["Age"], "Gender": "Female", "BMI": df1["BMI"],
            "Glucose": df1["Glucose"],
            "HighBloodPressure": np.where(df1["BloodPressure"] >= 130, 1, 0),
            "Smoking": np.random.choice([0, 1], size=len(df1)),
            "Target_Diabetes": df1["Outcome"],
        }))

    df2 = try_load("diabetes_prediction_dataset.csv")
    if df2 is not None:
        sm = {"never": 0, "No Info": 0, "current": 1, "former": 1, "not current": 0, "ever": 1}
        dfs.append(pd.DataFrame({
            "Age": df2["age"], "Gender": df2["gender"], "BMI": df2["bmi"],
            "Glucose": df2["blood_glucose_level"], "HighBloodPressure": df2["hypertension"],
            "Smoking": df2["smoking_history"].map(sm).fillna(0).astype(int),
            "Target_Diabetes": df2["diabetes"],
        }))

    df3 = try_load("obesity_data.csv")
    if df3 is not None:
        dfs.append(pd.DataFrame({
            "Age": df3["Age"], "Gender": df3["Gender"], "BMI": df3["BMI"],
            "Glucose": np.nan, "HighBloodPressure": np.nan,
            "Smoking": np.nan, "Target_Diabetes": np.nan,
        }))

    using_demo = (len(dfs) == 0)
    if using_demo:
        np.random.seed(42)
        combined = pd.DataFrame({
            "Age": np.random.randint(20, 80, 800),
            "Gender": np.random.choice(["Male", "Female"], 800),
            "BMI": np.random.uniform(16, 40, 800),
            "Glucose": np.random.randint(70, 220, 800),
            "HighBloodPressure": np.random.choice([0, 1], 800, p=[0.7, 0.3]),
            "Smoking": np.random.choice([0, 1], 800, p=[0.6, 0.4]),
            "Target_Diabetes": np.random.choice([0, 1], 800, p=[0.75, 0.25]),
        })
    else:
        combined = pd.concat(dfs, ignore_index=True)

    combined = combined[combined["Gender"].astype(str).str.capitalize().isin(["Male", "Female"])].copy()
    combined["Gender"] = combined["Gender"].str.capitalize()

    def ob_lbl(bmi):
        if bmi < 18.5:   return "저체중"
        elif bmi < 23.0: return "정상 체중"
        elif bmi < 25.0: return "과체중"
        elif bmi < 30.0: return "경도 비만"
        else:            return "고도 비만"

    combined["Target_Obesity"]    = combined["BMI"].apply(ob_lbl)
    combined["Glucose"]           = combined["Glucose"].fillna(combined["Glucose"].mean())
    combined["HighBloodPressure"] = combined["HighBloodPressure"].fillna(0)
    combined["Smoking"]           = combined["Smoking"].fillna(0)
    combined["Target_Diabetes"]   = combined["Target_Diabetes"].fillna(0).astype(int)

    le_g = LabelEncoder(); combined["Gender_Encoded"]         = le_g.fit_transform(combined["Gender"])
    le_o = LabelEncoder(); combined["Target_Obesity_Encoded"] = le_o.fit_transform(combined["Target_Obesity"])

    # 비만 모델
    X_ob = combined[["Age", "Gender_Encoded", "BMI"]]
    y_ob = combined["Target_Obesity_Encoded"]
    Xtr_ob, _, ytr_ob, _ = train_test_split(X_ob, y_ob, test_size=0.2, random_state=42, stratify=y_ob)
    sc_ob = StandardScaler()
    mod_ob = RandomForestClassifier(n_estimators=100, random_state=42)
    mod_ob.fit(sc_ob.fit_transform(Xtr_ob), ytr_ob)

    # 당뇨 모델
    X_d = combined[["Age", "Gender_Encoded", "BMI", "Glucose", "HighBloodPressure", "Smoking"]]
    y_d = combined["Target_Diabetes"]
    Xtr_d, _, ytr_d, _ = train_test_split(X_d, y_d, test_size=0.2, random_state=42, stratify=y_d)
    sc_d = StandardScaler()
    mod_d = RandomForestClassifier(n_estimators=100, random_state=42)
    mod_d.fit(sc_d.fit_transform(Xtr_d), ytr_d)

    return dict(mod_ob=mod_ob, mod_d=mod_d, sc_ob=sc_ob, sc_d=sc_d,
                le_g=le_g, le_o=le_o, using_demo=using_demo)


# ══════════════════════════════════════════════════════════
#  예측 로직
# ══════════════════════════════════════════════════════════
def run_prediction(m, age, gender_val, height, weight, smoking_val, sbp, dbp, glucose):
    hm     = height / 100
    bmi    = weight / (hm ** 2)
    hi_bp  = 1 if (sbp >= 130 or dbp >= 80) else 0
    smoke  = 1 if smoking_val else 0
    g_enc  = m["le_g"].transform([gender_val])[0]

    X_ob = pd.DataFrame([[age, g_enc, bmi]], columns=["Age", "Gender_Encoded", "BMI"])
    ob_enc   = m["mod_ob"].predict(m["sc_ob"].transform(X_ob))[0]
    ob_label = m["le_o"].inverse_transform([ob_enc])[0]

    X_d = pd.DataFrame([[age, g_enc, bmi, glucose, hi_bp, smoke]],
                       columns=["Age", "Gender_Encoded", "BMI", "Glucose", "HighBloodPressure", "Smoking"])
    ai_pred  = m["mod_d"].predict(m["sc_d"].transform(X_d))[0]
    ai_proba = m["mod_d"].predict_proba(m["sc_d"].transform(X_d))[0][1] * 100

    # Rule-based safeguard
    fp = ai_pred; fprob = ai_proba; sg = False
    if glucose >= 126:
        fp = 1; sg = True
        fprob = max(95.0 if glucose >= 200 else (80.0 if glucose >= 150 else 71.0), ai_proba)
    elif glucose >= 100:
        fprob = max(45.0, ai_proba)

    nw_min = 18.5 * (hm ** 2)
    nw_max = 23.0 * (hm ** 2)
    if bmi < 18.5:
        wg = f"정상 체중까지 약 {nw_min - weight:.1f}kg 더 늘리시면 좋아요."; wt = "under"
    elif bmi >= 23.0:
        wg = f"정상 체중까지 약 {weight - nw_max:.1f}kg 줄이시면 도움이 돼요."; wt = "over"
    else:
        wg = f"지금 딱 좋은 체중이에요! (적정 범위: {nw_min:.1f}~{nw_max:.1f}kg)"; wt = "normal"

    return dict(bmi=bmi, ob_label=ob_label, fp=fp, fprob=fprob,
                sg=sg, hi_bp=hi_bp, wg=wg, wt=wt)


# ══════════════════════════════════════════════════════════
#  차트 (FONT_NAME 전역 변수 사용 → 한글 깨짐 해결)
# ══════════════════════════════════════════════════════════
def make_bmi_chart(bmi, name):
    fp = {"family": FONT_NAME}
    fig, ax = plt.subplots(figsize=(8, 2.0))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    segs = [
        (0,    18.5, "#5fa8d3", "저체중"),
        (18.5, 23.0, "#57cc99", "정상"),
        (23.0, 25.0, "#f4a261", "과체중"),
        (25.0, 30.0, "#e76f51", "경도비만"),
        (30.0, 42.0, "#c62828", "비만"),
    ]
    for s, e, c, lbl in segs:
        ax.barh([0], [e - s], left=[s], color=c, alpha=0.82, height=0.55)
        ax.text((s + e) / 2, 0, lbl, ha="center", va="center",
                fontsize=9, color="white", fontweight="bold",
                fontproperties=fm.FontProperties(family=FONT_NAME))

    ax.axvline(x=bmi, color="#111", linestyle="--", linewidth=2.2, zorder=5)
    ax.plot(bmi, 0, marker="v", color="#111", markersize=15, zorder=6)
    ax.text(bmi, 0.37, f"내 BMI\n{bmi:.1f}", ha="center", va="center",
            fontsize=9, fontweight="bold", color="#111",
            fontproperties=fm.FontProperties(family=FONT_NAME))

    ax.set_xlim(10, 42); ax.set_ylim(-0.6, 0.7)
    ax.set_yticks([])
    ax.set_xlabel("체질량지수 (BMI)", fontsize=9.5, color="#555",
                  fontproperties=fm.FontProperties(family=FONT_NAME))
    ax.set_title(f"{name}님의 BMI 위치", fontsize=11.5, fontweight="bold",
                 color="#1a6b4a", pad=8,
                 fontproperties=fm.FontProperties(family=FONT_NAME, weight="bold"))
    ax.spines[["top", "right", "left"]].set_visible(False)
    plt.tight_layout(pad=1.0)
    return fig


def make_diabetes_chart(prob, name):
    fig, ax = plt.subplots(figsize=(8, 2.0))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    ax.barh([0], [40],           color="#57cc99", alpha=0.85, height=0.55)
    ax.barh([0], [30], left=[40], color="#ffb703", alpha=0.85, height=0.55)
    ax.barh([0], [30], left=[70], color="#e63946", alpha=0.85, height=0.55)

    for x, lbl in [(20, "안전"), (55, "주의"), (85, "위험")]:
        ax.text(x, 0, lbl, ha="center", va="center",
                fontsize=9, color="white", fontweight="bold",
                fontproperties=fm.FontProperties(family=FONT_NAME))

    ax.axvline(x=prob, color="#111", linestyle="-", linewidth=2.8, zorder=5)
    ax.plot(prob, 0, marker="*", color="#FFD700", markersize=20,
            markeredgecolor="#111", markeredgewidth=1.1, zorder=6)
    ax.text(prob, 0.37, f"내 위험도\n{prob:.1f}%", ha="center", va="center",
            fontsize=9, fontweight="bold", color="#111",
            fontproperties=fm.FontProperties(family=FONT_NAME))

    ax.set_xlim(0, 100); ax.set_ylim(-0.6, 0.7)
    ax.set_yticks([])
    ax.set_xlabel("당뇨 발생 가능성 (%)", fontsize=9.5, color="#555",
                  fontproperties=fm.FontProperties(family=FONT_NAME))
    ax.set_title(f"{name}님의 당뇨병 위험 게이지", fontsize=11.5, fontweight="bold",
                 color="#1a6b4a", pad=8,
                 fontproperties=fm.FontProperties(family=FONT_NAME, weight="bold"))
    ax.spines[["top", "right", "left"]].set_visible(False)
    plt.tight_layout(pad=1.0)
    return fig


# ══════════════════════════════════════════════════════════
#  메인
# ══════════════════════════════════════════════════════════
def main():

    # ── 모델 사전 로드 ─────────────────────────
    with st.spinner("AI 모델 준비 중..."):
        m = load_and_train()

    # ══════════════════════════════
    #  사이드바 — 입력 폼
    # ══════════════════════════════
    with st.sidebar:
        st.markdown("## 🏥 건강 정보 입력")
        st.markdown("---")

        # 기본 정보
        st.markdown("**👤 기본 정보**")
        name   = st.text_input("이름", value="홍길동", max_chars=10)
        age    = st.slider("나이", 5, 100, 50, 1)
        gender = st.radio("성별", ["남성 (Male)", "여성 (Female)"], horizontal=False)
        gender_val = "Male" if "Male" in gender else "Female"

        st.markdown("---")

        # 신체 정보
        st.markdown("**⚖️ 신체 정보**")
        height = st.slider("키 (cm)", 100, 220, 165, 1)
        weight = st.slider("몸무게 (kg)", 20, 200, 65, 1)
        hm_prev = height / 100
        bmi_prev = weight / (hm_prev ** 2)
        st.caption(f"📐 현재 BMI: **{bmi_prev:.1f}**")

        st.markdown("---")

        # 건강 정보
        st.markdown("**❤️ 건강 정보**")
        smoking_choice = st.radio("현재 흡연 중이신가요?", ["아니오 🚭", "예 🚬"])
        smoking_val    = "예" in smoking_choice

        sbp = st.slider("최고 혈압 (수축기, mmHg)", 70, 220, 120, 1)
        dbp = st.slider("최저 혈압 (이완기, mmHg)", 40, 140, 80, 1)

        bp_ok  = sbp >= 130 or dbp >= 80
        bp_msg = f"⚠️ 고혈압 범위 ({sbp}/{dbp})" if bp_ok else f"✅ 정상 혈압 ({sbp}/{dbp})"
        st.caption(bp_msg)

        glucose = st.slider("공복 혈당 (mg/dL)", 50, 400, 95, 1)
        if glucose >= 126:
            st.caption(f"🚨 당뇨 확진 기준 혈당 ({glucose}mg/dL)")
        elif glucose >= 100:
            st.caption(f"⚠️ 당뇨 전단계 혈당 ({glucose}mg/dL)")
        else:
            st.caption(f"✅ 정상 혈당 ({glucose}mg/dL)")

        st.markdown("---")

        # 분석 버튼
        run_btn = st.button("🔍 위험도 분석하기", use_container_width=True)

        if m["using_demo"]:
            st.caption("ℹ️ 샘플 데이터로 학습된 모델입니다. CSV 파일을 같은 폴더에 넣으면 실제 데이터로 동작해요.")

    # ══════════════════════════════
    #  메인 영역
    # ══════════════════════════════

    # ── 상단 헤더 ──────────────────
    st.markdown("""
    <div class="top-header">
      <p class="top-title">🩺 당뇨병 위험도 진단 시스템</p>
      <p class="top-sub">
        간단한 건강 정보 입력만으로 당뇨 위험도와 비만도를 함께 확인하고<br>
        나만의 맞춤 건강 가이드를 받아보세요.
      </p>
    </div>
    """, unsafe_allow_html=True)

    # ── 분석 실행 ──────────────────
    if run_btn:
        with st.spinner("분석 중입니다..."):
            r = run_prediction(m, age, gender_val, height, weight,
                               smoking_val, sbp, dbp, glucose)
        st.session_state["result"] = r
        st.session_state["name"]   = name.strip() or "이용자"
        st.session_state["inp"]    = dict(sbp=sbp, dbp=dbp, glucose=glucose)

    # ── 탭 ─────────────────────────
    tab_r, tab_g, tab_d = st.tabs(["📊 진단 결과", "🥗 건강 가이드", "📖 의학 용어 사전"])

    # ════════════════════════
    #  탭 1 : 진단 결과
    # ════════════════════════
    with tab_r:
        if "result" not in st.session_state:
            st.markdown("""
            <div class="waiting-box">
              <div class="w-icon">📋</div>
              <div class="w-title">아직 분석 결과가 없어요</div>
              <div class="w-sub">왼쪽 사이드바에서 건강 정보를 입력하고<br><strong>'위험도 분석하기'</strong> 버튼을 눌러 주세요.</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            r    = st.session_state["result"]
            name = st.session_state["name"]
            inp  = st.session_state["inp"]
            prob = r["fprob"]

            if prob <= 40:
                rc, rt, rd, ac = "c-safe",    "🟢 안전", "현재 당뇨 위험이 낮아요. 지금처럼 유지하세요!", "abox-safe"
            elif prob <= 70:
                rc, rt, rd, ac = "c-caution", "🟡 주의", "당뇨 전단계 가능성이 있어요. 생활 습관을 점검해 보세요.", "abox-caution"
            else:
                rc, rt, rd, ac = "c-danger",  "🔴 위험", "당뇨 위험이 높습니다. 빠른 시일 내에 병원을 방문하세요.", "abox-danger"

            # 종합 성적표
            st.markdown(f"<div class='card'><p class='card-title'>🏅 {name}님의 종합 건강 성적표</p>", unsafe_allow_html=True)
            st.markdown(f"""
            <div class="metric-row">
              <div class="metric-box">
                <div class="m-label">BMI 점수</div>
                <div class="m-value">{r['bmi']:.1f}</div>
                <div class="m-sub">{r['ob_label']}</div>
              </div>
              <div class="metric-box">
                <div class="m-label">당뇨 위험도</div>
                <div class="m-value {rc}">{rt}</div>
                <div class="m-sub">발생 가능성 {prob:.1f}%</div>
              </div>
              <div class="metric-box">
                <div class="m-label">혈압 상태</div>
                <div class="m-value" style="font-size:1.4rem;">{"⚠️ 고혈압" if r['hi_bp'] else "✅ 정상"}</div>
                <div class="m-sub">{inp['sbp']}/{inp['dbp']} mmHg</div>
              </div>
            </div>
            <div class="abox {ac}">{rd}</div>
            """, unsafe_allow_html=True)

            if r["sg"]:
                st.markdown(f"""
                <div class="abox abox-danger">
                  🚨 <strong>공복 혈당 {inp['glucose']}mg/dL — 당뇨 확진 기준 수치입니다.</strong><br>
                  즉시 내과·가정의학과를 방문하여 정확한 검사를 받으시기 바랍니다.
                </div>
                """, unsafe_allow_html=True)

            st.markdown(f'<div class="abox abox-info">⚖️ {r["wg"]}</div>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

            # 차트
            st.markdown("<div class='card'><p class='card-title'>📈 건강 상태 그래프</p>", unsafe_allow_html=True)
            st.pyplot(make_bmi_chart(r["bmi"], name))
            st.markdown("<br>", unsafe_allow_html=True)
            st.pyplot(make_diabetes_chart(prob, name))
            st.markdown("</div>", unsafe_allow_html=True)

            # 면책
            st.markdown("""
            <div class="disclaimer">
              ⚠️ 본 서비스는 AI 기반 <strong>참고용</strong> 위험도 예측 도구입니다.
              실제 진단·치료는 반드시 의료 전문가와 상담하시기 바랍니다.
            </div>
            """, unsafe_allow_html=True)

    # ════════════════════════
    #  탭 2 : 건강 가이드
    # ════════════════════════
    with tab_g:
        if "result" not in st.session_state:
            st.markdown("""
            <div class="waiting-box">
              <div class="w-icon">🥗</div>
              <div class="w-title">먼저 진단을 받아 보세요</div>
              <div class="w-sub">왼쪽 사이드바에서 정보를 입력하고 분석하면<br>맞춤 건강 가이드를 드려요.</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            r    = st.session_state["result"]
            name = st.session_state["name"]
            inp  = st.session_state["inp"]

            st.markdown(f"<div class='card'><p class='card-title'>🥗 {name}님 맞춤 건강 가이드</p>", unsafe_allow_html=True)

            # 체중 조언
            st.markdown("**⚖️ 체중 관리 조언**")
            if "저체중" in r["ob_label"]:
                items = [
                    ("🥩", "매끼 단백질 챙기기", "두부·계란·살코기·생선 등을 꼭 드세요. 근육을 지켜야 건강해요."),
                    ("🥛", "조금씩 자주 드세요", "소화가 잘 되도록 간식으로 우유나 견과류를 권장해요."),
                ]
            elif "정상" in r["ob_label"]:
                items = [
                    ("👏", "훌륭한 체중이에요!", "지금의 균형 잡힌 식습관을 그대로 유지해 주세요."),
                    ("🚶", "근손실 방지", "걷기 운동과 콩·두부 섭취를 꾸준히 하시면 더욱 좋아요."),
                ]
            else:
                items = [
                    ("🍚", "밥 양 조금만 줄이기", "무리하게 굶지 말고 평소보다 3분의 1공기만 줄여 보세요."),
                    ("🍵", "음료 바꾸기", "달달한 믹스커피 대신 따뜻한 보리차·녹차를 드셔 보세요."),
                    ("🥣", "국물보단 건더기", "국물에는 소금·지방이 많으니 건더기 위주로 드세요."),
                ]
            for ico, ttl, dsc in items:
                st.markdown(f"""
                <div class="gitem">
                  {ico} <strong>{ttl}</strong><br>
                  <span style="color:#4a7a6a; padding-left:22px;">{dsc}</span>
                </div>
                """, unsafe_allow_html=True)

            # 당뇨 예방
            st.markdown("<br>**🩸 당뇨병 예방 & 혈당 관리**")
            if inp["glucose"] >= 126:
                st.markdown('<div class="abox abox-danger">🚨 혈당이 매우 높습니다! 설탕·과당 음료·믹스커피 섭취를 즉시 중단하고 의사 진료를 받으세요.</div>',
                            unsafe_allow_html=True)
            for num, ttl, dsc in [
                ("①", "식사 순서 바꾸기", "채소 → 단백질(고기·생선) → 탄수화물(밥) 순서로 드시면 혈당이 천천히 올라가요."),
                ("②", "잡곡밥으로 바꾸기", "흰쌀밥·밀가루 음식 대신 현미·보리·잡곡을 섞어 드시는 게 훨씬 건강해요."),
                ("③", "규칙적인 식사 시간", "아침·점심·저녁을 정해진 시간에 드셔야 췌장이 지치지 않아요."),
                ("④", "식후 20~30분 산책", "가볍게 걷기만 해도 혈당이 눈에 띄게 내려간답니다."),
            ]:
                st.markdown(f"""
                <div class="gitem">
                  <strong style="color:#1a6b4a;">{num} {ttl}</strong><br>
                  <span style="color:#4a6a5a; padding-left:18px;">{dsc}</span>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)

    # ════════════════════════
    #  탭 3 : 의학 용어 사전
    # ════════════════════════
    with tab_d:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("<p class='card-title'>📖 병원에서 들은 어려운 용어, 쉽게 알아봐요</p>", unsafe_allow_html=True)
        st.markdown("""
        <p style="font-size:0.97rem; color:#5a7a68; margin-bottom:16px;">
          궁금한 의학 용어를 검색창에 입력하시면 쉬운 말로 설명해 드려요.<br>
          예) <strong>혈당</strong>, <strong>혈압</strong>, <strong>콜레스테롤</strong>, <strong>당뇨</strong> 등
        </p>
        """, unsafe_allow_html=True)

        search = st.text_input(
            "🔎 궁금한 용어를 입력하세요",
            placeholder="예: 혈당, 콜레스테롤, 당뇨병 …",
        )

        if search.strip():
            hits = {k: v for k, v in MEDICAL_DICTIONARY.items() if search.strip() in k}
            if hits:
                for term, defn in hits.items():
                    st.markdown(f"""
                    <div class="dict-card">
                      <div class="dict-term">💡 {term}</div>
                      {defn}
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="dict-none">
                  😢 <strong>'{search}'</strong>에 대한 설명을 찾지 못했어요.<br>
                  단어를 줄여서 다시 검색해 보시거나, 아래 추천 검색어를 입력해 보세요.<br><br>
                  👉 <strong>추천 검색어:</strong> 수축기, 이완기, 공복, 당화, 체질량, 고혈압, 대사, 중성, 콜레스테롤, 당뇨
                </div>
                """, unsafe_allow_html=True)
        else:
            # 검색 전: 키워드 태그만 표시 (내용은 숨김)
            hints = ["수축기 혈압", "이완기 혈압", "공복 혈당", "당화혈색소",
                     "체질량지수(BMI)", "고혈압", "대사증후군", "중성지방", "콜레스테롤", "당뇨병"]
            tags = "".join(f'<span class="hint-tag">🔖 {h}</span>' for h in hints)
            st.markdown(f"<div style='margin:8px 0 12px;'>{tags}</div>", unsafe_allow_html=True)
            st.markdown("<p style='color:#aaa; font-size:0.88rem;'>위 키워드를 검색창에 입력하면 설명이 나타나요.</p>",
                        unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
