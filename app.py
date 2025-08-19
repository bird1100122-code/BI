
import streamlit as st
import numpy as np
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="五花色（♥️ ♦️ ♠️ ♣️ 🃏）AI 預測 · 手機友好（集成 + 建議模式）", layout="wide")

# ================== 常數 ==================
LABELS = ["紅心","方塊","黑桃","梅花","王"]
EMOJI  = {"紅心":"♥️","方塊":"♦️","黑桃":"♠️","梅花":"♣️","王":"🃏"}

# ================== 狀態 ==================
if "history" not in st.session_state:
    st.session_state.history = []
if "model" not in st.session_state:
    st.session_state.model = RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=42
    )

# ================== Sidebar ==================
with st.sidebar:
    st.header("⚙️ 設定（模型與顯示）")
    look_back = st.slider("訓練視窗（用幾步預測下一步）", 3, 30, 8, 1)
    topn = st.slider("Top‑N 建議數量", 1, 5, 3, 1)

    st.markdown("###### 集成權重 / 校準 / 門檻")
    alpha = st.slider("RF 權重 α（越高越依賴隨機森林）", 0.0, 1.0, 0.6, 0.05)
    temperature = st.slider("溫度縮放 T（>1 降低自信）", 0.8, 2.0, 1.1, 0.05)
    laplace = st.slider("馬可夫平滑（拉普拉斯）", 0.0, 2.0, 1.0, 0.1)
    conf_thresh = st.slider("基準門檻（低於此值 → 觀望）", 0.20, 0.70, 0.30, 0.01)

    st.markdown("###### 建議模式")
    mode = st.selectbox("選擇模式", ["自適應","嚴格（用門檻）","寬鬆（永遠給 Top‑1）"])

    st.markdown("###### 顯示")
    show_road = st.toggle("顯示簡易大路（手機建議關閉）", value=False)

    st.markdown("---")
    if st.button("清除紀錄 / 重置"):
        st.session_state.history = []

st.title("🎯 五花色（♥️ ♦️ ♠️ ♣️ 🃏）AI 預測（集成：RF + 馬可夫）")

# ================== 按鍵（2×2 + 王置中） ==================
r1c1, r1c2 = st.columns(2)
with r1c1:
    if st.button(f"{EMOJI['紅心']} 紅心", use_container_width=True):
        st.session_state.history.append("紅心")
with r1c2:
    if st.button(f"{EMOJI['方塊']} 方塊", use_container_width=True):
        st.session_state.history.append("方塊")

r2c1, r2c2 = st.columns(2)
with r2c1:
    if st.button(f"{EMOJI['黑桃']} 黑桃", use_container_width=True):
        st.session_state.history.append("黑桃")
with r2c2:
    if st.button(f"{EMOJI['梅花']} 梅花", use_container_width=True):
        st.session_state.history.append("梅花")

r3c1, r3c2, r3c3 = st.columns([1,1,1])
with r3c2:
    if st.button(f"{EMOJI['王']} 王", use_container_width=True):
        st.session_state.history.append("王")
with r3c3:
    if st.button("清除紀錄 ❌", use_container_width=True):
        st.session_state.history = []

# ================== 已開紀錄（精簡） ==================
st.markdown("#### 📜 已開紀錄（最近 60）")
if st.session_state.history:
    st.write(" ".join(EMOJI[x] for x in st.session_state.history[-60:]))
else:
    st.caption("尚無紀錄")

# ================== 集成預測 ==================
name_to_id = {n:i for i,n in enumerate(LABELS)}
id_to_name = {i:n for n,i in name_to_id.items()}

def _softmax(x, T=1.0):
    x = np.array(x, dtype=float) / max(T, 1e-6)
    x -= x.max()
    e = np.exp(x)
    return e / max(e.sum(), 1e-12)

def _markov_probs(seq_ids, num_classes, laplace):
    trans = np.full((num_classes, num_classes), float(laplace))
    for i in range(len(seq_ids)-1):
        a, b = seq_ids[i], seq_ids[i+1]
        trans[a, b] += 1.0
    last = seq_ids[-1]
    p = trans[last] / trans[last].sum()
    return p

def predict_topn(history_labels, k, topn, alpha, temperature, laplace):
    C = len(LABELS)
    if len(history_labels) <= k:
        return None, None, None, {"reason":"too_short"}

    seq_ids = [name_to_id[x] for x in history_labels if x in name_to_id]
    if len(seq_ids) <= k:
        return None, None, None, {"reason":"too_short"}

    # RandomForest（滑動視窗）
    X, y = [], []
    for i in range(len(seq_ids) - k):
        X.append(seq_ids[i:i+k])
        y.append(seq_ids[i+k])
    X = np.array(X); y = np.array(y)

    rf = st.session_state.model
    rf.fit(X, y)

    test = np.array(seq_ids[-k:]).reshape(1,-1)
    rf_probs = np.zeros(C)
    rf_classes = rf.classes_
    rf_p = rf.predict_proba(test)[0]
    for i, cls in enumerate(rf_classes):
        rf_probs[int(cls)] = rf_p[i]

    # Markov 一階（帶平滑）
    mk_probs = _markov_probs(seq_ids, C, laplace)

    # 溫度縮放
    rf_probs = _softmax(rf_probs, T=temperature)
    mk_probs = _softmax(mk_probs, T=temperature)

    # 集成加權
    probs = alpha * rf_probs + (1 - alpha) * mk_probs
    probs = probs / probs.sum()

    pairs = [(id_to_name[i], float(probs[i])) for i in range(C)]
    pairs.sort(key=lambda x: x[1], reverse=True)
    best_label, best_p = pairs[0]
    return pairs[:topn], pairs, (best_label, best_p), {}

def entropy(pairs):
    p = np.clip(np.array([v for _,v in pairs], dtype=float), 1e-12, 1.0)
    return float(-(p*np.log(p)).sum())

# --- 做預測 ---
need = max(6, look_back)
top_list, all_probs, best_pair, _ = (None, None, None, None)
if len(st.session_state.history) >= need:
    top_list, all_probs, best_pair, _ = predict_topn(
        st.session_state.history, look_back, topn, alpha, temperature, laplace
    )

# ================== 預測結果（按鍵下方） ==================
st.markdown("#### 🔮 預測結果")
if all_probs is None:
    st.info(f"請至少輸入 {need} 筆紀錄後顯示 AI 機率與建議。")
else:
    best_label, best_p = best_pair
    # 三種建議模式
    if mode == "寬鬆（永遠給 Top‑1）":
        st.success(f"建議：**{EMOJI[best_label]} {best_label}**　信心：`{best_p:.2f}`")
    elif mode == "嚴格（用門檻）":
        if best_p >= conf_thresh:
            st.success(f"建議：**{EMOJI[best_label]} {best_label}**　信心：`{best_p:.2f}`")
        else:
            st.warning(f"信心不足（{best_p:.2f} < {conf_thresh:.2f}），建議觀望。")
    else:
        # 自適應：用熵調整門檻（訊號強 → 熵低 → 降低門檻一些，但不低於 0.20）
        H = entropy(all_probs)
        dyn_thresh = max(0.20, conf_thresh - 0.10 * (1.2 - min(H, 1.2)))
        if best_p >= dyn_thresh:
            st.success(f"建議：**{EMOJI[best_label]} {best_label}**　信心：`{best_p:.2f}`（動態門檻：{dyn_thresh:.2f}）")
        else:
            st.warning(f"信心不足（{best_p:.2f} < {dyn_thresh:.2f}），建議觀望。")

    # 機率條
    st.markdown("**機率**")
    for label, p in all_probs:
        st.progress(p, text=f"{EMOJI[label]} {label}  {p:.2f}")

    # Top‑N 清單
    st.markdown("**Top‑N 建議**")
    for i,(lbl,p) in enumerate(top_list, start=1):
        st.write(f"Top {i}: {EMOJI[lbl]} **{lbl}**　`{p:.2f}`")

# ================== 簡易大路（開關） ==================
if show_road:
    st.markdown("#### 🔵 簡易大路（示意）")
    grid_cols, grid_rows = 14, 8
    grid = [["" for _ in range(grid_cols)] for _ in range(grid_rows)]
    x=y=0; last=None
    for h in st.session_state.history[-(grid_cols*grid_rows):]:
        if last is None or h != last:
            if last is not None:
                x += 1; y = 0
            last = h
        else:
            y += 1
            if y >= grid_rows:
                x += 1; y = 0
        if x >= grid_cols: break
        grid[y][x] = h
    cols = st.columns(grid_cols)
    for r in range(grid_rows):
        for c in range(grid_cols):
            with cols[c]:
                v = grid[r][c]
                st.markdown(EMOJI.get(v,"⬜️"))

st.caption("說明：此工具僅供統計參考，不保證準確或獲利。")
