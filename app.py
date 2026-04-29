import streamlit as st
import pandas as pd
import pickle

# ================= 1. 页面基本设置与语言切换 =================
st.set_page_config(page_title="DVT Risk Predictor | 深静脉血栓预测", layout="centered")

# 在侧边栏最上方放置语言切换按钮
lang = st.sidebar.radio("🌐 Language / 语言", ["English", "中文"])

# ================= 2. 双语文本字典 =================
# 利用字典管理所有界面文本，方便后期修改和维护
t = {
    "title": {
        "English": "Neurosurgical DVT Risk Prediction System",
        "中文": "神经外科深静脉血栓(DVT)风险预测系统"
    },
    "desc": {
        "English": "An early warning model based on a Support Vector Machine (SVM) and a D-Dimer cascade strategy. Please input the clinical characteristics below to estimate the risk of adverse outcomes.",
        "中文": "本系统基于支持向量机 (SVM) 模型与 D-二聚体级联策略开发。请在左侧输入患者的临床基线特征及实验室指标，系统将自动计算深静脉血栓(DVT)的风险层级。"
    },
    "sidebar_title": {"English": "📝 Patient Characteristics", "中文": "📝 请输入患者特征"},
    "ett": {"English": "Endotracheal Intubation > 48h (0=No, 1=Yes)", "中文": "气管插管超过48小时 (0=否, 1=是)"},
    "position": {
        "English": "Surgical Position (0=Left Lateral, 1=Right Lateral, 2=Supine)", 
        "中文": "手术体位 (0=左侧卧, 1=右侧卧, 2=仰卧)"
    },
    "age": {"English": "Age (years)", "中文": "年龄 (岁)"},
    "bmi": {"English": "BMI (kg/m²)", "中文": "体质指数 (BMI, kg/m²)"},
    
    # 🌟 核心更新 1：修改文字提示为“小时”
    "op_dur": {"English": "Operation Duration (hours)", "中文": "手术时长 (小时)"},
    
    "fdp": {"English": "FDP (μg/mL)", "中文": "纤维蛋白降解产物 (FDP, μg/mL)"},
    "crp": {"English": "CRP (mg/L)", "中文": "C反应蛋白 (CRP, mg/L)"},
    "refinement": {"English": "Cascade Refinement Metric", "中文": "级联精筛指标"},
    "ddimer": {"English": "D-Dimer (μg/mL)", "中文": "D-二聚体 (D-Dimer, μg/mL)"},
    "btn_calc": {"English": "🚀 Calculate Risk Probability", "中文": "🚀 计算风险评估"},
    "res_title": {"English": "### 📊 Prediction Result", "中文": "### 📊 预测结果"},
    "low_step1": {"English": "**Step 1 (SVM Screening): Low Risk**", "中文": "**第一步 (SVM 初筛)：低危**"},
    "low_final": {"English": "✅ **Final Assessment: Low risk. Routine observation is recommended.**", "中文": "✅ **综合判定：患者目前处于低风险状态，建议常规观察。**"},
    "high_step1": {"English": "**Step 1 (SVM Screening): High Risk Alert，Lower extremity ultrasonography may be considered**", "中文": "**第一步 (SVM 初筛)：高危报警，可考虑行下肢超声检查**"},
    "trigger_step2": {"English": "Triggering Step 2 refinement. Checking D-Dimer...", "中文": "触发第二步精筛，检查 D-Dimer 浓度..."},
    "high_final": {"English": "🚨 **Final Assessment: HIGH RISK!** \n\nBoth SVM model and D-Dimer indicate high risk. Clinical intervention is strongly suggested.", "中文": "🚨 **综合判定：高风险！** \n\nSVM模型预警且 D-Dimer 浓度超标。建议进一步结合临床行下肢超声检查。"},
    "false_pos": {"English": "✅ **Final Assessment: False Positive Excluded (Low Risk).** \n\nSVM suggested risk, but D-Dimer is below the critical threshold. Routine observation is recommended.", "中文": "✅ **综合判定：假阳性排除 (低风险)。** \n\n虽然SVM初筛提示风险，但 D-Dimer 浓度未达危险阈值，建议常规观察。"},
    "disclaimer": {
        "English": "*Disclaimer: This tool is for research purposes only and should not be used as the sole basis for clinical decisions.*",
        "中文": "*免责声明：本工具仅供学术研究使用，不能作为临床诊疗的唯一依据。*"
    }
}

# ================= 3. 页面渲染 (根据语言选择) =================
st.title(t["title"][lang])
st.markdown(t["desc"][lang])

# 加载模型
@st.cache_resource
def load_model():
    with open('svm_model.pkl', 'rb') as f:
        model = pickle.load(f)
    return model
model = load_model()

# ================= 4. 左侧边栏特征输入 =================
st.sidebar.header(t["sidebar_title"][lang])

ett_48h = st.sidebar.selectbox(t["ett"][lang], [0, 1])
position = st.sidebar.selectbox(t["position"][lang], [0, 1, 2])
age = st.sidebar.number_input(t["age"][lang], min_value=0, max_value=120, value=50, step=1)
bmi = st.sidebar.number_input(t["bmi"][lang], min_value=10.0, max_value=50.0, value=24.0, step=0.1)

# 🌟 核心更新 2：将输入框的参数改为适合“小时”的浮点数，步长(step)设为 0.1
op_dur = st.sidebar.number_input(t["op_dur"][lang], min_value=0.0, max_value=24.0, value=2.0, step=0.1)

fdp = st.sidebar.number_input(t["fdp"][lang], min_value=0.0, max_value=200.0, value=5.0, step=0.1)
crp = st.sidebar.number_input(t["crp"][lang], min_value=0.0, max_value=300.0, value=10.0, step=0.1)

st.sidebar.markdown("---")
st.sidebar.subheader(t["refinement"][lang])
d_dimer = st.sidebar.number_input(t["ddimer"][lang], min_value=0.0, max_value=50.0, value=1.0, step=0.1)

# ================= 5. 预测与级联逻辑 =================
# 务必在最终部署前，将这里替换为你数据跑出来的真实最优切点
SVM_CUTOFF = 0.122      
DDIMER_CUTOFF = 3

if st.button(t["btn_calc"][lang]):
    input_data = pd.DataFrame({
        'ETT_48H': [ett_48h], 'POSITION': [position], 'AGE': [age],
        'BMI': [bmi], 'OP_DUR': [op_dur], 'FDP': [fdp], 'CRP': [crp]
    })
    
    # 后台依然计算概率，但不展示给用户看
    prob = model.predict_proba(input_data)[0][1]
    
    st.markdown(t["res_title"][lang])
    
    # 根据后台概率进行风险分级
    if prob < SVM_CUTOFF:
        st.success(t['low_step1'][lang])
        st.info(t["low_final"][lang])
    else:
        st.warning(t['high_step1'][lang])
        st.write(t["trigger_step2"][lang])
        
        # 触发第二步 D-Dimer 判断
        if d_dimer >= DDIMER_CUTOFF:
            st.error(t["high_final"][lang])
        else:
            st.success(t["false_pos"][lang])

# 添加学术免责声明
st.markdown("---")
st.caption(t["disclaimer"][lang])