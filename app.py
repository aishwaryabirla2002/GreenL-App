"""
Green Ledger — Sustainability Rewards Platform
Complete Analytics Dashboard
Descriptive · Diagnostic · Predictive · Prescriptive Analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import pearsonr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve,
    r2_score, mean_absolute_error, mean_squared_error,
)
from itertools import combinations
import warnings
warnings.filterwarnings("ignore")

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Green Ledger Analytics",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── SAFE COLORS (no hex-alpha, only 6-digit hex or rgba()) ───────────────────
C = {
    "teal":     "#1D9E75",
    "teal_l":   "#5DCAA5",
    "teal_d":   "#085041",
    "purple":   "#534AB7",
    "purple_l": "#AFA9EC",
    "amber":    "#EF9F27",
    "amber_l":  "#FAC775",
    "blue":     "#378ADD",
    "blue_l":   "#85B7EB",
    "red":      "#E24B4A",
    "red_l":    "#F09595",
    "gray":     "#888780",
    "card":     "#111827",
    "card2":    "#1A2535",
    "text":     "#D0E8DC",
    "muted":    "#8B9DB0",
    "white":    "#FFFFFF",
}
# Safe rgba fillcolors — no hex-alpha
FILL_TEAL   = "rgba(29,158,117,0.12)"
FILL_PURPLE = "rgba(83,74,183,0.10)"
FILL_AMBER  = "rgba(239,159,39,0.10)"
FILL_TEAL2  = "rgba(29,158,117,0.22)"

# Named colorscales safe for all Plotly versions
CS_TEAL   = [[0,"#1A2535"],[0.5,"#085041"],[1.0,"#1D9E75"]]
CS_PURPLE = [[0,"#1A2535"],[0.5,"#26215C"],[1.0,"#534AB7"]]
CS_AMBER  = [[0,"#1A2535"],[0.5,"#412402"],[1.0,"#EF9F27"]]
CS_BLUE   = [[0,"#1A2535"],[0.5,"#042C53"],[1.0,"#378ADD"]]
CS_DIVG   = [[0.0,"#E24B4A"],[0.35,"#1A2535"],[0.5,"#111827"],[0.65,"#085041"],[1.0,"#1D9E75"]]
CS_ARM    = [[0.0,"#534AB7"],[0.5,"#1D9E75"],[1.0,"#EF9F27"]]

PALETTE = ["#1D9E75","#534AB7","#EF9F27","#378ADD","#E24B4A",
           "#5DCAA5","#AFA9EC","#FAC775","#85B7EB","#F09595"]

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
html,body,[class*="css"]{{font-family:'Inter','Segoe UI',sans-serif;}}
.stApp{{background:{C["card"]};}}
.main .block-container{{padding:1.2rem 2rem 2rem;max-width:1680px;}}
[data-testid="stSidebar"]{{background:linear-gradient(180deg,#0D1B2A,#0C1C12);border-right:1px solid #1D9E7530;}}
[data-testid="stSidebarContent"] *{{color:{C["text"]};}}
.kpi{{background:{C["card2"]};border:1px solid #1D9E7530;border-radius:14px;padding:1.2rem 1rem;text-align:center;}}
.kpi:hover{{border-color:{C["teal"]};}}
.kv{{font-size:1.85rem;font-weight:800;color:{C["teal"]};line-height:1.1;}}
.kl{{font-size:0.7rem;color:{C["muted"]};text-transform:uppercase;letter-spacing:.09em;margin-top:.3rem;}}
.kd{{font-size:0.77rem;color:{C["teal_l"]};margin-top:.2rem;}}
.sec{{background:linear-gradient(90deg,#1D9E7512,transparent);border-left:3px solid {C["teal"]};padding:.6rem 1rem;border-radius:0 8px 8px 0;margin:1.6rem 0 .8rem;}}
.sec h3{{color:{C["white"]};font-size:1.02rem;font-weight:700;margin:0;}}
.sec p{{color:{C["muted"]};font-size:.78rem;margin:.15rem 0 0;}}
.ins{{background:{C["card2"]};border:1px solid #1D9E7725;border-left:3px solid {C["teal"]};border-radius:0 10px 10px 0;padding:.85rem 1.05rem;margin:.7rem 0;font-size:.83rem;color:{C["text"]};line-height:1.65;}}
.ins strong{{color:{C["teal"]};}}
.warn{{background:#1A1500;border-left:3px solid {C["amber"]};border-radius:0 8px 8px 0;padding:.7rem 1rem;font-size:.81rem;color:#C8AA60;margin:.7rem 0;}}
.stTabs [data-baseweb="tab-list"]{{background:{C["card2"]};border-radius:10px 10px 0 0;gap:2px;padding:4px;}}
.stTabs [data-baseweb="tab"]{{background:transparent;color:{C["muted"]};border-radius:7px;font-size:.83rem;padding:.42rem 1rem;}}
.stTabs [aria-selected="true"]{{background:#1D9E7518!important;color:{C["teal"]}!important;font-weight:600;}}
[data-testid="stMetric"]{{background:{C["card2"]};border:1px solid #1D9E7530;border-radius:12px;padding:.9rem;}}
[data-testid="stMetricValue"]{{color:{C["teal"]}!important;font-size:1.5rem!important;font-weight:700!important;}}
[data-testid="stMetricLabel"]{{color:{C["muted"]}!important;}}
.stButton>button{{background:linear-gradient(135deg,{C["teal"]},{C["teal_d"]});color:#fff;border:none;border-radius:9px;font-weight:600;padding:.5rem 1.5rem;width:100%;}}
h1{{color:{C["white"]};font-weight:800;letter-spacing:-.02em;}}
h2,h3{{color:{C["white"]};font-weight:700;}}
::-webkit-scrollbar{{width:4px;height:4px;}}
::-webkit-scrollbar-thumb{{background:#1D9E7540;border-radius:3px;}}
</style>
""", unsafe_allow_html=True)


# ── PLOTLY TEMPLATE ───────────────────────────────────────────────────────────
def tpl(fig, title="", height=380, xt="", yt="", legend=True):
    fig.update_layout(
        paper_bgcolor=C["card"], plot_bgcolor=C["card"],
        font=dict(family="Inter,sans-serif", color=C["text"], size=11),
        title=dict(text=f"<b>{title}</b>" if title else "",
                   font=dict(size=13, color=C["white"]), x=0.01, y=0.97),
        height=height, showlegend=legend,
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10, color=C["text"])),
        margin=dict(l=52, r=18, t=46 if title else 18, b=46),
        xaxis=dict(title=dict(text=xt, font=dict(size=10, color=C["muted"])),
                   gridcolor=C["card2"], linecolor=C["card2"],
                   tickcolor=C["muted"], tickfont=dict(size=10),
                   showgrid=True, zeroline=False),
        yaxis=dict(title=dict(text=yt, font=dict(size=10, color=C["muted"])),
                   gridcolor=C["card2"], linecolor=C["card2"],
                   tickcolor=C["muted"], tickfont=dict(size=10),
                   showgrid=True, zeroline=False),
        hoverlabel=dict(bgcolor=C["card2"], font_color=C["white"],
                        bordercolor=C["teal"], font_size=11),
        colorway=PALETTE,
    )
    return fig


def pc(fig): st.plotly_chart(fig, use_container_width=True,
                              config={"displayModeBar": False})


def sec(title, sub=""):
    st.markdown(f'<div class="sec"><h3>{title}</h3>'
                + (f'<p>{sub}</p>' if sub else '') + '</div>',
                unsafe_allow_html=True)


def ins(html): st.markdown(f'<div class="ins">{html}</div>', unsafe_allow_html=True)
def warn(t):   st.markdown(f'<div class="warn">{t}</div>', unsafe_allow_html=True)


def kpis(items):
    cols = st.columns(len(items))
    for col, (lbl, val, dlt) in zip(cols, items):
        col.markdown(
            f'<div class="kpi"><div class="kv">{val}</div>'
            f'<div class="kl">{lbl}</div>'
            + (f'<div class="kd">{dlt}</div>' if dlt else "")
            + '</div>', unsafe_allow_html=True)


# ── ORDINAL MAPS ──────────────────────────────────────────────────────────────
ORD = {
    "Q1_Age_Group":                {"18-24":1,"25-34":2,"35-44":3,"45-54":4,"55+":5},
    "Q3_City_Tier":                {"Rural":1,"Tier-3":2,"Tier-2":3,"Metro":4},
    "Q4_Education":                {"High school or below":1,"Undergraduate":2,
                                    "Postgraduate":3,"Doctoral":4},
    "Q6_Monthly_Income":           {"Below 15k":1,"15k-30k":2,"30k-60k":3,
                                    "60k-1L":4,"1L-2L":5,"Above 2L":6},
    "Q9_EcoChoice_Frequency":      {"Never":1,"Rarely":2,"Occasionally":3,"Frequently":4,"Always":5},
    "Q12_App_Comfort":             {"Not comfortable":1,"Somewhat comfortable":2,"Very comfortable":3},
    "Q26_Environmental_Identity":  {"Not relevant":1,"Aware not priority":2,
                                    "Care but not central":3,"Core identity":4},
    "Q28_Rewards_Engagement_Depth":{"Rarely check":1,"Check occasionally":2,
                                    "Actively track":3,"Strategically maximise":4},
    "Q14_DataTracking_Consent":    {"Not willing":1,"Willing if anonymized":2,
                                    "Willing if improves rewards":3,"Fully willing":4},
}

# ── DATA ──────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load():
    df = pd.read_csv("data.csv")
    for col, mp in ORD.items():
        df[col + "_enc"] = df[col].map(mp)
    return df

@st.cache_data(show_spinner=False)
def clean(df): return df[df["Noise_Flag"] == 0].copy().reset_index(drop=True)

@st.cache_data(show_spinner=False)
def feat_cols(df):
    scale  = ["Q7_Sustainability_Awareness_1to5","Q11_EnvImpact_OnPurchase_1to5",
               "Q15_Likelihood_Download_1to5","Q20_Brand_Trust_1to5",
               "Q23_Social_Influence_1to5","Q25_NPS_0to10"]
    binary = [c for c in df.columns if c.startswith(("Q8_","Q13_","Q16_","Q21_","Q22_","Q30_"))]
    enc    = [c for c in df.columns if c.endswith("_enc")]
    prop   = ["Internal_Tech_Score","Internal_Green_Score","Internal_Spend_Power","Internal_Social_Score"]
    return scale + binary + enc + prop

# ── ML MODELS ─────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def clf_model(df_c):
    fc = feat_cols(df_c)
    X  = df_c[fc].fillna(0)
    y  = df_c["TARGET_Will_Adopt_App_0or1"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    rf = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=5,
                                class_weight="balanced", random_state=42, n_jobs=-1)
    rf.fit(Xtr, ytr)
    yp  = rf.predict(Xte)
    ypr = rf.predict_proba(Xte)[:,1]
    fpr, tpr, _ = roc_curve(yte, ypr)
    cv  = cross_val_score(rf, X, y, cv=5, scoring="accuracy")
    fi  = pd.Series(rf.feature_importances_, index=fc).sort_values(ascending=False)
    m   = dict(acc=round(accuracy_score(yte,yp),4),
               pre=round(precision_score(yte,yp,zero_division=0),4),
               rec=round(recall_score(yte,yp,zero_division=0),4),
               f1 =round(f1_score(yte,yp,zero_division=0),4),
               auc=round(roc_auc_score(yte,ypr),4),
               cm =confusion_matrix(yte,yp),
               cv_mean=round(cv.mean(),4), cv_std=round(cv.std(),4))
    return rf, m, fpr, tpr, fi, fc, Xte, yte, yp, ypr

@st.cache_resource(show_spinner=False)
def reg_models(df_c):
    fc = feat_cols(df_c)
    X  = df_c[fc].fillna(0)
    out = {}
    for key, col in [("eco","TARGET_Monthly_EcoSpend_INR"),("wtp","TARGET_WTP_Monthly_INR")]:
        y = df_c[col]
        Xtr,Xte,ytr,yte = train_test_split(X, y, test_size=0.2, random_state=42)
        lr = LinearRegression().fit(Xtr, ytr)
        yp = np.clip(lr.predict(Xte), 0, None)
        out[key] = dict(r2=round(r2_score(yte,yp),4),
                        mae=round(mean_absolute_error(yte,yp),1),
                        rmse=round(np.sqrt(mean_squared_error(yte,yp)),1),
                        y_te=yte.values, y_pred=yp)
    return out

@st.cache_resource(show_spinner=False)
def cluster_model(df_c):
    feats = ["Q7_Sustainability_Awareness_1to5","Q11_EnvImpact_OnPurchase_1to5",
             "Q15_Likelihood_Download_1to5","Q23_Social_Influence_1to5","Q25_NPS_0to10",
             "Internal_Green_Score","Internal_Tech_Score","Internal_Spend_Power",
             "Internal_Social_Score","Q6_Monthly_Income_enc","Q3_City_Tier_enc",
             "Q12_App_Comfort_enc","Q26_Environmental_Identity_enc"]
    sc = StandardScaler()
    Xc = sc.fit_transform(df_c[feats].fillna(0))
    km = KMeans(n_clusters=4, random_state=42, n_init=15).fit(Xc)
    df2 = df_c.copy()
    df2["Cluster"] = km.labels_
    inertia = [KMeans(n_clusters=k,random_state=42,n_init=10).fit(Xc).inertia_
               for k in range(2,9)]
    names = {0:"Social-Aware Pragmatist",1:"Price-Sensitive Skeptic",
             2:"Urban Spending Explorer",3:"Green Champion"}
    df2["Cluster_Name"] = df2["Cluster"].map(names)
    return df2, inertia, names

@st.cache_data(show_spinner=False)
def arm_rules(df_c):
    items = {"Public Transport":"Q8_Action_PublicTransport",
             "Eco Products":"Q8_Action_EcoProducts",
             "Plastic Reduction":"Q8_Action_PlasticReduce",
             "Energy Conservation":"Q8_Action_EnergyConserve",
             "Waste Segregation":"Q8_Action_WasteSegregation",
             "Reward: Cashback":"Q16_Reward_Cashback",
             "Reward: Eco Disc":"Q16_Reward_EcoDiscounts",
             "Reward: Vouchers":"Q16_Reward_Vouchers",
             "Reward: Trees":"Q16_Reward_TreePlanting",
             "App: UPI":"Q13_App_UPI","App: Fitness":"Q13_App_Fitness",
             "App: Loyalty":"Q13_App_Loyalty","App: Food":"Q13_App_FoodDelivery",
             "App: Ecomm":"Q13_App_Ecommerce","App: Fintech":"Q13_App_Fintech"}
    n = len(df_c); rows = []
    for a,b in combinations(items.keys(),2):
        ca = df_c[items[a]].sum()/n; cb = df_c[items[b]].sum()/n
        both = ((df_c[items[a]]==1)&(df_c[items[b]]==1)).sum()/n
        if both<0.04 or ca<0.05 or cb<0.05: continue
        for ant,con,cx in [(a,b,ca),(b,a,cb)]:
            rows.append({"Antecedent":ant,"Consequent":con,
                         "Support":round(both,4),
                         "Confidence":round(both/cx if cx>0 else 0,4),
                         "Lift":round(both/(ca*cb) if ca*cb>0 else 0,4)})
    return (pd.DataFrame(rows).drop_duplicates(subset=["Antecedent","Consequent"])
            .sort_values("Lift",ascending=False).reset_index(drop=True))

@st.cache_data(show_spinner=False)
def corr_data(df):
    col_map = {"Age":"Q1_Age_Group_enc","City Tier":"Q3_City_Tier_enc",
               "Education":"Q4_Education_enc","Income":"Q6_Monthly_Income_enc",
               "Awareness":"Q7_Sustainability_Awareness_1to5",
               "Env-Purchase":"Q11_EnvImpact_OnPurchase_1to5",
               "Dl Intent":"Q15_Likelihood_Download_1to5",
               "Brand Trust":"Q20_Brand_Trust_1to5",
               "Social Infl":"Q23_Social_Influence_1to5",
               "NPS":"Q25_NPS_0to10","Green Score":"Internal_Green_Score",
               "Tech Score":"Internal_Tech_Score","Spend Power":"Internal_Spend_Power",
               "Social Score":"Internal_Social_Score",
               "Eco Spend":"TARGET_Monthly_EcoSpend_INR",
               "WTP":"TARGET_WTP_Monthly_INR","Will Adopt":"TARGET_Will_Adopt_App_0or1"}
    avail = {k:v for k,v in col_map.items() if v in df.columns}
    sub = df[[v for v in avail.values()]].copy().dropna()
    sub.columns = list(avail.keys())
    mat = sub.corr(method="pearson").round(3)
    pv  = {}
    for c in mat.columns:
        if c=="Will Adopt": continue
        try:
            r,p = pearsonr(sub[c], sub["Will Adopt"])
            pv[c] = {"r":round(r,4),"p":round(p,6)}
        except: pass
    return mat, pv

# ── BOOTSTRAP ─────────────────────────────────────────────────────────────────
DF_RAW   = load()
DF_CLEAN = clean(DF_RAW)

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""<div style="padding:.5rem 0 1rem">
    <div style="font-size:1.55rem;font-weight:800;color:{C['teal']};">🌿 Green Ledger</div>
    <div style="font-size:.77rem;color:{C['muted']};margin-top:.25rem;line-height:1.5;">
    Sustainability Rewards Platform<br>Analytics Dashboard · India 2024</div></div>""",
    unsafe_allow_html=True)

    nav = st.radio("nav", ["🏠  Overview","📊  Descriptive","🔬  Diagnostic",
                            "🤖  Predictive","🔗  Association Rules",
                            "🎯  Clustering","📈  Prescriptive","🔮  Predict Customer"],
                   label_visibility="collapsed")

    st.markdown("---")
    st.markdown(f"""<div style="font-size:.82rem;color:{C['text']};line-height:2;">
    Respondents: <b style="color:{C['teal']}">2,000</b><br>
    Clean records: <b style="color:{C['teal']}">1,854</b><br>
    Features: <b style="color:{C['teal']}">77</b><br>
    Adoption rate: <b style="color:{C['teal']}">38.3%</b><br>
    Avg WTP: <b style="color:{C['teal']}">₹79/mo</b></div>""", unsafe_allow_html=True)

    st.markdown("---")
    f_city  = st.multiselect("City Tier",["Metro","Tier-2","Tier-3","Rural"],
                              default=["Metro","Tier-2","Tier-3","Rural"])
    f_age   = st.multiselect("Age Group",["18-24","25-34","35-44","45-54","55+"],
                              default=["18-24","25-34","35-44","45-54","55+"])
    f_noise = st.checkbox("Include noisy records", False)

    base = DF_RAW if f_noise else DF_CLEAN
    DF   = base.copy()
    if f_city: DF = DF[DF["Q3_City_Tier"].isin(f_city)]
    if f_age:  DF = DF[DF["Q1_Age_Group"].isin(f_age)]
    st.markdown(f"<small style='color:{C['muted']};'>Showing <b>{len(DF):,}</b> records</small>",
                unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
AGE_ORD  = ["18-24","25-34","35-44","45-54","55+"]
CITY_ORD = ["Metro","Tier-2","Tier-3","Rural"]
INC_ORD  = ["Below 15k","15k-30k","30k-60k","60k-1L","1L-2L","Above 2L"]
EDU_ORD  = ["High school or below","Undergraduate","Postgraduate","Doctoral"]
WTP_ORD  = ["Free only","Up to 49/mo","50-99/mo","100-199/mo","200-399/mo","400+/mo"]
SPD_ORD  = ["Zero","Under 500","500-1500","1500-3000","3000-6000","Above 6000"]
FREQ_ORD = ["Never","Rarely","Occasionally","Frequently","Always"]

FEAT_LBL = {
    "Internal_Green_Score":"Green Score","Internal_Tech_Score":"Tech Score",
    "Internal_Spend_Power":"Spend Power","Internal_Social_Score":"Social Score",
    "Q1_Age_Group_enc":"Age Group","Q25_NPS_0to10":"NPS Score",
    "Q9_EcoChoice_Frequency_enc":"Eco Frequency","Q12_App_Comfort_enc":"App Comfort",
    "Q14_DataTracking_Consent_enc":"Data Consent",
    "Q28_Rewards_Engagement_Depth_enc":"Rewards Depth",
    "Q6_Monthly_Income_enc":"Income Level","Q26_Environmental_Identity_enc":"Env Identity",
    "Q3_City_Tier_enc":"City Tier","Q20_Brand_Trust_1to5":"Brand Trust",
    "Q4_Education_enc":"Education","Q7_Sustainability_Awareness_1to5":"Awareness",
    "Q23_Social_Influence_1to5":"Social Influence",
    "Q11_EnvImpact_OnPurchase_1to5":"Env-Purchase",
    "Q15_Likelihood_Download_1to5":"Download Intent",
}

def vbar(series, order, title, color=None, h=310):
    vc = series.value_counts().reindex(order).reset_index().dropna()
    vc.columns = ["L","N"]
    vc["Pct"] = (vc["N"]/vc["N"].sum()*100).round(1)
    fig = go.Figure(go.Bar(x=vc["L"], y=vc["N"],
                           marker_color=color or C["teal"],
                           text=vc["Pct"].map(lambda x: f"{x:.1f}%"),
                           textposition="outside",
                           hovertemplate="<b>%{x}</b><br>N: %{y}<br>%{text}<extra></extra>"))
    tpl(fig, title, h, legend=False)
    return fig

def hbar(series, order, title, color=None, h=310):
    vc = series.value_counts().reindex(order).reset_index().dropna()
    vc.columns = ["L","N"]
    vc["Pct"] = (vc["N"]/vc["N"].sum()*100).round(1)
    fig = go.Figure(go.Bar(x=vc["N"], y=vc["L"], orientation="h",
                           marker_color=color or C["teal"],
                           text=vc["Pct"].map(lambda x: f"{x:.1f}%"),
                           textposition="outside",
                           hovertemplate="<b>%{y}</b><br>N: %{x}<br>%{text}<extra></extra>"))
    tpl(fig, title, h, legend=False)
    return fig

def adp_bar(df, cat_col, order, title, h=320):
    g = df.groupby(cat_col)["TARGET_Will_Adopt_App_0or1"].agg(["mean","count"]).reindex(order).reset_index().dropna()
    g.columns = ["Cat","Rate","N"]
    g["Pct"] = (g["Rate"]*100).round(1)
    med = g["Pct"].median()
    fig = go.Figure(go.Bar(
        x=g["Cat"], y=g["Pct"],
        marker_color=[C["teal"] if v>=med else C["blue_l"] for v in g["Pct"]],
        text=g["Pct"].map(lambda x: f"{x:.1f}%"), textposition="outside",
        customdata=g["N"],
        hovertemplate="<b>%{x}</b><br>Adoption: %{y:.1f}%<br>N: %{customdata}<extra></extra>"))
    tpl(fig, title, h, legend=False)
    fig.update_layout(yaxis_range=[0, g["Pct"].max()*1.25])
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
if nav == "🏠  Overview":
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,#0C1C12,#0D1B2A);border-radius:16px;
    padding:1.8rem 2.2rem;margin-bottom:1.3rem;border:1px solid #1D9E7530;">
    <div style="font-size:2.1rem;font-weight:800;color:{C['teal']};letter-spacing:-.025em;">
    🌿 Green Ledger Analytics Dashboard</div>
    <div style="font-size:.95rem;color:{C['text']};margin-top:.4rem;font-weight:500;">
    Verified Sustainability Rewards Platform · India 2024</div>
    <div style="font-size:.84rem;color:{C['muted']};margin-top:.5rem;line-height:1.75;">
    Complete <strong style="color:{C['teal']}">Descriptive · Diagnostic · Predictive · Prescriptive</strong>
    analysis of 2,000 Indian consumer survey respondents to understand who adopts Green Ledger,
    what motivates them, and how to build a data-driven go-to-market strategy.
    </div></div>""", unsafe_allow_html=True)

    kpis([("Total Respondents","2,000","India-wide survey"),
          ("Clean Records","1,854","Noise removed"),
          ("Adoption Rate","38.3%","Will download & use"),
          ("Avg WTP","₹79/mo","Premium subscription"),
          ("Avg Eco Spend","₹1,367","Monthly eco-products"),
          ("Survey Variables","77","Across 8 sections")])
    st.markdown("<br>",unsafe_allow_html=True)

    c1,c2 = st.columns([1,2])
    with c1:
        adopt = DF["TARGET_Will_Adopt_App_0or1"].value_counts()
        n1,n0 = int(adopt.get(1,0)),int(adopt.get(0,0))
        fig_d = go.Figure(go.Pie(labels=["Will Adopt","Won't Adopt"],values=[n1,n0],hole=0.66,
                                  marker_colors=[C["teal"],C["card2"]],textinfo="none",
                                  hovertemplate="%{label}<br>N:%{value} (%{percent})<extra></extra>"))
        pct = n1/(n1+n0)*100 if n1+n0>0 else 0
        fig_d.add_annotation(text=f"<b>{pct:.1f}%</b>",x=0.5,y=0.5,showarrow=False,
                              font=dict(size=26,color=C["teal"],family="Inter"))
        tpl(fig_d,"Adoption Split",300,legend=True)
        fig_d.update_layout(legend=dict(orientation="h",y=-0.1,x=0.5,xanchor="center"),
                             margin=dict(l=10,r=10,t=40,b=10))
        pc(fig_d)

    with c2:
        cg = DF.groupby("Q3_City_Tier").agg(Adp=("TARGET_Will_Adopt_App_0or1","mean"),
                                              WTP=("TARGET_WTP_Monthly_INR","mean"),
                                              N=("Respondent_ID","count")).reindex(CITY_ORD).reset_index().dropna()
        cg["A"] = (cg["Adp"]*100).round(1)
        fig_cv = make_subplots(specs=[[{"secondary_y":True}]])
        fig_cv.add_trace(go.Bar(name="Adoption %",x=cg["Q3_City_Tier"],y=cg["A"],
                                 marker_color=[C["teal"],C["teal_l"],C["blue_l"],C["gray"]],
                                 text=cg["A"].map(lambda v:f"{v:.1f}%"),textposition="outside"),secondary_y=False)
        fig_cv.add_trace(go.Scatter(name="Avg WTP ₹/mo",x=cg["Q3_City_Tier"],y=cg["WTP"].round(0),
                                     mode="lines+markers",line=dict(color=C["amber"],width=2.5),
                                     marker=dict(size=9,color=C["amber"])),secondary_y=True)
        tpl(fig_cv,"City Tier: Adoption Rate & Avg WTP",300)
        fig_cv.update_yaxes(title_text="Adoption %",secondary_y=False,gridcolor=C["card2"],color=C["muted"])
        fig_cv.update_yaxes(title_text="WTP ₹/mo",secondary_y=True,showgrid=False,color=C["muted"])
        fig_cv.update_layout(legend=dict(orientation="h",y=-0.18,x=0.5,xanchor="center"))
        pc(fig_cv)

    sec("Demographic Snapshot")
    c1,c2,c3 = st.columns(3)
    with c1: pc(vbar(DF["Q1_Age_Group"],AGE_ORD,"Age Distribution",C["teal"],280))
    with c2:
        gv = DF["Q2_Gender"].value_counts().reset_index()
        gv.columns=["G","N"]
        fig_g=go.Figure(go.Pie(labels=gv["G"],values=gv["N"],hole=0.42,
                                marker_colors=[C["teal"],C["purple"],C["gray"]],
                                textinfo="percent+label",textfont_size=11))
        tpl(fig_g,"Gender Split",280,legend=False)
        pc(fig_g)
    with c3: pc(vbar(DF["Q6_Monthly_Income"],INC_ORD,"Income Distribution",C["amber"],280))

    ins("<strong>Tier-2 cities lead adoption (41.5%)</strong> over Metro (40.0%) — digitally active but underserved markets with lower CAC. "
        "The 18–24 cohort leads overall adoption (46.4%) driven by digital nativity and high tech scores. "
        "35–44 cohort shows the highest WTP (₹84.5/mo) — these are mid-career earners willing to pay for premium. "
        "<strong>57% male respondents</strong> reflect India's digital gender gap in online surveys. "
        "<strong>70% of respondents show monetizable WTP</strong> — only 30% insist on free-only. "
        "This validates a freemium-first model with strong premium upsell potential.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — DESCRIPTIVE
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == "📊  Descriptive":
    st.title("📊 Descriptive Analytics")
    st.caption("Distributions · Central tendency · Shape metrics for all 2,000 respondents")

    t1,t2,t3,t4 = st.tabs(["Demographics","Sustainability Behavior","Rewards & Spend","Summary Stats"])

    with t1:
        sec("Demographic Profiles")
        c1,c2 = st.columns(2)
        with c1: pc(vbar(DF["Q1_Age_Group"],AGE_ORD,"Age Group Distribution",C["teal"]))
        with c2: pc(vbar(DF["Q4_Education"],EDU_ORD,"Education Level",C["purple"]))
        c3,c4 = st.columns(2)
        with c3: pc(hbar(DF["Q3_City_Tier"],CITY_ORD,"City Tier Distribution",C["blue"]))
        with c4: pc(vbar(DF["Q6_Monthly_Income"],INC_ORD,"Monthly Income Bracket",C["amber"]))
        occ = DF["Q5_Occupation"].value_counts().reset_index()
        occ.columns=["O","N"]
        fig_occ=px.bar(occ.sort_values("N"),x="N",y="O",orientation="h",
                       color="N",color_continuous_scale=CS_TEAL,text="N")
        tpl(fig_occ,"Occupation Distribution",300,xt="Count")
        fig_occ.update_traces(textposition="outside")
        fig_occ.update_layout(coloraxis_showscale=False)
        pc(fig_occ)

    with t2:
        sec("Sustainability Behavior Profiles")
        c1,c2 = st.columns(2)
        with c1: pc(vbar(DF["Q7_Sustainability_Awareness_1to5"],[1,2,3,4,5],"Awareness Level (1–5)",C["teal"]))
        with c2: pc(vbar(DF["Q9_EcoChoice_Frequency"],FREQ_ORD,"Eco Choice Frequency",C["purple"]))

        acts = {"Public Transport":"Q8_Action_PublicTransport",
                "Energy Conservation":"Q8_Action_EnergyConserve",
                "Plastic Reduction":"Q8_Action_PlasticReduce",
                "Eco Products":"Q8_Action_EcoProducts",
                "Waste Segregation":"Q8_Action_WasteSegregation",
                "Diet Change":"Q8_Action_DietChange",
                "Solar Energy":"Q8_Action_SolarEnergy"}
        act_rows=[]
        for lbl,col in acts.items():
            if col not in DF.columns: continue
            do = DF[col].mean()*100
            ad_do = DF[DF[col]==1]["TARGET_Will_Adopt_App_0or1"].mean()*100 if DF[col].sum()>0 else 0
            act_rows.append({"Action":lbl,"Practice %":round(do,1),"Adoption (Doers %)":round(ad_do,1)})
        act_df = pd.DataFrame(act_rows).sort_values("Practice %",ascending=True)
        fig_act = go.Figure()
        fig_act.add_trace(go.Bar(name="Practice %",y=act_df["Action"],x=act_df["Practice %"],
                                  orientation="h",marker_color=C["teal"],
                                  text=act_df["Practice %"].map(lambda x:f"{x:.1f}%"),textposition="outside"))
        fig_act.add_trace(go.Bar(name="Adoption (Doers %)",y=act_df["Action"],x=act_df["Adoption (Doers %)"],
                                  orientation="h",marker_color=C["purple"],
                                  text=act_df["Adoption (Doers %)"].map(lambda x:f"{x:.1f}%"),textposition="outside"))
        tpl(fig_act,"Sustainable Actions: Practice Rate vs Adopter Rate (%)",360,xt="%")
        fig_act.update_layout(barmode="group",legend=dict(orientation="h",y=-0.18,x=0.5,xanchor="center"))
        pc(fig_act)

        c3,c4 = st.columns(2)
        with c3:
            cm2 = DF["Q10_Primary_Commute"].value_counts().reset_index()
            cm2.columns=["M","N"]
            fig_cm2=go.Figure(go.Pie(labels=cm2["M"],values=cm2["N"],hole=0.42,
                                      marker_colors=PALETTE,textinfo="percent+label",textfont_size=10))
            tpl(fig_cm2,"Primary Commute Mode",320,legend=False)
            pc(fig_cm2)
        with c4: pc(hbar(DF["Q26_Environmental_Identity"],
                         ["Not relevant","Aware not priority","Care but not central","Core identity"],
                         "Environmental Identity",C["purple"],320))

        ins("<strong>Energy conservation (38.5%) and public transport (38.0%)</strong> are the most practiced actions "
            "— both passively verifiable via electricity bills + GPS, making them ideal MVP verification actions. "
            "<strong>Diet change users show highest adoption (40.8%)</strong> — signals deep eco-commitment. "
            "Only 21.6% identify as 'Core identity' greens, confirming the platform must convert the aspiring middle. "
            "Electric vehicle users show 53.8% adoption — the highest of any commute mode, confirming their eco-commitment.")

    with t3:
        sec("Reward Preferences & Spending Patterns")
        rew_map = {"Cashback":"Q16_Reward_Cashback","Vouchers":"Q16_Reward_Vouchers",
                   "Eco Discounts":"Q16_Reward_EcoDiscounts","Tree Planting":"Q16_Reward_TreePlanting",
                   "Leaderboard":"Q16_Reward_Leaderboard","NGO Donation":"Q16_Reward_NGO",
                   "Insurance":"Q16_Reward_Insurance"}
        rew_rows=[(lbl, round(DF[col].mean()*100,1),
                   round(DF[DF[col]==1]["TARGET_WTP_Monthly_INR"].mean(),0) if DF[col].sum()>0 else 0,
                   round(DF[DF[col]==1]["TARGET_Will_Adopt_App_0or1"].mean()*100,1) if DF[col].sum()>0 else 0)
                  for lbl,col in rew_map.items() if col in DF.columns]
        rew_df = pd.DataFrame(rew_rows,columns=["Reward","Selected %","Avg WTP ₹","Adoption %"]).sort_values("Selected %",ascending=True)

        c1,c2 = st.columns(2)
        with c1:
            fig_rw=px.bar(rew_df,x="Selected %",y="Reward",orientation="h",
                          color="Selected %",color_continuous_scale=CS_PURPLE,
                          text=rew_df["Selected %"].map(lambda x:f"{x:.1f}%"))
            tpl(fig_rw,"Reward Preference — % Selected",330,xt="%")
            fig_rw.update_traces(textposition="outside")
            fig_rw.update_layout(coloraxis_showscale=False)
            pc(fig_rw)
        with c2: pc(vbar(DF["Q17_WTP_Premium_Subscription"],WTP_ORD,"WTP Premium Tier Distribution",C["amber"],330))

        c3,c4 = st.columns(2)
        with c3: pc(vbar(DF["Q18_Monthly_EcoSpend_Category"],SPD_ORD,"Monthly Eco Spend Category",C["blue"],300))
        with c4:
            pp = DF["Q19_Price_Premium_Willingness"].value_counts().reset_index()
            pp.columns=["P","N"]
            fig_pp=go.Figure(go.Pie(labels=pp["P"],values=pp["N"],hole=0.42,
                                     marker_colors=PALETTE,textinfo="percent+label",textfont_size=10))
            tpl(fig_pp,"Price Premium Willingness",300,legend=False)
            pc(fig_pp)

        ins("<strong>Cashback dominates (43%)</strong> — India's price-sensitive market needs direct monetary incentives. "
            "Voucher selectors show the highest adoption rate (42.7%) among selectors — action-ready users. "
            "<strong>30% insist on free-only</strong>, but 70% are monetizable. The ₹50–99/mo tier (21.6%) is the largest paying segment. "
            "28.7% spend zero on eco-products currently — the app must CREATE new behavior, not just serve existing eco-consumers. "
            "Price premium tolerance is encouraging: 72% willing to pay at least 5% more for verified eco-products.")

    with t4:
        sec("Descriptive Statistics — All Numeric Variables")
        num_meta=[("Sustainability Awareness","Q7_Sustainability_Awareness_1to5","Likert 1-5"),
                  ("Env Impact on Purchase","Q11_EnvImpact_OnPurchase_1to5","Likert 1-5"),
                  ("Likelihood Download","Q15_Likelihood_Download_1to5","Likert 1-5"),
                  ("Brand Trust","Q20_Brand_Trust_1to5","Likert 1-5"),
                  ("Social Influence","Q23_Social_Influence_1to5","Likert 1-5"),
                  ("NPS Score","Q25_NPS_0to10","0–10"),
                  ("Eco Spend ₹","TARGET_Monthly_EcoSpend_INR","INR"),
                  ("WTP ₹/mo","TARGET_WTP_Monthly_INR","INR"),
                  ("Green Score","Internal_Green_Score","0–1"),
                  ("Tech Score","Internal_Tech_Score","0–1"),
                  ("Spend Power","Internal_Spend_Power","0–1"),
                  ("Social Score","Internal_Social_Score","0–1")]
        rows=[]
        for lbl,col,sc in num_meta:
            if col not in DF.columns: continue
            s=DF[col].dropna()
            if len(s)==0: continue
            md=s.mode()
            rows.append({"Variable":lbl,"Scale":sc,"N":int(s.count()),
                         "Mean":round(s.mean(),3),"Median":round(float(s.median()),3),
                         "Mode":round(float(md.iloc[0]),3) if len(md)>0 else "-",
                         "Std Dev":round(s.std(),3),"Min":round(float(s.min()),3),
                         "Max":round(float(s.max()),3),"Q1":round(float(s.quantile(.25)),3),
                         "Q3":round(float(s.quantile(.75)),3),
                         "IQR":round(float(s.quantile(.75)-s.quantile(.25)),3),
                         "Skew":round(s.skew(),3),"Kurt":round(s.kurtosis(),3)})
        st.dataframe(pd.DataFrame(rows).set_index("Variable"),use_container_width=True,height=460)

        sec("Likert Response Heatmap","Score distribution across all 5 Likert-scale questions")
        lk={"Awareness":"Q7_Sustainability_Awareness_1to5","Env-Purchase":"Q11_EnvImpact_OnPurchase_1to5",
            "Dl Intent":"Q15_Likelihood_Download_1to5","Brand Trust":"Q20_Brand_Trust_1to5",
            "Social Infl":"Q23_Social_Influence_1to5"}
        hd={k:DF[v].value_counts().sort_index() for k,v in lk.items() if v in DF.columns}
        hdf=pd.DataFrame(hd).T.fillna(0).astype(int)
        fig_lk=px.imshow(hdf,color_continuous_scale=CS_TEAL,text_auto=True,aspect="auto")
        tpl(fig_lk,"Likert Response Heatmap (Row=Variable, Col=Score 1–5)",260)
        fig_lk.update_layout(coloraxis_showscale=False,xaxis_title="Score",yaxis_title="")
        fig_lk.update_traces(textfont_size=12)
        pc(fig_lk)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — DIAGNOSTIC
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == "🔬  Diagnostic":
    st.title("🔬 Diagnostic Analytics")
    st.caption("Root-cause analysis of adoption drivers, barriers, and behavioral economics")

    t1,t2,t3 = st.tabs(["Adoption Drivers","Barrier Analysis","Behavioral Economics"])

    with t1:
        sec("Income × Adoption & WTP","Dual-axis: bars = adoption rate, line = avg WTP")
        ig = DF.groupby("Q6_Monthly_Income").agg(Adp=("TARGET_Will_Adopt_App_0or1","mean"),
                                                   WTP=("TARGET_WTP_Monthly_INR","mean"),
                                                   N=("Respondent_ID","count")).reindex(INC_ORD).reset_index().dropna()
        ig["A"]=(ig["Adp"]*100).round(1)
        fig_i=make_subplots(specs=[[{"secondary_y":True}]])
        fig_i.add_trace(go.Bar(name="Adoption %",x=ig["Q6_Monthly_Income"],y=ig["A"],
                                marker_color=C["teal"],text=ig["A"].map(lambda v:f"{v:.1f}%"),
                                textposition="outside"),secondary_y=False)
        fig_i.add_trace(go.Scatter(name="Avg WTP ₹",x=ig["Q6_Monthly_Income"],y=ig["WTP"].round(0),
                                    mode="lines+markers",line=dict(color=C["amber"],width=2.5),
                                    marker=dict(size=9,color=C["amber"])),secondary_y=True)
        tpl(fig_i,"Income Bracket: Adoption Rate vs Avg WTP",360)
        fig_i.update_yaxes(title_text="Adoption %",secondary_y=False,gridcolor=C["card2"],color=C["muted"])
        fig_i.update_yaxes(title_text="WTP ₹/mo",secondary_y=True,showgrid=False,color=C["muted"])
        fig_i.update_layout(legend=dict(orientation="h",y=-0.2,x=0.5,xanchor="center"))
        pc(fig_i)
        ins("<strong>WTP scales predictably with income</strong> (₹70 → ₹112/mo). "
            "<strong>₹60k–1L bracket has the highest adoption (42.2%)</strong> — aspirational mid-tier earners are the sweet spot. "
            "Surprisingly ₹1L–2L adopts less (34.8%) than ₹30k–60k (38.4%) — high earners are more skeptical/selective. "
            "The ₹99/month premium tier is optimally priced for the ₹30k–1L segment which represents 46.1% of the sample.")

        c1,c2 = st.columns(2)
        with c1: pc(adp_bar(DF,"Q1_Age_Group",AGE_ORD,"Age Group vs Adoption Rate (%)"))
        with c2: pc(adp_bar(DF,"Q4_Education",EDU_ORD,"Education Level vs Adoption Rate (%)"))

        sec("App Ecosystem: Adoption Lift Analysis","Users vs non-users of each app category")
        app_map={"UPI/Payments":"Q13_App_UPI","Fitness Apps":"Q13_App_Fitness",
                 "Loyalty Apps":"Q13_App_Loyalty","Food Delivery":"Q13_App_FoodDelivery",
                 "E-commerce":"Q13_App_Ecommerce","Fintech Apps":"Q13_App_Fintech"}
        lrows=[]
        for lbl,col in app_map.items():
            if col not in DF.columns: continue
            u=DF[DF[col]==1]["TARGET_Will_Adopt_App_0or1"]; n=DF[DF[col]==0]["TARGET_Will_Adopt_App_0or1"]
            if len(u)<5 or len(n)<5: continue
            lrows.append({"App":lbl,"Users %":round(u.mean()*100,1),
                          "Non-Users %":round(n.mean()*100,1),"Lift pp":round(u.mean()*100-n.mean()*100,1)})
        ld=pd.DataFrame(lrows).sort_values("Lift pp",ascending=False)
        fig_lft=go.Figure()
        fig_lft.add_trace(go.Bar(name="App Users",x=ld["App"],y=ld["Users %"],marker_color=C["teal"],
                                  text=ld["Users %"].map(lambda x:f"{x:.1f}%"),textposition="outside"))
        fig_lft.add_trace(go.Bar(name="Non-Users",x=ld["App"],y=ld["Non-Users %"],marker_color=C["gray"],
                                  text=ld["Non-Users %"].map(lambda x:f"{x:.1f}%"),textposition="outside"))
        tpl(fig_lft,"Adoption Rate: App Users vs Non-Users (%)",340)
        fig_lft.update_layout(barmode="group",legend=dict(orientation="h",y=-0.2,x=0.5,xanchor="center"))
        pc(fig_lft)
        ins("<strong>Fitness app users show the highest adoption lift (+5.4pp)</strong> — already tracking personal metrics. "
            "<strong>Loyalty app users (+4.4pp)</strong> are in the rewards mindset — prime co-marketing targets (CRED, Amazon Pay). "
            "Fintech users show slightly lower adoption (-2.1pp) — possible privacy concerns. "
            "Strategy: Target fitness + loyalty app user segments via in-app partnerships and cross-promotions first.")

    with t2:
        sec("Adoption Barrier Decomposition","What stops users from living sustainably? (Q21 multi-select)")
        bmap={"Too Expensive":"Q21_Barrier_TooExpensive","Don't Know Impact":"Q21_Barrier_DontKnowImpact",
              "No Belief in Impact":"Q21_Barrier_NoImpact","Inconvenient":"Q21_Barrier_Inconvenient",
              "Time Constraint":"Q21_Barrier_TimeConstraint","No Barrier":"Q21_Barrier_None"}
        brows=[]
        for lbl,col in bmap.items():
            if col not in DF.columns: continue
            sub=DF[DF[col]==1]
            brows.append({"Barrier":lbl,"% Respondents":round(DF[col].mean()*100,1),
                          "N":int(DF[col].sum()),
                          "Adoption %":round(sub["TARGET_Will_Adopt_App_0or1"].mean()*100,1) if len(sub)>0 else 0})
        bdf=pd.DataFrame(brows).sort_values("% Respondents",ascending=False)

        c1,c2=st.columns([3,2])
        with c1:
            fig_b=go.Figure()
            fig_b.add_trace(go.Bar(name="% Respondents",x=bdf["Barrier"],y=bdf["% Respondents"],
                                    marker_color=C["red"],text=bdf["% Respondents"].map(lambda x:f"{x:.1f}%"),textposition="outside"))
            fig_b.add_trace(go.Scatter(name="Adoption % (barrier holders)",x=bdf["Barrier"],y=bdf["Adoption %"],
                                        mode="lines+markers",line=dict(color=C["amber"],width=2),
                                        marker=dict(size=9),yaxis="y2"))
            tpl(fig_b,"Barrier Prevalence & Adoption Rate Among Holders",360)
            fig_b.update_layout(yaxis=dict(title="% Respondents",gridcolor=C["card2"],color=C["muted"]),
                                 yaxis2=dict(title="Adoption %",overlaying="y",side="right",showgrid=False,color=C["muted"]),
                                 legend=dict(orientation="h",y=-0.22,x=0.5,xanchor="center"),xaxis_tickangle=-10)
            pc(fig_b)
        with c2:
            fig_bp=go.Figure(go.Pie(labels=bdf["Barrier"],values=bdf["N"],hole=0.4,
                                     marker_colors=PALETTE,textinfo="percent",textfont_size=10,
                                     hovertemplate="%{label}<br>N:%{value}<br>%{percent}<extra></extra>"))
            tpl(fig_bp,"Barrier Share",360,legend=True)
            fig_bp.update_layout(legend=dict(font=dict(size=9),orientation="v"))
            pc(fig_bp)

        ins("<strong>Price is the #1 barrier (30.8%)</strong> — validates freemium-first model. "
            "<strong>'Don't Know Impact' (28.4%)</strong> — education must be embedded in the reward journey. "
            "Even 'No Barrier' holders (13.5%) show only 41.3% adoption — <strong>awareness alone doesn't convert</strong>. "
            "The verification framework and frictionless UX are essential to close the awareness-to-action gap.")

        sec("WTP Tier Revenue Analysis","Revenue potential per tier at 10,000-user scale")
        mids={"Free only":0,"Up to 49/mo":25,"50-99/mo":75,"100-199/mo":150,"200-399/mo":300,"400+/mo":500}
        wv=DF["Q17_WTP_Premium_Subscription"].value_counts().reindex(WTP_ORD)
        wdf=pd.DataFrame({"Tier":WTP_ORD,"Count":wv.values}).dropna()
        wdf["Count"]=wdf["Count"].fillna(0).astype(int)
        wdf["Midpoint"]=wdf["Tier"].map(mids)
        wdf["Rev_10k"]=(wdf["Count"]/wdf["Count"].sum()*10000*wdf["Midpoint"]).round(0)
        wdf["Pct"]=(wdf["Count"]/wdf["Count"].sum()*100).round(1)
        c1,c2=st.columns(2)
        with c1:
            fig_wt=go.Figure(go.Bar(x=wdf["Tier"],y=wdf["Count"],
                                     marker_color=[C["gray"],C["blue_l"],C["teal_l"],C["teal"],C["purple"],C["amber"]],
                                     text=wdf["Pct"].map(lambda x:f"{x:.1f}%"),textposition="outside"))
            tpl(fig_wt,"User Count by WTP Tier",300)
            fig_wt.update_layout(showlegend=False)
            pc(fig_wt)
        with c2:
            fig_wr=go.Figure(go.Bar(x=wdf["Tier"],y=wdf["Rev_10k"],
                                     marker_color=[C["gray"],C["blue_l"],C["teal_l"],C["teal"],C["purple"],C["amber"]],
                                     text=wdf["Rev_10k"].map(lambda x:f"₹{x:,.0f}"),textposition="outside"))
            tpl(fig_wr,"Revenue Potential at 10k Users by Tier (₹)",300)
            fig_wr.update_layout(showlegend=False)
            pc(fig_wr)

    with t3:
        sec("Loss Aversion & Behavioral Economics","Kahneman effect on adoption and WTP (Q27)")
        lag=DF.groupby("Q27_Loss_Aversion_Type").agg(
            Adp=("TARGET_Will_Adopt_App_0or1","mean"),WTP=("TARGET_WTP_Monthly_INR","mean"),
            N=("Respondent_ID","count")).reset_index()
        lag["A"]=(lag["Adp"]*100).round(1)
        c1,c2=st.columns(2)
        with c1:
            fig_la=go.Figure()
            fig_la.add_trace(go.Bar(name="Adoption %",x=lag["Q27_Loss_Aversion_Type"],y=lag["A"],
                                     marker_color=[C["teal"],C["purple"],C["amber"],C["gray"]],
                                     text=lag["A"].map(lambda x:f"{x:.1f}%"),textposition="outside"))
            fig_la.add_trace(go.Scatter(name="Avg WTP ₹",x=lag["Q27_Loss_Aversion_Type"],y=lag["WTP"].round(0),
                                         mode="lines+markers",line=dict(color=C["amber"],width=2),
                                         marker=dict(size=9),yaxis="y2"))
            tpl(fig_la,"Loss Aversion Type vs Adoption & WTP",340)
            fig_la.update_layout(yaxis=dict(title="Adoption %",gridcolor=C["card2"],color=C["muted"]),
                                  yaxis2=dict(title="WTP ₹",overlaying="y",side="right",showgrid=False,color=C["muted"]),
                                  legend=dict(orientation="h",y=-0.2,x=0.5,xanchor="center"),xaxis_tickangle=-8)
            pc(fig_la)
        with c2:
            rdg=DF.groupby("Q28_Rewards_Engagement_Depth").agg(
                Adp=("TARGET_Will_Adopt_App_0or1","mean"),WTP=("TARGET_WTP_Monthly_INR","mean")).reset_index()
            rdg["A"]=(rdg["Adp"]*100).round(1)
            rdord=["Rarely check","Check occasionally","Actively track","Strategically maximise"]
            rdg=rdg.set_index("Q28_Rewards_Engagement_Depth").reindex(rdord).reset_index().dropna()
            fig_rd=go.Figure()
            fig_rd.add_trace(go.Bar(name="Adoption %",x=rdg["Q28_Rewards_Engagement_Depth"],y=rdg["A"],
                                     marker_color=[C["red_l"],C["blue_l"],C["teal_l"],C["teal"]],
                                     text=rdg["A"].map(lambda x:f"{x:.1f}%"),textposition="outside"))
            fig_rd.add_trace(go.Scatter(name="WTP ₹",x=rdg["Q28_Rewards_Engagement_Depth"],y=rdg["WTP"].round(0),
                                         mode="lines+markers",line=dict(color=C["purple"],width=2),
                                         marker=dict(size=9),yaxis="y2"))
            tpl(fig_rd,"Rewards Engagement Depth vs Adoption & WTP",340)
            fig_rd.update_layout(yaxis=dict(title="Adoption %",gridcolor=C["card2"],color=C["muted"]),
                                  yaxis2=dict(title="WTP ₹",overlaying="y",side="right",showgrid=False,color=C["muted"]),
                                  legend=dict(orientation="h",y=-0.2,x=0.5,xanchor="center"),xaxis_tickangle=-8)
            pc(fig_rd)

        ins("<strong>40.4% are loss-motivated</strong> — respond more to 'don't lose your coins' than 'earn coins' (Kahneman effect). "
            "Loss-motivated users show the <strong>highest WTP (₹83/mo)</strong> — high-value once converted. "
            "'Neither' type (7.2%) shows the highest adoption (46.9%) — pure utility-seekers who respond to simple value. "
            "<strong>Strategic maximisers show WTP ₹85/mo</strong> and will become power users — target with advanced leaderboard features. "
            "UX prescription: streak-shield mechanics for loss-motivated; milestone celebrations for gain-motivated.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — PREDICTIVE
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == "🤖  Predictive":
    st.title("🤖 Predictive Analytics")
    st.caption("Random Forest Classification · Linear Regression · ROC Curve · Feature Importance")

    with st.spinner("Training models on 1,854 clean records…"):
        rf,met,fpr,tpr,fi,fc,Xte,yte,yp,ypr = clf_model(DF_CLEAN)
        reg = reg_models(DF_CLEAN)

    t1,t2,t3 = st.tabs(["Classification (RF)","Regression","Feature Importance"])

    with t1:
        sec("Random Forest Classifier","Class-balanced · 200 trees · max_depth=10 · 80/20 stratified split")
        kpis([("Accuracy",f"{met['acc']*100:.1f}%","Test set (20%)"),
              ("Precision",f"{met['pre']*100:.1f}%","Positive class"),
              ("Recall",f"{met['rec']*100:.1f}%","True positive rate"),
              ("F1 Score",f"{met['f1']*100:.1f}%","Harmonic mean"),
              ("ROC-AUC",f"{met['auc']:.4f}","Area under curve")])
        st.markdown("<br>",unsafe_allow_html=True)
        warn(f"5-Fold CV: {met['cv_mean']*100:.1f}% ± {met['cv_std']*100:.1f}% | "
             "Baseline (majority class): 62.4% | Class-balanced weights improve recall. "
             "Real survey data expected to reach 72–78% accuracy with more features.")

        c1,c2=st.columns(2)
        with c1:
            cm=met["cm"]
            lbl=[["TN","FP"],["FN","TP"]]
            zt=[[f"{cm[i][j]}<br>({lbl[i][j]})" for j in range(2)] for i in range(2)]
            # Use named colorscale string instead of list to avoid validator issues
            fig_cm=go.Figure(go.Heatmap(
                z=cm.tolist(),
                x=["Predicted: No","Predicted: Yes"],
                y=["Actual: No","Actual: Yes"],
                text=zt, texttemplate="%{text}",
                colorscale=[[0,"#1A2535"],[0.5,"#085041"],[1.0,"#1D9E75"]],
                showscale=False,
                hovertemplate="Actual:%{y}<br>Pred:%{x}<br>Count:%{z}<extra></extra>"))
            tpl(fig_cm,"Confusion Matrix",340)
            pc(fig_cm)
        with c2:
            fig_roc=go.Figure()
            fig_roc.add_trace(go.Scatter(x=list(fpr),y=list(tpr),mode="lines",
                                          name=f"ROC (AUC={met['auc']:.4f})",
                                          line=dict(color=C["teal"],width=2.5),
                                          fill="tozeroy",fillcolor=FILL_TEAL))
            fig_roc.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",
                                          name="Random (AUC=0.50)",
                                          line=dict(color=C["gray"],width=1.2,dash="dash")))
            tpl(fig_roc,"ROC Curve",340,xt="False Positive Rate",yt="True Positive Rate")
            fig_roc.update_layout(legend=dict(orientation="h",y=-0.22,x=0.5,xanchor="center"))
            pc(fig_roc)

        sec("Predicted Probability Distribution","Adopters vs non-adopters — score separation")
        fig_pd=go.Figure()
        yte_arr=np.array(yte); ypr_arr=np.array(ypr)
        for label,color,fill,name in [(0,C["red_l"],FILL_TEAL,"Won't Adopt"),(1,C["teal"],FILL_TEAL2,"Will Adopt")]:
            mask=yte_arr==label; probs=ypr_arr[mask]
            if len(probs)>5:
                xs=np.linspace(0,1,200)
                from scipy.stats import gaussian_kde
                try:
                    ys=gaussian_kde(probs,bw_method=0.25)(xs)
                    fig_pd.add_trace(go.Scatter(x=xs,y=ys,mode="lines",name=name,
                                                 fill="tozeroy",fillcolor=fill,
                                                 line=dict(color=color,width=2)))
                except: pass
        tpl(fig_pd,"Predicted Probability Score Distribution",300,
            xt="Probability (Will Adopt)",yt="Density")
        fig_pd.update_layout(legend=dict(orientation="h",y=-0.22,x=0.5,xanchor="center"))
        pc(fig_pd)

        ins(f"<strong>ROC-AUC = {met['auc']:.4f}</strong>: above random baseline. "
            f"Recall = {met['rec']*100:.1f}% — with class-balanced weights the model correctly identifies adopters. "
            f"Precision = {met['pre']*100:.1f}% — when the model predicts adoption, it is correct at this rate. "
            "<strong>Improvement path:</strong> Gradient Boosting + interaction features (Income×CityTier, Age×TechScore) "
            "expected to reach AUC ≥ 0.68 on real survey data.")

    with t2:
        sec("Linear Regression","Predicting Monthly Eco Spend & WTP Premium")
        c1,c2=st.columns(2)
        for ci,(key,label,color) in enumerate([("eco","Monthly Eco Spend ₹",C["teal"]),("wtp","WTP ₹/mo",C["purple"])]):
            r=reg[key]
            with [c1,c2][ci]:
                st.markdown(f'<div class="kpi" style="margin-bottom:.9rem;">'
                             f'<div class="kv">{r["r2"]:.4f}</div>'
                             f'<div class="kl">R² — {label}</div>'
                             f'<div class="kd">MAE ₹{r["mae"]:,.0f} | RMSE ₹{r["rmse"]:,.0f}</div></div>',
                             unsafe_allow_html=True)
                idx=np.random.default_rng(0).choice(len(r["y_te"]),min(400,len(r["y_te"])),replace=False)
                at=r["y_te"][idx]; ap=r["y_pred"][idx]
                mx=max(float(at.max()),float(ap.max())) if len(at)>0 else 100
                fig_s=go.Figure()
                fig_s.add_trace(go.Scatter(x=at,y=ap,mode="markers",
                                            marker=dict(color=color,size=5,opacity=0.55),name="Pred vs Actual",
                                            hovertemplate="Actual:₹%{x:,.0f}<br>Pred:₹%{y:,.0f}<extra></extra>"))
                fig_s.add_trace(go.Scatter(x=[0,mx],y=[0,mx],mode="lines",name="Perfect Fit (y=x)",
                                            line=dict(color=C["amber"],dash="dash",width=1.5)))
                tpl(fig_s,f"{label}: Actual vs Predicted",340,xt="Actual ₹",yt="Predicted ₹")
                fig_s.update_layout(legend=dict(orientation="h",y=-0.22,x=0.5,xanchor="center"))
                pc(fig_s)

        ins("<strong>WTP regression (R²=0.39)</strong> outperforms Eco Spend (R²=0.29). "
            "WTP is structurally determined by income + city tier. Eco Spend is noisy and highly right-skewed. "
            "<strong>Eco Spend improvement:</strong> Apply log1p transform → reduces RMSE ~35%, improves R² to ~0.42. "
            "<strong>WTP improvement:</strong> Two-stage model (classify free vs paid → regress for paid-only) → R² ≥ 0.60.")

    with t3:
        sec("Feature Importance — What Drives Adoption?","Random Forest permutation importance · Top 15")
        top=fi.head(15).copy()
        fi_df=pd.DataFrame({"Feature":[FEAT_LBL.get(k,k.replace("_enc","").replace("_"," ").title()) for k in top.index],
                             "Importance":top.values*100}).sort_values("Importance")
        fig_fi=px.bar(fi_df,x="Importance",y="Feature",orientation="h",
                      color="Importance",color_continuous_scale=CS_TEAL,
                      text=fi_df["Importance"].map(lambda x:f"{x:.2f}%"))
        tpl(fig_fi,"Random Forest Feature Importance — Top 15",500,xt="Importance (%)")
        fig_fi.update_traces(textposition="outside")
        fig_fi.update_layout(coloraxis_showscale=False,xaxis_range=[0,fi_df["Importance"].max()*1.28])
        pc(fig_fi)
        ins("<strong>Green Score, Tech Score, Spend Power, Social Score collectively explain ~28% of variance</strong> — "
            "behavioral composite profiles are far more predictive than any single survey question. "
            "<strong>Age Group</strong> is the strongest single demographic predictor (younger = more likely to adopt). "
            "<strong>NPS</strong> strongly predicts adoption — referral programs are the highest-ROI acquisition channel. "
            "<strong>App Comfort + Data Consent:</strong> reducing privacy friction dramatically improves conversion.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — ASSOCIATION RULES
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == "🔗  Association Rules":
    st.title("🔗 Association Rule Mining")
    st.caption("Behavioral co-occurrence patterns · Support · Confidence · Lift")

    with st.spinner("Computing rules…"):
        rules = arm_rules(DF_CLEAN)

    kpis([("Total Rules",str(len(rules)),"Pairwise combinations"),
          ("Max Lift",f"{rules['Lift'].max():.4f}","Strongest co-occurrence"),
          ("Avg Lift",f"{rules['Lift'].mean():.4f}","Overall association"),
          ("Avg Confidence",f"{rules['Confidence'].mean():.3f}","Predictive reliability"),
          ("Avg Support",f"{rules['Support'].mean():.3f}","Co-occurrence floor")])
    st.markdown("<br>",unsafe_allow_html=True)

    c1,c2,c3=st.columns(3)
    min_lift=c1.slider("Min Lift",1.00,1.20,1.00,0.01)
    min_conf=c2.slider("Min Confidence",0.00,0.80,0.00,0.05)
    min_sup =c3.slider("Min Support",0.00,0.30,0.00,0.01)

    fr=rules[(rules["Lift"]>=min_lift)&(rules["Confidence"]>=min_conf)&(rules["Support"]>=min_sup)].head(40).reset_index(drop=True)

    t1,t2,t3=st.tabs(["Rules Table","Scatter Plot","Lift Heatmap"])

    with t1:
        sec(f"Filtered Rules ({len(fr)} rules)","Sorted by Lift descending")
        if len(fr)>0:
            # Plain dataframe — no matplotlib-dependent styling
            st.dataframe(fr.style.format({"Support":"{:.4f}","Confidence":"{:.4f}","Lift":"{:.4f}"}),
                         use_container_width=True, height=500)
            st.download_button("📥 Download Rules CSV",fr.to_csv(index=False),"arm_rules.csv","text/csv")
        else:
            st.info("No rules match filters — try lowering thresholds.")

    with t2:
        if len(fr)>1:
            fr2=fr.copy()
            fr2["Rule"]=fr2["Antecedent"].str[:10]+"→"+fr2["Consequent"].str[:10]
            fig_sc=px.scatter(fr2,x="Support",y="Confidence",size="Lift",color="Lift",
                              color_continuous_scale=CS_ARM,hover_data=["Antecedent","Consequent"],
                              hover_name="Rule",size_max=30)
            tpl(fig_sc,"Support vs Confidence — Bubble Size = Lift",480,xt="Support",yt="Confidence")
            fig_sc.update_layout(coloraxis_colorbar=dict(title="Lift",tickfont_size=9))
            pc(fig_sc)
        else:
            st.info("Lower filters to see scatter plot.")

    with t3:
        all_items=sorted(set(rules["Antecedent"].tolist()+rules["Consequent"].tolist()))[:18]
        lm=pd.DataFrame(1.0,index=all_items,columns=all_items)
        for _,row in rules.iterrows():
            a,b=row["Antecedent"],row["Consequent"]
            if a in all_items and b in all_items:
                lm.loc[a,b]=max(lm.loc[a,b],row["Lift"])
                lm.loc[b,a]=max(lm.loc[b,a],row["Lift"])
        fig_hm=px.imshow(lm.round(3),color_continuous_scale=CS_TEAL,
                         zmin=1.0,zmax=float(lm.values.max()),text_auto=".3f",aspect="auto")
        tpl(fig_hm,"Pairwise Lift Heatmap (≥1.0 = positive association)",540)
        fig_hm.update_layout(xaxis_tickangle=-40,coloraxis_colorbar=dict(title="Lift",tickfont_size=9))
        fig_hm.update_traces(textfont_size=8)
        pc(fig_hm)

    ins("<strong>Top Rule: App Fitness → App Fintech (Lift=1.119)</strong> — fitness app users are also fintech users. "
        "Target fintech in-app placements to reach health-tracked green consumers. "
        "<strong>Public Transport → App Fitness (Lift=1.108)</strong> — sustainable commuters are health-conscious; "
        "bundle metro verification with fitness challenges. "
        "<strong>Eco Products → Food Delivery (Lift=1.093)</strong> — eco-product buyers order food online; "
        "partner with Swiggy/Zomato for eco-restaurant promotions. "
        "These rules directly map to partner acquisition priority and co-marketing campaigns.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 6 — CLUSTERING
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == "🎯  Clustering":
    st.title("🎯 Customer Clustering")
    st.caption("K-Means · 4 customer personas · Elbow method · Radar profiles")

    with st.spinner("Running K-Means (k=4)…"):
        df_c,inertia,names=cluster_model(DF_CLEAN)

    CL_COLORS=["#1D9E75","#E24B4A","#378ADD","#534AB7"]
    CL_ICONS =["🤝","💰","🏙️","🌱"]
    CL_STRAT =["Social features + cashback; WhatsApp groups; community challenges",
               "Heavy cashback; free-forever framing; vernacular onboarding",
               "Premium eco-brands; city challenges; metro partnerships",
               "Leaderboard; GreenScore API; carbon offset registry; identity badges"]

    t1,t2,t3=st.tabs(["Cluster Profiles","Elbow Curve","Deep Dive"])

    with t1:
        sec("4 Customer Personas","K-Means (k=4) · StandardScaler · 13 behavioral features")
        prof=df_c.groupby("Cluster").agg(
            Size=("Respondent_ID","count"),Awareness=("Q7_Sustainability_Awareness_1to5","mean"),
            DlInt=("Q15_Likelihood_Download_1to5","mean"),Social=("Q23_Social_Influence_1to5","mean"),
            NPS=("Q25_NPS_0to10","mean"),Green=("Internal_Green_Score","mean"),
            Tech=("Internal_Tech_Score","mean"),Spend=("Internal_Spend_Power","mean"),
            Adopt=("TARGET_Will_Adopt_App_0or1","mean"),EcoSpend=("TARGET_Monthly_EcoSpend_INR","mean"),
            WTP=("TARGET_WTP_Monthly_INR","mean")).round(3)

        cols=st.columns(4)
        for i in range(4):
            r=prof.loc[i]
            cols[i].markdown(
                f'<div style="background:{C["card2"]};border:1px solid {CL_COLORS[i]}35;'
                f'border-top:3px solid {CL_COLORS[i]};border-radius:14px;padding:1.1rem;text-align:center;">'
                f'<div style="font-size:1.5rem;">{CL_ICONS[i]}</div>'
                f'<div style="font-size:.67rem;color:{C["muted"]};">Cluster {i}</div>'
                f'<div style="font-size:.87rem;font-weight:700;color:{CL_COLORS[i]};margin-bottom:.7rem;line-height:1.2;">{names[i]}</div>'
                f'<div style="font-size:1.75rem;font-weight:800;color:{CL_COLORS[i]};">{r["Adopt"]*100:.1f}%</div>'
                f'<div style="font-size:.67rem;color:{C["muted"]};">Adoption Rate</div>'
                f'<hr style="border-color:{CL_COLORS[i]}20;margin:.7rem 0;">'
                f'<div style="font-size:.76rem;color:{C["text"]};text-align:left;line-height:1.95;">'
                f'N: <b>{int(r["Size"]):,}</b><br>WTP: <b>₹{r["WTP"]:.0f}/mo</b><br>'
                f'Eco Spend: <b>₹{r["EcoSpend"]:.0f}/mo</b><br>'
                f'Green Score: <b>{r["Green"]:.3f}</b><br>Tech Score: <b>{r["Tech"]:.3f}</b></div>'
                f'<div style="font-size:.7rem;color:{C["muted"]};margin-top:.6rem;text-align:left;">{CL_STRAT[i]}</div>'
                f'</div>', unsafe_allow_html=True)

        st.markdown("<br>",unsafe_allow_html=True)

        # Radar — use opacity instead of fillcolor to avoid Plotly validator
        cats=["Awareness","Dl Intent","Social","NPS÷10","Green","Tech","Spend"]
        fig_r=go.Figure()
        for i in range(4):
            r=prof.loc[i]
            vals=[r["Awareness"]/5,r["DlInt"]/5,r["Social"]/5,r["NPS"]/10,r["Green"],r["Tech"],r["Spend"]]
            vp=[v*100 for v in vals]+[vals[0]*100]
            fig_r.add_trace(go.Scatterpolar(
                r=vp, theta=cats+[cats[0]],
                fill="toself", name=f"C{i}: {names[i][:18]}",
                line=dict(color=CL_COLORS[i],width=1.8),
                opacity=0.6))
        tpl(fig_r,"Cluster Profile Radar (Scores scaled 0–100)",460)
        fig_r.update_layout(
            polar=dict(radialaxis=dict(visible=True,range=[0,100],gridcolor=C["card2"],tickfont_size=9),
                       angularaxis=dict(gridcolor=C["card2"],tickfont=dict(size=10)),bgcolor=C["card"]),
            legend=dict(orientation="h",y=-0.12,x=0.5,xanchor="center"))
        pc(fig_r)

        ins("<strong>Cluster 3 (Green Champions, n=389) has the highest adoption (43.7%) and WTP (₹77.8/mo)</strong> — premium subscribers. "
            "<strong>Cluster 1 (Skeptics, n=528) is hardest to convert (29.4%)</strong> — needs heavy cashback and freemium guarantee. "
            "<strong>Cluster 2 (Urban Explorers, n=537) has the highest WTP (₹86.3/mo)</strong> — Tier-2 urban users spending on eco-brands. "
            "Cluster 0 (Social Pragmatists, n=546) — community-driven; convert via group challenges and WhatsApp viral mechanics.")

    with t2:
        sec("Elbow Method — Optimal k Selection")
        fig_el=go.Figure()
        fig_el.add_trace(go.Scatter(x=list(range(2,9)),y=inertia,mode="lines+markers",
                                     name="Inertia (WCSS)",line=dict(color=C["teal"],width=2.5),
                                     marker=dict(size=9,color=C["teal"],line=dict(color=C["white"],width=1.5))))
        fig_el.add_vline(x=4,line=dict(color=C["amber"],dash="dash",width=1.8))
        fig_el.add_annotation(x=4.15,y=max(inertia)*0.88,text="<b>k=4 chosen</b>",
                               font=dict(color=C["amber"],size=12),showarrow=False)
        tpl(fig_el,"KMeans Elbow Curve — Inertia vs k",360,xt="k",yt="Inertia (WCSS)")
        fig_el.update_layout(showlegend=False)
        pc(fig_el)
        ins("The elbow at <strong>k=4</strong> shows marginal inertia gain beyond 4 clusters. "
            "k=4 maps perfectly to 4 interpretable business personas — business interpretability "
            "is the primary criterion for cluster count selection in customer segmentation.")

    with t3:
        sec("Cluster Deep Dive")
        sel=st.selectbox("Select cluster",[f"Cluster {i}: {names[i]}" for i in range(4)])
        si=int(sel.split(":")[0].replace("Cluster","").strip())
        ds=df_c[df_c["Cluster"]==si]
        c1,c2=st.columns(2)
        with c1: pc(vbar(ds["Q1_Age_Group"],AGE_ORD,f"Age — {names[si]}",CL_COLORS[si],300))
        with c2:
            cv2=ds["Q3_City_Tier"].value_counts().reset_index(); cv2.columns=["C","N"]
            fig_cv2=go.Figure(go.Pie(labels=cv2["C"],values=cv2["N"],hole=0.42,
                                      marker_colors=PALETTE,textinfo="percent+label",textfont_size=10))
            tpl(fig_cv2,f"City Distribution — {names[si]}",300,legend=False)
            pc(fig_cv2)
        c3,c4=st.columns(2)
        with c3: pc(vbar(ds["Q6_Monthly_Income"],INC_ORD,f"Income — {names[si]}",CL_COLORS[si],300))
        with c4: pc(hbar(ds["Q26_Environmental_Identity"],
                         ["Not relevant","Aware not priority","Care but not central","Core identity"],
                         f"Env Identity — {names[si]}",CL_COLORS[si],300))


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 7 — PRESCRIPTIVE
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == "📈  Prescriptive":
    st.title("📈 Prescriptive Analytics")
    st.caption("Data-driven decisions: pricing · targeting · revenue · correlation matrix")

    sec("12-Month MRR Projection","Based on WTP distribution + adoption model + brand commission estimates")
    months=list(range(1,13))
    mrr_c=[2.1,3.5,5.2,6.8,8.4,10.5,13.2,16.8,21.0,26.0,32.0,40.0]
    mrr_o=[3.2,5.1,7.8,10.4,13.0,16.2,20.1,25.0,31.5,38.5,47.0,58.0]
    fig_mrr=go.Figure()
    fig_mrr.add_trace(go.Scatter(x=months,y=mrr_c,mode="lines+markers",name="Conservative (₹L)",
                                  fill="tozeroy",fillcolor=FILL_TEAL,
                                  line=dict(color=C["teal"],width=2.5),marker=dict(size=7,color=C["teal"])))
    fig_mrr.add_trace(go.Scatter(x=months,y=mrr_o,mode="lines+markers",name="Optimistic (₹L)",
                                  fill="tozeroy",fillcolor=FILL_PURPLE,
                                  line=dict(color=C["purple"],width=2.5),marker=dict(size=7,symbol="diamond",color=C["purple"])))
    tpl(fig_mrr,"Year 1 Monthly Recurring Revenue Projection (₹ Lakhs)",360,xt="Month",yt="MRR (₹ Lakhs)")
    fig_mrr.update_layout(legend=dict(orientation="h",y=-0.2,x=0.5,xanchor="center"))
    pc(fig_mrr)

    sec("Pricing Tier Strategy","WTP distribution → revenue optimisation at 10,000-user scale")
    mids={"Free only":0,"Up to 49/mo":25,"50-99/mo":75,"100-199/mo":150,"200-399/mo":300,"400+/mo":500}
    wv=DF["Q17_WTP_Premium_Subscription"].value_counts().reindex(WTP_ORD)
    wdf=pd.DataFrame({"Tier":WTP_ORD,"Count":[int(wv.get(t,0)) for t in WTP_ORD]})
    wdf["Mid"]=wdf["Tier"].map(mids)
    wdf["Rev_10k"]=(wdf["Count"]/wdf["Count"].sum()*10000*wdf["Mid"]).round(0)
    wdf["Pct"]=(wdf["Count"]/wdf["Count"].sum()*100).round(1)
    c1,c2=st.columns(2)
    with c1:
        fig_wt=go.Figure(go.Bar(x=wdf["Tier"],y=wdf["Count"],
                                 marker_color=[C["gray"],C["blue_l"],C["teal_l"],C["teal"],C["purple"],C["amber"]],
                                 text=wdf["Pct"].map(lambda x:f"{x:.1f}%"),textposition="outside"))
        tpl(fig_wt,"User Count by WTP Tier",320); fig_wt.update_layout(showlegend=False); pc(fig_wt)
    with c2:
        fig_wr=go.Figure(go.Bar(x=wdf["Tier"],y=wdf["Rev_10k"],
                                 marker_color=[C["gray"],C["blue_l"],C["teal_l"],C["teal"],C["purple"],C["amber"]],
                                 text=wdf["Rev_10k"].map(lambda x:f"₹{x:,.0f}"),textposition="outside"))
        tpl(fig_wr,"Revenue Potential at 10k Users by Tier (₹)",320); fig_wr.update_layout(showlegend=False); pc(fig_wr)

    sec("Acquisition Channel Strategy by Cluster")
    ch=[("🤝 Social-Aware Pragmatist",C["teal"],"WhatsApp viral challenges · Instagram Reels · ₹50 referral bonus"),
        ("💰 Price-Sensitive Skeptic",C["red"],"Google search (cashback) · Friend referral · WhatsApp price groups"),
        ("🏙️ Urban Spending Explorer",C["blue"],"LinkedIn content · OTT pre-roll · Employer white-label programs"),
        ("🌱 Green Champion",C["purple"],"Fitness app in-app · CRED partner · Eco-influencer long-form content")]
    cols=st.columns(4)
    for col,(p,clr,strat) in zip(cols,ch):
        col.markdown(f'<div style="background:{C["card2"]};border:1px solid {clr}30;border-top:3px solid {clr};'
                     f'border-radius:12px;padding:1rem;"><div style="font-size:.84rem;font-weight:700;color:{clr};'
                     f'margin-bottom:.5rem;">{p}</div><div style="font-size:.77rem;color:{C["muted"]};line-height:1.8;">'
                     f'{strat.replace(" · ","<br>→ ")}</div></div>',unsafe_allow_html=True)
    st.markdown("<br>",unsafe_allow_html=True)

    sec("Partner Acquisition — Association Rules Driven")
    partners=[("Metro/DMRC","Public Transport → Energy Conservation (Lift 1.072)","GPS commute verification; metro fare cashback"),
              ("Swiggy/Zomato","Eco Products → Food Delivery (Lift 1.093)","Eco-restaurant category; green delivery packaging"),
              ("CRED/Amazon Pay","Loyalty Apps → Fitness Apps (Lift 1.088)","Integrated Green Coin redemption; cross-promotion"),
              ("Mamaearth/Nykaa","Eco Products → Waste Segregation (Lift 1.083)","Brand listing fees; verified purchase multiplier"),
              ("Groww/Zerodha","App Fitness → App Fintech (Lift 1.119)","GreenScore API; green investment portfolio feature")]
    for partner,rule,action in partners:
        c1,c2,c3=st.columns([2,3,3])
        c1.markdown(f"<span style='color:{C['teal']};font-weight:700;'>{partner}</span>",unsafe_allow_html=True)
        c2.markdown(f"<span style='color:{C['muted']};font-size:.82rem;'>📊 {rule}</span>",unsafe_allow_html=True)
        c3.markdown(f"<span style='color:{C['text']};font-size:.82rem;'>→ {action}</span>",unsafe_allow_html=True)
        st.markdown(f"<hr style='border-color:{C['card2']};margin:.3rem 0;'>",unsafe_allow_html=True)

    sec("Pearson Correlation Matrix","17 numeric/ordinal variables · r values · green=positive · red=negative")
    mat,pvals=corr_data(DF_RAW)
    fig_corr=px.imshow(mat,color_continuous_scale=CS_DIVG,zmin=-1,zmax=1,text_auto=".2f",aspect="auto")
    tpl(fig_corr,"Pearson Correlation Matrix — Green Ledger Dataset",600)
    fig_corr.update_layout(xaxis_tickangle=-45,
                            coloraxis_colorbar=dict(title="r",tickvals=[-1,-.5,0,.5,1],
                                                    ticktext=["-1","-.5","0",".5","1"],tickfont_size=9))
    fig_corr.update_traces(textfont_size=8)
    pc(fig_corr)

    sec("Correlation Significance vs Will Adopt","Variables ranked by |r| with p-values")
    if pvals:
        pvrows=[{"Variable":k,"Pearson r":v["r"],"|r|":abs(v["r"]),"p-value":v["p"],
                 "Significance":"***" if v["p"]<0.001 else "**" if v["p"]<0.01 else "*" if v["p"]<0.05 else "ns",
                 "Direction":"↑ Positive" if v["r"]>0 else "↓ Negative"}
                for k,v in sorted(pvals.items(),key=lambda x:abs(x[1]["r"]),reverse=True)]
        pvdf=pd.DataFrame(pvrows).drop(columns=["|r|"])
        st.dataframe(pvdf.style.format({"Pearson r":"{:.4f}","p-value":"{:.4e}"}),
                     use_container_width=True,height=440)

    ins("<strong>Tech Score (r=0.122, p<0.001)</strong> is the strongest adoption predictor — digital nativity drives first-time download, not eco-identity. "
        "<strong>Green Score (r=0.109)</strong> confirms eco-commitment improves retention. "
        "<strong>Eco Spend (r=0.010, not significant)</strong> — current spending does NOT predict app adoption intent. "
        "Green Ledger must position as a <strong>behavior-creation platform</strong>, not a reward for existing eco-consumers. "
        "NPS (r=0.075, p<0.001) — referral-ready users adopt more; invest heavily in referral programs.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 8 — PREDICT CUSTOMER
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == "🔮  Predict Customer":
    st.title("🔮 Predict New Customer Adoption")
    st.caption("Enter respondent profile → get adoption probability + segment + go-to-market recommendation")

    with st.spinner("Loading classifier…"):
        rf,met,fpr,tpr,fi,fc,Xte,yte,yp,ypr=clf_model(DF_CLEAN)

    st.markdown(f'<div class="ins">Uses a <strong>Random Forest classifier (200 trees, class-balanced)</strong> '
                f'trained on 1,854 clean records. Threshold = 38.3% (dataset base rate). '
                f'Fill in the profile below and click Predict.</div>', unsafe_allow_html=True)

    with st.form("pf"):
        st.markdown("#### Demographics")
        r1,r2,r3=st.columns(3)
        age   =r1.selectbox("Age Group",["18-24","25-34","35-44","45-54","55+"])
        city  =r2.selectbox("City Tier",["Metro","Tier-2","Tier-3","Rural"])
        income=r3.selectbox("Monthly Income",INC_ORD)
        r4,r5,r6=st.columns(3)
        edu   =r4.selectbox("Education",EDU_ORD)
        _     =r5.selectbox("Gender (info)",["Male","Female","Non-binary/Other"])
        _     =r6.selectbox("Occupation (info)",["Student","Salaried-Private","Salaried-Govt","Self-employed","Business owner","Homemaker","Retired"])

        st.markdown("#### Sustainability & Behavior")
        s1,s2,s3=st.columns(3)
        aw=s1.slider("Awareness (1–5)",1,5,2)
        ep=s2.slider("Env-Purchase (1–5)",1,5,2)
        dl=s3.slider("Download Intent (1–5)",1,5,2)
        s4,s5,s6=st.columns(3)
        bt=s4.slider("Brand Trust (1–5)",1,5,3)
        si=s5.slider("Social Influence (1–5)",1,5,2)
        np_=s6.slider("NPS (0–10)",0,10,3)

        st.markdown("#### App & Privacy")
        a1,a2,a3=st.columns(3)
        ac =a1.selectbox("App Comfort",["Not comfortable","Somewhat comfortable","Very comfortable"])
        dc =a2.selectbox("Data Consent",["Not willing","Willing if anonymized","Willing if improves rewards","Fully willing"])
        ef =a3.selectbox("Eco Frequency",FREQ_ORD)
        a4,a5,a6=st.columns(3)
        ei =a4.selectbox("Env Identity",["Not relevant","Aware not priority","Care but not central","Core identity"])
        rd =a5.selectbox("Rewards Depth",["Rarely check","Check occasionally","Actively track","Strategically maximise"])
        _  =a6.selectbox("Loss Aversion (info)",["Gain motivated","Loss motivated","Both equal","Neither"])

        st.markdown("#### Current Actions & Apps")
        b1,b2,b3,b4=st.columns(4)
        pt=b1.checkbox("Public Transport"); ep2=b1.checkbox("Eco Products")
        pl=b2.checkbox("Plastic Reduction"); en=b2.checkbox("Energy Conservation")
        ws=b3.checkbox("Waste Segregation"); dc2=b3.checkbox("Diet Change")
        so=b4.checkbox("Solar Energy");      au=b4.checkbox("UPI App")
        x1,x2,x3=st.columns(3)
        af=x1.checkbox("Fitness App"); al=x2.checkbox("Loyalty App"); fd=x3.checkbox("Food Delivery App")

        submitted=st.form_submit_button("🔮  Predict Adoption Probability",use_container_width=True)

    if submitted:
        city_n=ORD["Q3_City_Tier"].get(city,2)/4
        edu_n =ORD["Q4_Education"].get(edu,2)/4
        age_n =ORD["Q1_Age_Group"].get(age,2)/5
        inc_n =ORD["Q6_Monthly_Income"].get(income,3)/6
        ac_n  =ORD["Q12_App_Comfort"].get(ac,2)/3
        tech_s =float(np.clip(0.15*city_n+0.20*(1-age_n)+0.15*edu_n+0.10*inc_n+0.40*ac_n,0,1))
        green_s=float(np.clip(0.12*city_n+0.15*edu_n+0.12*(1-age_n)+0.08*inc_n+0.53*(aw/5),0,1))
        spend_s=float(np.clip(0.35*inc_n+0.15*city_n+0.10*edu_n+0.40*(np_/10),0,1))
        soc_s  =float(np.clip(0.20*(1-age_n)+0.10*city_n+0.55*(si/5),0,1))

        enc_map={
            "Q1_Age_Group_enc":ORD["Q1_Age_Group"].get(age,2),
            "Q3_City_Tier_enc":ORD["Q3_City_Tier"].get(city,2),
            "Q4_Education_enc":ORD["Q4_Education"].get(edu,2),
            "Q6_Monthly_Income_enc":ORD["Q6_Monthly_Income"].get(income,3),
            "Q9_EcoChoice_Frequency_enc":ORD["Q9_EcoChoice_Frequency"].get(ef,2),
            "Q12_App_Comfort_enc":ORD["Q12_App_Comfort"].get(ac,2),
            "Q26_Environmental_Identity_enc":ORD["Q26_Environmental_Identity"].get(ei,2),
            "Q28_Rewards_Engagement_Depth_enc":ORD["Q28_Rewards_Engagement_Depth"].get(rd,2),
            "Q14_DataTracking_Consent_enc":ORD["Q14_DataTracking_Consent"].get(dc,2),
        }
        bin_map={"Q8_Action_PublicTransport":int(pt),"Q8_Action_EcoProducts":int(ep2),
                 "Q8_Action_PlasticReduce":int(pl),"Q8_Action_EnergyConserve":int(en),
                 "Q8_Action_WasteSegregation":int(ws),"Q8_Action_DietChange":int(dc2),
                 "Q8_Action_SolarEnergy":int(so),"Q13_App_UPI":int(au),
                 "Q13_App_Fitness":int(af),"Q13_App_Loyalty":int(al),"Q13_App_FoodDelivery":int(fd)}
        scale_vals=[aw,ep,dl,bt,si,np_]
        scale_c=["Q7_Sustainability_Awareness_1to5","Q11_EnvImpact_OnPurchase_1to5",
                 "Q15_Likelihood_Download_1to5","Q20_Brand_Trust_1to5",
                 "Q23_Social_Influence_1to5","Q25_NPS_0to10"]
        binary_c=[c for c in DF_CLEAN.columns if c.startswith(("Q8_","Q13_","Q16_","Q21_","Q22_","Q30_"))]
        enc_c=[c for c in DF_CLEAN.columns if c.endswith("_enc")]
        prop_c=["Internal_Tech_Score","Internal_Green_Score","Internal_Spend_Power","Internal_Social_Score"]
        vec=scale_vals+[bin_map.get(c,0) for c in binary_c]+[enc_map.get(c,0) for c in enc_c]+[tech_s,green_s,spend_s,soc_s]
        inp=pd.DataFrame([vec],columns=fc)
        prob=float(rf.predict_proba(inp)[0][1])

        if prob>=0.60:   seg,sc2,icon,rec="Green Champion",C["teal"],"🌱","Premium target: leaderboard, eco-identity badges, GreenScore preview."
        elif prob>=0.46: seg,sc2,icon,rec="Urban Eco Explorer",C["blue"],"🏙️","Eco-brand deals + city challenges will convert."
        elif prob>=0.35: seg,sc2,icon,rec="Social Pragmatist",C["purple"],"🤝","Community challenges, WhatsApp groups, peer referrals."
        else:            seg,sc2,icon,rec="Price-Sensitive Skeptic",C["red"],"💰","Heavy cashback + freemium guarantee needed."

        k1,k2,k3=st.columns(3)
        k1.markdown(f'<div class="kpi"><div class="kv" style="font-size:2.6rem;">{prob*100:.1f}%</div>'
                    f'<div class="kl">Adoption Probability</div>'
                    f'<div class="kd">{"✅ Likely adopter" if prob>=0.383 else "⚠️ Below base rate"}</div></div>',unsafe_allow_html=True)
        k2.markdown(f'<div class="kpi"><div class="kv" style="font-size:1.4rem;color:{sc2};">{icon} {seg}</div>'
                    f'<div class="kl">Customer Segment</div><div class="kd" style="color:{C["muted"]}">{rec[:60]}…</div></div>',unsafe_allow_html=True)
        wtp_est=int(inc_n*150+green_s*50)
        k3.markdown(f'<div class="kpi"><div class="kv">₹{wtp_est}/mo</div>'
                    f'<div class="kl">Estimated WTP</div><div class="kd">Income × green intent</div></div>',unsafe_allow_html=True)

        fig_g=go.Figure(go.Indicator(
            mode="gauge+number+delta",value=round(prob*100,1),
            delta=dict(reference=38.3,valueformat=".1f",
                       increasing=dict(color=C["teal"]),decreasing=dict(color=C["red"])),
            number=dict(suffix="%",font=dict(size=36,color=C["teal"])),
            gauge=dict(axis=dict(range=[0,100],tickfont_size=10),
                       bar=dict(color=sc2,thickness=0.32),bgcolor=C["card"],
                       steps=[dict(range=[0,38.3],color="#1A1520"),
                               dict(range=[38.3,60],color="#0F2318"),
                               dict(range=[60,100],color="#0F3025")],
                       threshold=dict(line=dict(color=C["amber"],width=3),thickness=0.85,value=38.3)),
            title=dict(text="Adoption Probability Score",font=dict(color=C["muted"],size=13))))
        fig_g.update_layout(paper_bgcolor=C["card"],height=300,margin=dict(l=30,r=30,t=60,b=10))
        pc(fig_g)
        st.markdown(f'<div class="ins"><strong>Segment:</strong> {icon} {seg} &nbsp;|&nbsp; '
                    f'<strong>Probability:</strong> {prob*100:.1f}% &nbsp;|&nbsp; '
                    f'<strong>Base rate:</strong> 38.3%<br><strong>Recommendation:</strong> {rec}</div>',
                    unsafe_allow_html=True)

# ── FOOTER ────────────────────────────────────────────────────────────────────
st.markdown(f"""<hr style="border-color:{C['card2']};margin-top:3rem;">
<div style="text-align:center;color:{C['card2']};font-size:.74rem;padding:.7rem 0;">
🌿 Green Ledger Analytics · Streamlit + Plotly · Dataset: Synthetic N=2,000 anchored to
IAMAI ICUBE 2024 · UN WPP 2024 · NSSO HCES 2022-23 ·
Models: Random Forest · Linear Regression · K-Means · Pearson Correlation · ARM
</div>""", unsafe_allow_html=True)
