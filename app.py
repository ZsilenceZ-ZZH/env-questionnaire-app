# -*- coding: utf-8 -*-
"""环保问卷分析与 KMeans 聚类系统（单页四 Tab，侧边栏筛选联动）"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'WenQuanYi Zen Hei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, 'ipynb', 'env_questionnaire.csv')
OUT = os.path.join(BASE, 'outputs')

REVERSE = ['Q5', 'Q10', 'Q15']
DIM_MAP = {
    '政策认知': ['Q1', 'Q2', 'Q3', 'Q4'], '行为意愿': ['Q5', 'Q6', 'Q7', 'Q8'],
    '成本感知': ['Q9', 'Q10', 'Q11', 'Q12'], '社会影响': ['Q13', 'Q14', 'Q15', 'Q16'],
    '环境关注': ['Q17', 'Q18', 'Q19', 'Q20'],
}
FEATURES = list(DIM_MAP.keys())
QCOLS = [f'Q{i}' for i in range(1, 21)]
K = 3


@st.cache_data
def load_data():
    df = pd.read_csv(DATA)
    for c in REVERSE:
        df[c] = 6 - df[c]
    for dim, cols in DIM_MAP.items():
        df[dim] = df[cols].mean(axis=1)
    X_std = StandardScaler().fit_transform(df[FEATURES])
    km = KMeans(n_clusters=K, n_init=10, random_state=42)
    df['cluster'] = km.fit_predict(X_std)
    profile = df.groupby('cluster')[FEATURES].mean()
    high_c = profile['行为意愿'].idxmax(); low_c = profile['行为意愿'].idxmin()
    label_map = {}
    for c in range(K):
        if c == high_c: label_map[c] = '高意愿-积极行动型'
        elif c == low_c: label_map[c] = '低意愿-观望型'
        else: label_map[c] = '高认知-弱行动型'
    df['业务标签'] = df['cluster'].map(label_map)
    return df


st.set_page_config(page_title='环保问卷分析系统', layout='wide', initial_sidebar_state='expanded')
df = load_data()

# ---------- 侧边栏筛选 ----------
st.sidebar.title('筛选条件')
tag_filter = st.sidebar.multiselect('按人群标签筛选', df['业务标签'].unique(),
                                    default=list(df['业务标签'].unique()))
dim_filter = st.sidebar.multiselect('选择分析维度', FEATURES, default=FEATURES)
df_view = df[df['业务标签'].isin(tag_filter)]

# ---------- 四个 Tab ----------
tab_home, tab_entry, tab_person, tab_group = st.tabs(['首页概览', '问卷录入', '个人分析', '群体概览'])

with tab_home:
    st.title('环保问卷分析与 KMeans 聚类系统')
    st.markdown('本系统基于 320 份环保态度问卷，完成反向题反转、信度检验与 KMeans 人群聚类画像；所有页面仅展示聚合统计，不暴露个体可识别信息。')
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('有效样本量', len(df))
    c2.metric('量表维度数', len(FEATURES))
    c3.metric('问卷题目数', 20)
    c4.metric('反向计分题', 3, '已自动反转')
    st.subheader('人群标签分布')
    vc = df['业务标签'].value_counts()
    st.bar_chart(vc)

with tab_entry:
    st.header('问卷录入与题目均值概览')
    st.write('左侧可录入一份新问卷（1–5 分），下方展示全体样本各题平均分；录入结果仅在当前会话即时计算，不回写原始数据。')
    with st.form('entry_form'):
        st.write('请对以下陈述打分（1=非常不同意，5=非常同意）：')
        scores = {}
        cols = st.columns(4)
        for i, q in enumerate(QCOLS):
            scores[q] = cols[i % 4].slider(q, 1, 5, 3)
        submitted = st.form_submit_button('提交并计算维度得分')
        if submitted:
            new = pd.DataFrame([scores])
            for c in REVERSE:
                new[c] = 6 - new[c]
            for dim, cols_d in DIM_MAP.items():
                new[dim] = new[cols_d].mean(axis=1)
            st.success('录入完成，您的维度得分：')
            st.dataframe(new[FEATURES].T.rename(columns={0: '维度得分'}).round(2))
    st.subheader('各题平均分（全体样本）')
    st.bar_chart(df[QCOLS].mean(), y_label='平均分(1-5)')

with tab_person:
    st.header('个人答卷分析')
    rid = st.selectbox('选择受访者编号（已脱敏编号）', df['respondent_id'].tolist())
    row = df[df['respondent_id'] == rid].iloc[0]
    st.write(f'所属人群：**{row["业务标签"]}**（簇 {row["cluster"]}）')
    c1, c2 = st.columns(2)
    c1.dataframe(row[FEATURES].round(2).rename('维度得分').to_frame())
    # 个人雷达 vs 群体均值
    angles = np.linspace(0, 2 * np.pi, len(FEATURES), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    vals = row[FEATURES].tolist(); vals += vals[:1]
    ax.plot(angles, vals, linewidth=2, label='该受访者'); ax.fill(angles, vals, alpha=0.15)
    mean_vals = df[FEATURES].mean().tolist(); mean_vals += mean_vals[:1]
    ax.plot(angles, mean_vals, '--', linewidth=1.5, label='群体均值')
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(FEATURES); ax.set_ylim(1, 5)
    ax.legend(loc='upper right', bbox_to_anchor=(1.25, 1.1))
    c2.pyplot(fig)

with tab_group:
    st.header('群体信度与聚类画像')
    alpha_path = os.path.join(OUT, 'alpha_summary.csv')
    if os.path.exists(alpha_path):
        alpha_df = pd.read_csv(alpha_path)
        st.subheader('Cronbach α 信度汇总')
        st.dataframe(alpha_df)
        st.bar_chart(alpha_df.set_index('维度')['α系数'])
    st.subheader('各簇维度均值画像')
    prof = df_view.groupby('业务标签')[dim_filter].mean().round(2)
    st.dataframe(prof)
    # 雷达图
    angles = np.linspace(0, 2 * np.pi, len(dim_filter), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    for tag in prof.index:
        vals = prof.loc[tag].tolist(); vals += vals[:1]
        ax.plot(angles, vals, linewidth=2, label=tag); ax.fill(angles, vals, alpha=0.12)
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(dim_filter); ax.set_ylim(1, 5)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    st.pyplot(fig)
    st.subheader('维度相关性热力图')
    fig2, ax2 = plt.subplots(figsize=(7, 6))
    sns.heatmap(df_view[dim_filter].corr(), annot=True, fmt='.2f', cmap='RdBu_r',
                vmin=-1, vmax=1, ax=ax2)
    st.pyplot(fig2)
