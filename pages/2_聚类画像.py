# -*- coding: utf-8 -*-
"""pages/2_聚类画像.py —— Streamlit 多页应用页面：KMeans 聚类画像"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei',
                                   'Noto Sans CJK SC', 'WenQuanYi Zen Hei']
plt.rcParams['axes.unicode_minus'] = False

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, 'outputs')
FEATURES = ['政策认知', '行为意愿', '成本感知', '社会影响', '环境关注']

st.set_page_config(page_title='聚类画像', layout='wide')
st.title('KMeans 聚类画像（K=3）')
st.caption('数据源：outputs/cluster_assignments.csv；仅展示聚合统计，不回显个体答卷。')

assign_path = os.path.join(OUT, 'cluster_assignments.csv')
if not os.path.exists(assign_path):
    st.warning('未找到 outputs/cluster_assignments.csv，请先运行 L3_KMeans.ipynb')
    st.stop()

df = pd.read_csv(assign_path, encoding='utf-8-sig')

tags = st.sidebar.multiselect('筛选人群标签', df['业务标签'].unique().tolist(),
                              default=df['业务标签'].unique().tolist())
view = df[df['业务标签'].isin(tags)]

prof = view.groupby('业务标签')[FEATURES].mean().round(2)
counts = view['业务标签'].value_counts()
prof['人数'] = counts
prof['占比%'] = (counts / len(view) * 100).round(2)

st.subheader('各簇维度均值与占比')
st.dataframe(prof)

angles = np.linspace(0, 2 * np.pi, len(FEATURES), endpoint=False).tolist()
angles += angles[:1]
colors = ['#2ca02c', '#1f77b4', '#ff7f0e', '#9467bd']

fig, ax = plt.subplots(figsize=(6.5, 6.5), subplot_kw=dict(polar=True))
for i, (tag, row) in enumerate(prof.iterrows()):
    vals = row[FEATURES].tolist()
    vals += vals[:1]
    ax.plot(angles, vals, linewidth=2, label=tag, color=colors[i % len(colors)])
    ax.fill(angles, vals, alpha=0.12, color=colors[i % len(colors)])
ax.set_xticks(angles[:-1])
ax.set_xticklabels(FEATURES)
ax.set_ylim(1, 5)
ax.set_title('各簇五维雷达图', pad=18)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
plt.tight_layout()
st.pyplot(fig)

st.subheader('维度相关性热力图')
fig2, ax2 = plt.subplots(figsize=(6, 5))
sns.heatmap(view[FEATURES].corr(), annot=True, fmt='.2f', cmap='RdBu_r',
            vmin=-1, vmax=1, ax=ax2)
plt.tight_layout()
st.pyplot(fig2)
