# -*- coding: utf-8 -*-
"""pages/1_信度分析.py —— Streamlit 多页应用页面：Cronbach α 信度分析"""
import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import streamlit as st

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei',
                                   'Noto Sans CJK SC', 'WenQuanYi Zen Hei']
plt.rcParams['axes.unicode_minus'] = False

# pages 位于项目根下一级，向上一级即项目根
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, 'outputs')

st.set_page_config(page_title='信度分析', layout='wide')
st.title('信度分析（Cronbach α）')
st.caption('数据源：outputs/alpha_summary.csv、outputs/delete_item_alpha.csv；仅展示聚合统计。')

alpha_path = os.path.join(OUT, 'alpha_summary.csv')
drop_path = os.path.join(OUT, 'delete_item_alpha.csv')

if not os.path.exists(alpha_path):
    st.warning('未找到 outputs/alpha_summary.csv，请先运行 L2_Cronbach.ipynb')
    st.stop()

alpha = pd.read_csv(alpha_path, encoding='utf-8-sig')

st.subheader('五维度 α 汇总')
st.dataframe(alpha)

c1, c2, c3 = st.columns(3)
c1.metric('最低 α', f"{alpha['α系数'].min():.4f}")
c2.metric('最高 α', f"{alpha['α系数'].max():.4f}")
c3.metric('维度数', len(alpha))

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.bar(alpha['维度'], alpha['α系数'], color='#2E6DB4')
ax.axhline(0.9, ls='--', color='gray', linewidth=1)
ax.set_ylim(0.8, 1.0)
ax.set_ylabel('α 系数')
ax.set_title('各维度 α 系数（虚线为 0.9 参考线）')
plt.tight_layout()
st.pyplot(fig)

if os.path.exists(drop_path):
    drop = pd.read_csv(drop_path, encoding='utf-8-sig')
    st.subheader('删题诊断（按删除后 α 升序）')
    st.dataframe(drop.sort_values('删除后α'))
    if 'CITC' in drop.columns:
        st.caption(f"CITC 最小值 {drop['CITC'].min():.3f}；低于 0.4 的题项数 "
                   f"{int((drop['CITC'] < 0.4).sum())}。")
else:
    st.info('未找到 outputs/delete_item_alpha.csv，可运行 L2 中的 CITC 诊断 cell 生成。')
