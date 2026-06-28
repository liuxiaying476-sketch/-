"""
作业1：交错处理、匹配策略与 Monte Carlo 验证
=============================================
经济与商务实证研究方法 — 2026 春季学期

本代码实现：
1. 交错处理 DGP（4个场景：A基准、B匹配优势、C匹配局限、D动态异质性）
2. 匹配策略：同期 PSM-DID、滚动 PSM-DID
3. 现代 DID 估计量：Callaway-Sant'Anna、Sun-Abraham、Borusyak-Jaravel-Spiess
4. 基准：传统 TWFE
5. Monte Carlo 模拟与结果可视化

作者：[Your Name]
日期：2026年6月
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy.special import expit  # logistic function
from scipy import stats
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import NearestNeighbors
import warnings
import os
import time

warnings.filterwarnings('ignore')

# ============================================================
# 0. 设置随机种子与输出目录
# ============================================================
np.random.seed(20260628)
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 1. DGP 设计
# ============================================================

def generate_dgp_scenario_a(N=600, T=12, seed=None):
    """
    场景 A：基准情形
    - 平行趋势成立
    - 存在 never-treated 单位
    - 处理效应同质
    """
    if seed is not None:
        np.random.seed(seed)
    
    # 个体固定效应
    alpha_i = np.random.normal(0, 1, N)
    
    # 协变量
    X1_i = np.random.normal(0, 1, N)  # 连续变量
    X2_i = np.random.binomial(1, 0.5, N)  # 离散变量
    
    # 处理分配：与协变量无关（随机分配）
    # 3个处理批次 + 从未处理组
    cohort_probs = np.array([0.2, 0.2, 0.2, 0.4])  # cohort 1,2,3, never-treated
    cohort_assignment = np.random.choice([1, 2, 3, 0], size=N, p=cohort_probs)
    
    # 处理时间点
    treatment_times = {1: 4, 2: 7, 3: 10, 0: np.inf}
    G_i = np.array([treatment_times[c] for c in cohort_assignment])
    
    # 时间固定效应
    lambda_t = np.sin(np.linspace(0, 2*np.pi, T)) * 0.5
    
    # 潜在结果
    Y0 = np.zeros((N, T))
    Y1 = np.zeros((N, T))
    Y = np.zeros((N, T))
    D = np.zeros((N, T), dtype=int)
    
    # 处理效应（同质，恒定）
    tau = 1.5
    
    for t in range(T):
        # 未处理潜在结果：平行趋势成立
        Y0[:, t] = alpha_i + 0.3 * X1_i + 0.5 * X2_i + lambda_t[t] + np.random.normal(0, 0.5, N)
        # 处理潜在结果
        Y1[:, t] = Y0[:, t] + tau
    
    # 观测结果
    for i in range(N):
        for t in range(T):
            D[i, t] = 1 if t >= G_i[i] else 0
            Y[i, t] = Y1[i, t] if D[i, t] == 1 else Y0[i, t]
    
    # 构建面板数据
    data = []
    for i in range(N):
        for t in range(T):
            data.append({
                'unit': i,
                'time': t,
                'Y': Y[i, t],
                'D': D[i, t],
                'G': G_i[i],
                'cohort': cohort_assignment[i],
                'X1': X1_i[i],
                'X2': X2_i[i],
                'alpha_i': alpha_i[i],
                'treat_status': 'never' if cohort_assignment[i] == 0 else f'cohort_{cohort_assignment[i]}'
            })
    
    df = pd.DataFrame(data)
    df['post'] = (df['time'] >= df['G']).astype(int)
    df['rel_time'] = df['time'] - df['G']
    df['rel_time'] = df['rel_time'].where(df['G'] != np.inf, np.nan)
    
    return df, {'tau_true': tau, 'scenario': 'A', 'description': '基准情形：平行趋势成立，存在never-treated，处理效应同质'}


def generate_dgp_scenario_b(N=600, T=12, seed=None):
    """
    场景 B：匹配策略的优势情形
    - 处理分配与协变量相关（存在选择偏误）
    - 条件平行趋势成立
    """
    if seed is not None:
        np.random.seed(seed)
    
    alpha_i = np.random.normal(0, 1, N)
    X1_i = np.random.normal(0, 1, N)
    X2_i = np.random.binomial(1, 0.5, N)
    
    # 处理分配与协变量相关
    # 倾向得分依赖于 X1 和 X2
    propensity = expit(0.5 + 0.8 * X1_i + 1.2 * X2_i)
    
    # 根据倾向得分分配处理状态
    # 先分配是否处理，再分配处理时间
    treat_prob = expit(0.3 + 0.6 * X1_i + 0.8 * X2_i)
    ever_treated = np.random.binomial(1, treat_prob)
    
    # 处理时间与协变量相关
    G_i = np.full(N, np.inf)
    cohort_assignment = np.zeros(N, dtype=int)
    
    for i in range(N):
        if ever_treated[i] == 1:
            # 处理时间与 X1 相关
            g_prob = expit(-0.5 + 0.3 * X1_i[i])
            if g_prob < 0.33:
                G_i[i] = 4
                cohort_assignment[i] = 1
            elif g_prob < 0.66:
                G_i[i] = 7
                cohort_assignment[i] = 2
            else:
                G_i[i] = 10
                cohort_assignment[i] = 3
    
    lambda_t = np.sin(np.linspace(0, 2*np.pi, T)) * 0.5
    
    Y0 = np.zeros((N, T))
    Y1 = np.zeros((N, T))
    Y = np.zeros((N, T))
    D = np.zeros((N, T), dtype=int)
    
    tau = 1.5
    
    for t in range(T):
        # 条件平行趋势：给定 X 后平行趋势成立
        Y0[:, t] = alpha_i + 0.3 * X1_i + 0.5 * X2_i + lambda_t[t] + np.random.normal(0, 0.5, N)
        Y1[:, t] = Y0[:, t] + tau
    
    for i in range(N):
        for t in range(T):
            D[i, t] = 1 if t >= G_i[i] else 0
            Y[i, t] = Y1[i, t] if D[i, t] == 1 else Y0[i, t]
    
    data = []
    for i in range(N):
        for t in range(T):
            data.append({
                'unit': i,
                'time': t,
                'Y': Y[i, t],
                'D': D[i, t],
                'G': G_i[i],
                'cohort': cohort_assignment[i],
                'X1': X1_i[i],
                'X2': X2_i[i],
                'alpha_i': alpha_i[i],
                'treat_status': 'never' if cohort_assignment[i] == 0 else f'cohort_{cohort_assignment[i]}'
            })
    
    df = pd.DataFrame(data)
    df['post'] = (df['time'] >= df['G']).astype(int)
    df['rel_time'] = df['time'] - df['G']
    df['rel_time'] = df['rel_time'].where(df['G'] != np.inf, np.nan)
    
    return df, {'tau_true': tau, 'scenario': 'B', 'description': '匹配优势：处理分配与协变量相关，条件平行趋势成立'}


def generate_dgp_scenario_c(N=600, T=12, seed=None):
    """
    场景 C：匹配策略的局限情形
    - 存在不可观测的时变混淆
    - 缺乏 clean controls
    """
    if seed is not None:
        np.random.seed(seed)
    
    alpha_i = np.random.normal(0, 1, N)
    X1_i = np.random.normal(0, 1, N)
    X2_i = np.random.binomial(1, 0.5, N)
    
    # 不可观测的时变混淆因子 U_it
    # U_it 同时影响处理分配和结果
    U = np.random.normal(0, 1, (N, T))
    
    # 处理分配受 U 影响
    propensity = expit(0.3 + 0.5 * X1_i + 0.5 * X2_i + 0.8 * U[:, 0])
    ever_treated = np.random.binomial(1, propensity)
    
    G_i = np.full(N, np.inf)
    cohort_assignment = np.zeros(N, dtype=int)
    
    for i in range(N):
        if ever_treated[i] == 1:
            g_prob = expit(-0.3 + 0.2 * X1_i[i] + 0.5 * U[i, 0])
            if g_prob < 0.33:
                G_i[i] = 4
                cohort_assignment[i] = 1
            elif g_prob < 0.66:
                G_i[i] = 7
                cohort_assignment[i] = 2
            else:
                G_i[i] = 10
                cohort_assignment[i] = 3
    
    lambda_t = np.sin(np.linspace(0, 2*np.pi, T)) * 0.5
    
    Y0 = np.zeros((N, T))
    Y1 = np.zeros((N, T))
    Y = np.zeros((N, T))
    D = np.zeros((N, T), dtype=int)
    
    tau = 1.5
    
    for t in range(T):
        # 不可观测的 U 影响结果 → 平行趋势不成立
        Y0[:, t] = alpha_i + 0.3 * X1_i + 0.5 * X2_i + lambda_t[t] + 0.8 * U[:, t] + np.random.normal(0, 0.5, N)
        Y1[:, t] = Y0[:, t] + tau
    
    for i in range(N):
        for t in range(T):
            D[i, t] = 1 if t >= G_i[i] else 0
            Y[i, t] = Y1[i, t] if D[i, t] == 1 else Y0[i, t]
    
    data = []
    for i in range(N):
        for t in range(T):
            data.append({
                'unit': i,
                'time': t,
                'Y': Y[i, t],
                'D': D[i, t],
                'G': G_i[i],
                'cohort': cohort_assignment[i],
                'X1': X1_i[i],
                'X2': X2_i[i],
                'alpha_i': alpha_i[i],
                'treat_status': 'never' if cohort_assignment[i] == 0 else f'cohort_{cohort_assignment[i]}'
            })
    
    df = pd.DataFrame(data)
    df['post'] = (df['time'] >= df['G']).astype(int)
    df['rel_time'] = df['time'] - df['G']
    df['rel_time'] = df['rel_time'].where(df['G'] != np.inf, np.nan)
    
    return df, {'tau_true': tau, 'scenario': 'C', 'description': '匹配局限：存在不可观测时变混淆，平行趋势不成立'}


def generate_dgp_scenario_d(N=600, T=12, seed=None):
    """
    场景 D：动态效应与异质性
    - 处理效应随时间衰减
    - 不同 cohort 效应不同
    """
    if seed is not None:
        np.random.seed(seed)
    
    alpha_i = np.random.normal(0, 1, N)
    X1_i = np.random.normal(0, 1, N)
    X2_i = np.random.binomial(1, 0.5, N)
    
    # 处理分配与协变量弱相关
    propensity = expit(0.2 + 0.3 * X1_i + 0.4 * X2_i)
    ever_treated = np.random.binomial(1, 0.6)  # 60% 接受处理
    
    G_i = np.full(N, np.inf)
    cohort_assignment = np.zeros(N, dtype=int)
    
    for i in range(N):
        if ever_treated[i] == 1:
            g_prob = np.random.uniform(0, 1)
            if g_prob < 0.33:
                G_i[i] = 4
                cohort_assignment[i] = 1
            elif g_prob < 0.66:
                G_i[i] = 7
                cohort_assignment[i] = 2
            else:
                G_i[i] = 10
                cohort_assignment[i] = 3
    
    lambda_t = np.sin(np.linspace(0, 2*np.pi, T)) * 0.5
    
    Y0 = np.zeros((N, T))
    Y1 = np.zeros((N, T))
    Y = np.zeros((N, T))
    D = np.zeros((N, T), dtype=int)
    
    # 不同 cohort 有不同的动态处理效应
    # Cohort 1: 效应大但衰减快
    # Cohort 2: 效应中等，衰减中等
    # Cohort 3: 效应小，衰减慢
    tau_cohort = {
        1: lambda k: 2.0 * np.exp(-0.3 * max(0, k)),   # 初始2.0，快速衰减
        2: lambda k: 1.5 * np.exp(-0.15 * max(0, k)),  # 初始1.5，中等衰减
        3: lambda k: 1.0 * np.exp(-0.05 * max(0, k)),  # 初始1.0，慢速衰减
        0: lambda k: 0
    }
    
    for t in range(T):
        Y0[:, t] = alpha_i + 0.3 * X1_i + 0.5 * X2_i + lambda_t[t] + np.random.normal(0, 0.5, N)
        # Y1 将在循环中根据处理时间动态设定
    
    for i in range(N):
        for t in range(T):
            D[i, t] = 1 if t >= G_i[i] else 0
            if D[i, t] == 1:
                k = t - int(G_i[i])  # 处理后的期数
                cohort = cohort_assignment[i]
                tau_it = tau_cohort[cohort](k)
                Y[i, t] = Y0[i, t] + tau_it
            else:
                Y[i, t] = Y0[i, t]
    
    data = []
    for i in range(N):
        for t in range(T):
            data.append({
                'unit': i,
                'time': t,
                'Y': Y[i, t],
                'D': D[i, t],
                'G': G_i[i],
                'cohort': cohort_assignment[i],
                'X1': X1_i[i],
                'X2': X2_i[i],
                'alpha_i': alpha_i[i],
                'treat_status': 'never' if cohort_assignment[i] == 0 else f'cohort_{cohort_assignment[i]}'
            })
    
    df = pd.DataFrame(data)
    df['post'] = (df['time'] >= df['G']).astype(int)
    df['rel_time'] = df['time'] - df['G']
    df['rel_time'] = df['rel_time'].where(df['G'] != np.inf, np.nan)
    
    # 计算真实的 ATT（按 cohort 和时间）
    true_att = {}
    for cohort in [1, 2, 3]:
        cohort_mask = cohort_assignment == cohort
        cohort_G = np.array([treatment_times[cohort] for _ in range(N)])  # placeholder
        for t in range(T):
            treated_mask = (t >= G_i) & cohort_mask
            if treated_mask.sum() > 0:
                k = t - int(G_i[treated_mask][0]) if treated_mask.any() else 0
                true_att[(cohort, t)] = np.mean([tau_cohort[cohort](max(0, t - int(G_i[i]))) for i in np.where(treated_mask)[0]])
    
    return df, {
        'tau_true': true_att,
        'scenario': 'D',
        'description': '动态异质性：处理效应随时间衰减，不同cohort效应不同',
        'tau_cohort': tau_cohort
    }


# 辅助：处理时间映射
treatment_times = {1: 4, 2: 7, 3: 10, 0: np.inf}


# ============================================================
# 2. 估计方法实现
# ============================================================

def estimate_twfe(df):
    """
    传统 TWFE 估计
    Y_it = alpha_i + lambda_t + beta * D_it + epsilon_it
    使用去均值（within）估计
    """
    # 计算个体均值
    unit_means = df.groupby('unit')[['Y', 'D']].transform('mean')
    time_means = df.groupby('time')[['Y', 'D']].transform('mean')
    grand_mean_Y = df['Y'].mean()
    grand_mean_D = df['D'].mean()
    
    # 去均值
    Y_demeaned = df['Y'] - unit_means['Y'] - time_means['Y'] + grand_mean_Y
    D_demeaned = df['D'] - unit_means['D'] - time_means['D'] + grand_mean_D
    
    # OLS
    beta = np.sum(Y_demeaned * D_demeaned) / np.sum(D_demeaned ** 2)
    
    # 标准误（简单）
    residuals = Y_demeaned - beta * D_demeaned
    sigma2 = np.sum(residuals ** 2) / (len(residuals) - 2)
    se = np.sqrt(sigma2 / np.sum(D_demeaned ** 2))
    
    return beta, se


def estimate_concurrent_psm_did(df, caliper=0.05):
    """
    同期 PSM-DID
    在每个 cohort 进入时，使用当时的未处理单位进行倾向得分匹配
    """
    results = []
    
    # 对每个 cohort 分别处理
    for cohort in [1, 2, 3]:
        g_time = treatment_times[cohort]
        
        # 该 cohort 的单位
        cohort_units = df[df['cohort'] == cohort]['unit'].unique()
        
        if len(cohort_units) == 0:
            continue
        
        # 在 g_time-1 期（处理前一期）估计倾向得分
        pre_df = df[(df['time'] == g_time - 1)].copy()
        
        # 控制组：尚未处理或从未处理的单位
        control_units = df[(df['time'] == g_time - 1) & 
                          ((df['G'] > g_time) | (df['G'] == np.inf))]['unit'].unique()
        
        if len(control_units) == 0:
            continue
        
        # 构建匹配样本
        pre_treated = pre_df[pre_df['unit'].isin(cohort_units)]
        pre_control = pre_df[pre_df['unit'].isin(control_units)]
        
        if len(pre_treated) == 0 or len(pre_control) == 0:
            continue
        
        # 倾向得分估计
        X_match = pd.concat([pre_treated, pre_control])
        y_match = np.concatenate([np.ones(len(pre_treated)), np.zeros(len(pre_control))])
        
        if len(np.unique(y_match)) < 2:
            continue
        
        try:
            logit = LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000)
            logit.fit(X_match[['X1', 'X2']], y_match)
            X_match['pscore'] = logit.predict_proba(X_match[['X1', 'X2']])[:, 1]
        except:
            continue
        
        treated_pscore = X_match[X_match['unit'].isin(cohort_units)][['unit', 'pscore']].drop_duplicates('unit')
        control_pscore = X_match[X_match['unit'].isin(control_units)][['unit', 'pscore']].drop_duplicates('unit')
        
        # 最近邻匹配
        treated_pscore = treated_pscore.set_index('unit')
        control_pscore = control_pscore.set_index('unit')
        
        nn = NearestNeighbors(n_neighbors=1, metric='euclidean')
        nn.fit(control_pscore[['pscore']].values)
        
        distances, indices = nn.kneighbors(treated_pscore[['pscore']].values)
        
        matched_control_units = control_pscore.iloc[indices.flatten()].index.values
        
        # 计算 DID
        # 处理组：处理前后变化
        treated_pre = df[(df['unit'].isin(cohort_units)) & (df['time'] == g_time - 1)]['Y'].values
        treated_post = df[(df['unit'].isin(cohort_units)) & (df['time'] == g_time)]['Y'].values
        
        # 控制组：处理前后变化
        control_pre = df[(df['unit'].isin(matched_control_units)) & (df['time'] == g_time - 1)]['Y'].values
        control_post = df[(df['unit'].isin(matched_control_units)) & (df['time'] == g_time)]['Y'].values
        
        if len(treated_pre) == 0 or len(control_pre) == 0:
            continue
        
        did_treated = treated_post - treated_pre
        did_control = control_post - control_pre
        
        att = np.mean(did_treated) - np.mean(did_control)
        
        # 简单标准误
        se_att = np.sqrt(np.var(did_treated)/len(did_treated) + np.var(did_control)/len(did_control))
        
        results.append({
            'cohort': cohort,
            'g_time': g_time,
            'ATT': att,
            'SE': se_att,
            'n_treated': len(cohort_units),
            'n_control': len(matched_control_units)
        })
    
    if len(results) == 0:
        return np.nan, np.nan
    
    # 加权平均 ATT
    weights = np.array([r['n_treated'] for r in results])
    att_weighted = np.average([r['ATT'] for r in results], weights=weights)
    se_pooled = np.sqrt(np.average([r['SE']**2 for r in results], weights=weights))
    
    return att_weighted, se_pooled


def estimate_rolling_psm_did(df, caliper=0.05):
    """
    滚动 PSM-DID
    在每个时期重新匹配，确保控制组始终是尚未处理的单位
    """
    T = df['time'].max()
    all_units = df['unit'].unique()
    
    period_att = []
    
    for t in range(1, T+1):
        # 在 t 期新接受处理的单位
        newly_treated = df[(df['time'] == t) & (df['D'] == 1) & 
                          (df['time'] == df['G'])]['unit'].unique()
        
        if len(newly_treated) == 0:
            continue
        
        # 控制组：在 t 期尚未处理的单位
        control_units = df[(df['time'] == t) & (df['D'] == 0)]['unit'].unique()
        
        if len(control_units) == 0:
            continue
        
        # 在 t-1 期匹配
        pre_df = df[df['time'] == t-1].copy()
        pre_treated = pre_df[pre_df['unit'].isin(newly_treated)]
        pre_control = pre_df[pre_df['unit'].isin(control_units)]
        
        if len(pre_treated) == 0 or len(pre_control) == 0:
            continue
        
        X_match = pd.concat([pre_treated, pre_control])
        y_match = np.concatenate([np.ones(len(pre_treated)), np.zeros(len(pre_control))])
        
        if len(np.unique(y_match)) < 2:
            continue
        
        try:
            logit = LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000)
            logit.fit(X_match[['X1', 'X2']], y_match)
            X_match['pscore'] = logit.predict_proba(X_match[['X1', 'X2']])[:, 1]
        except:
            continue
        
        treated_pscore = X_match[X_match['unit'].isin(newly_treated)][['unit', 'pscore']].drop_duplicates('unit')
        control_pscore = X_match[X_match['unit'].isin(control_units)][['unit', 'pscore']].drop_duplicates('unit')
        
        if len(treated_pscore) == 0 or len(control_pscore) == 0:
            continue
        
        treated_pscore = treated_pscore.set_index('unit')
        control_pscore = control_pscore.set_index('unit')
        
        nn = NearestNeighbors(n_neighbors=1, metric='euclidean')
        nn.fit(control_pscore[['pscore']].values)
        
        distances, indices = nn.kneighbors(treated_pscore[['pscore']].values)
        matched_control_units = control_pscore.iloc[indices.flatten()].index.values
        
        # DID
        treated_pre_vals = df[(df['unit'].isin(newly_treated)) & (df['time'] == t-1)]['Y'].values
        treated_post_vals = df[(df['unit'].isin(newly_treated)) & (df['time'] == t)]['Y'].values
        control_pre_vals = df[(df['unit'].isin(matched_control_units)) & (df['time'] == t-1)]['Y'].values
        control_post_vals = df[(df['unit'].isin(matched_control_units)) & (df['time'] == t)]['Y'].values
        
        if len(treated_pre_vals) == 0 or len(control_pre_vals) == 0:
            continue
        
        did_t = (treated_post_vals - treated_pre_vals).mean() - (control_post_vals - control_pre_vals).mean()
        
        period_att.append({
            'time': t,
            'ATT': did_t,
            'n_treated': len(newly_treated),
            'n_control': len(matched_control_units)
        })
    
    if len(period_att) == 0:
        return np.nan, np.nan
    
    weights = np.array([r['n_treated'] for r in period_att])
    att_weighted = np.average([r['ATT'] for r in period_att], weights=weights)
    se_pooled = np.std([r['ATT'] for r in period_att]) / np.sqrt(len(period_att))
    
    return att_weighted, se_pooled


def estimate_callaway_santanna(df):
    """
    Callaway & Sant'Anna (2021) 估计量
    手动实现：组别-时间 ATT
    """
    results = []
    
    # 从未处理组
    never_treated = df[df['cohort'] == 0]['unit'].unique()
    
    for cohort in [1, 2, 3]:
        g_time = treatment_times[cohort]
        treated_units = df[df['cohort'] == cohort]['unit'].unique()
        
        if len(treated_units) == 0:
            continue
        
        for t in range(1, df['time'].max() + 1):
            if t < g_time:
                continue  # 处理前不估计
            
            # 处理组：g_time 期接受处理的单位
            # 控制组：从未处理组
            treated_pre = df[(df['unit'].isin(treated_units)) & (df['time'] == g_time - 1)]['Y'].values
            treated_post = df[(df['unit'].isin(treated_units)) & (df['time'] == t)]['Y'].values
            
            control_pre = df[(df['unit'].isin(never_treated)) & (df['time'] == g_time - 1)]['Y'].values
            control_post = df[(df['unit'].isin(never_treated)) & (df['time'] == t)]['Y'].values
            
            if len(treated_pre) == 0 or len(control_pre) == 0:
                continue
            
            att_gt = (treated_post - treated_pre).mean() - (control_post - control_pre).mean()
            
            results.append({
                'cohort': cohort,
                'g_time': g_time,
                'time': t,
                'rel_time': t - g_time,
                'ATT_gt': att_gt,
                'n_treated': len(treated_units),
                'n_control': len(never_treated)
            })
    
    if len(results) == 0:
        return np.nan, np.nan, results
    
    # 聚合为事件时间
    event_study = {}
    for r in results:
        rt = r['rel_time']
        if rt not in event_study:
            event_study[rt] = []
        event_study[rt].append(r['ATT_gt'])
    
    # 简单平均
    att_overall = np.mean([r['ATT_gt'] for r in results])
    se_overall = np.std([r['ATT_gt'] for r in results]) / np.sqrt(len(results))
    
    return att_overall, se_overall, results


def estimate_sun_abraham(df):
    """
    Sun & Abraham (2021) 估计量
    交互加权估计量
    """
    results = []
    
    never_treated = df[df['cohort'] == 0]['unit'].unique()
    
    for cohort in [1, 2, 3]:
        g_time = treatment_times[cohort]
        treated_units = df[df['cohort'] == cohort]['unit'].unique()
        
        if len(treated_units) == 0:
            continue
        
        # 对每个相对时间估计 cohort-specific ATT
        max_rel = df['time'].max() - g_time
        min_rel = 1 - g_time
        
        for rel_t in range(min_rel, max_rel + 1):
            if rel_t == -1:
                continue  # 基准期
            
            t = g_time + rel_t
            if t < 1 or t > df['time'].max():
                continue
            
            if t < g_time:
                # 处理前：使用从未处理组
                treated_vals = df[(df['unit'].isin(treated_units)) & (df['time'] == t)]['Y'].values
                control_vals = df[(df['unit'].isin(never_treated)) & (df['time'] == t)]['Y'].values
                base_treated = df[(df['unit'].isin(treated_units)) & (df['time'] == g_time - 1)]['Y'].values
                base_control = df[(df['unit'].isin(never_treated)) & (df['time'] == g_time - 1)]['Y'].values
                
                if len(treated_vals) == 0 or len(control_vals) == 0:
                    continue
                
                # 事件研究系数：相对于基期的差异
                coeff = (treated_vals - base_treated).mean() - (control_vals - base_control).mean()
            else:
                # 处理后
                treated_vals = df[(df['unit'].isin(treated_units)) & (df['time'] == t)]['Y'].values
                control_vals = df[(df['unit'].isin(never_treated)) & (df['time'] == t)]['Y'].values
                base_treated = df[(df['unit'].isin(treated_units)) & (df['time'] == g_time - 1)]['Y'].values
                base_control = df[(df['unit'].isin(never_treated)) & (df['time'] == g_time - 1)]['Y'].values
                
                if len(treated_vals) == 0 or len(control_vals) == 0:
                    continue
                
                coeff = (treated_vals - base_treated).mean() - (control_vals - base_control).mean()
            
            results.append({
                'cohort': cohort,
                'rel_time': rel_t,
                'time': t,
                'coeff': coeff,
                'n_treated': len(treated_units)
            })
    
    if len(results) == 0:
        return np.nan, np.nan, results
    
    # 聚合
    att_overall = np.mean([r['coeff'] for r in results if r['rel_time'] >= 0])
    se_overall = np.std([r['coeff'] for r in results if r['rel_time'] >= 0]) / np.sqrt(len([r for r in results if r['rel_time'] >= 0]))
    
    return att_overall, se_overall, results


def estimate_borusyak_jaravel_spiess(df):
    """
    Borusyak, Jaravel & Spiess (2024) 插补估计量
    使用未处理观测预测反事实
    """
    # 步骤1：使用未处理观测估计 outcome 模型
    untreated = df[df['D'] == 0].copy()
    
    if len(untreated) < 10:
        return np.nan, np.nan
    
    # 固定效应模型：Y_it = alpha_i + lambda_t + beta * X_i + epsilon
    # 使用去均值
    unit_fe = untreated.groupby('unit')['Y'].mean().to_dict()
    time_fe = untreated.groupby('time')['Y'].mean().to_dict()
    grand_mean = untreated['Y'].mean()
    
    # 步骤2：预测处理单位的反事实
    treated = df[df['D'] == 1].copy()
    
    if len(treated) == 0:
        return np.nan, np.nan
    
    treated['Y0_hat'] = treated.apply(
        lambda row: unit_fe.get(row['unit'], grand_mean) + 
                    time_fe.get(row['time'], grand_mean) - grand_mean, axis=1)
    
    # 步骤3：计算 ATT
    treated['tau_hat'] = treated['Y'] - treated['Y0_hat']
    att = treated['tau_hat'].mean()
    
    # 标准误（bootstrap 简化版）
    se = treated['tau_hat'].std() / np.sqrt(len(treated))
    
    return att, se


# ============================================================
# 3. Monte Carlo 模拟
# ============================================================

def run_single_simulation(scenario='A', N=600, T=12, seed=None):
    """
    运行单次模拟，返回所有估计结果
    """
    # 生成数据
    dgp_funcs = {
        'A': generate_dgp_scenario_a,
        'B': generate_dgp_scenario_b,
        'C': generate_dgp_scenario_c,
        'D': generate_dgp_scenario_d
    }
    
    df, info = dgp_funcs[scenario](N=N, T=T, seed=seed)
    
    results = {'scenario': scenario, 'seed': seed}
    
    # TWFE
    try:
        beta_twfe, se_twfe = estimate_twfe(df)
        results['TWFE'] = beta_twfe
        results['TWFE_se'] = se_twfe
    except:
        results['TWFE'] = np.nan
        results['TWFE_se'] = np.nan
    
    # 同期 PSM-DID
    try:
        att_concurrent, se_concurrent = estimate_concurrent_psm_did(df)
        results['Concurrent_PSM'] = att_concurrent
        results['Concurrent_PSM_se'] = se_concurrent
    except:
        results['Concurrent_PSM'] = np.nan
        results['Concurrent_PSM_se'] = np.nan
    
    # 滚动 PSM-DID
    try:
        att_rolling, se_rolling = estimate_rolling_psm_did(df)
        results['Rolling_PSM'] = att_rolling
        results['Rolling_PSM_se'] = se_rolling
    except:
        results['Rolling_PSM'] = np.nan
        results['Rolling_PSM_se'] = np.nan
    
    # Callaway-Sant'Anna
    try:
        att_cs, se_cs, cs_details = estimate_callaway_santanna(df)
        results['CS'] = att_cs
        results['CS_se'] = se_cs
        results['CS_details'] = cs_details
    except:
        results['CS'] = np.nan
        results['CS_se'] = np.nan
        results['CS_details'] = []
    
    # Sun-Abraham
    try:
        att_sa, se_sa, sa_details = estimate_sun_abraham(df)
        results['SA'] = att_sa
        results['SA_se'] = se_sa
        results['SA_details'] = sa_details
    except:
        results['SA'] = np.nan
        results['SA_se'] = np.nan
        results['SA_details'] = []
    
    # Borusyak-Jaravel-Spiess
    try:
        att_bjs, se_bjs = estimate_borusyak_jaravel_spiess(df)
        results['BJS'] = att_bjs
        results['BJS_se'] = se_bjs
    except:
        results['BJS'] = np.nan
        results['BJS_se'] = np.nan
    
    # 真实 ATT
    if scenario == 'D':
        # 对于场景 D，计算加权平均真实 ATT
        true_att = info['tau_true']
        if len(true_att) > 0:
            results['tau_true'] = np.mean(list(true_att.values()))
        else:
            results['tau_true'] = np.nan
    else:
        results['tau_true'] = info['tau_true']
    
    return results, df, info


def run_monte_carlo(scenario='A', n_iterations=200, N=600, T=12):
    """
    运行 Monte Carlo 模拟
    """
    print(f"运行 Monte Carlo 模拟 - 场景 {scenario} ({n_iterations} 次)")
    start_time = time.time()
    
    all_results = []
    cs_event_studies = []
    sa_event_studies = []
    
    for i in range(n_iterations):
        if (i + 1) % 50 == 0:
            elapsed = time.time() - start_time
            print(f"  进度: {i+1}/{n_iterations} (耗时: {elapsed:.1f}s)")
        
        seed = 20260628 + i * 100 + (ord(scenario) - ord('A')) * 10000
        results, df, info = run_single_simulation(scenario=scenario, N=N, T=T, seed=seed)
        all_results.append(results)
        
        # 收集事件研究细节
        if 'CS_details' in results and len(results['CS_details']) > 0:
            cs_event_studies.append(results['CS_details'])
        if 'SA_details' in results and len(results['SA_details']) > 0:
            sa_event_studies.append(results['SA_details'])
    
    # 汇总结果
    summary = summarize_results(all_results, scenario)
    summary['cs_event_studies'] = cs_event_studies
    summary['sa_event_studies'] = sa_event_studies
    
    elapsed = time.time() - start_time
    print(f"  完成! 总耗时: {elapsed:.1f}s")
    
    return summary, all_results


def summarize_results(all_results, scenario):
    """
    汇总 Monte Carlo 结果
    """
    methods = ['TWFE', 'Concurrent_PSM', 'Rolling_PSM', 'CS', 'SA', 'BJS']
    
    # 真实值
    tau_true = np.mean([r['tau_true'] for r in all_results if not np.isnan(r.get('tau_true', np.nan))])
    
    summary = {
        'scenario': scenario,
        'tau_true': tau_true,
        'n_iterations': len(all_results)
    }
    
    for method in methods:
        estimates = [r[method] for r in all_results if method in r and not np.isnan(r[method])]
        ses = [r[f'{method}_se'] for r in all_results if f'{method}_se' in r and not np.isnan(r[f'{method}_se'])]
        
        if len(estimates) == 0:
            continue
        
        bias = np.mean(estimates) - tau_true
        rmse = np.sqrt(np.mean((np.array(estimates) - tau_true) ** 2))
        mae = np.median(np.abs(np.array(estimates) - tau_true))
        mc_std = np.std(estimates)
        mean_se = np.mean(ses) if len(ses) > 0 else np.nan
        
        # 覆盖率（假设正态近似）
        coverage = 0
        for r in all_results:
            if method in r and f'{method}_se' in r:
                est = r[method]
                se = r[f'{method}_se']
                if not np.isnan(est) and not np.isnan(se):
                    ci_low = est - 1.96 * se
                    ci_high = est + 1.96 * se
                    if ci_low <= tau_true <= ci_high:
                        coverage += 1
        
        n_valid = len([r for r in all_results if method in r and not np.isnan(r[method]) and f'{method}_se' in r and not np.isnan(r[f'{method}_se'])])
        coverage_rate = coverage / n_valid if n_valid > 0 else np.nan
        
        summary[method] = {
            'bias': bias,
            'rmse': rmse,
            'mae': mae,
            'mc_std': mc_std,
            'mean_se': mean_se,
            'coverage': coverage_rate,
            'n_valid': n_valid
        }
    
    return summary


# ============================================================
# 4. 可视化
# ============================================================

def plot_event_study(cs_event_studies, sa_event_studies, scenario, tau_true=None):
    """
    绘制事件研究图
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # CS 事件研究
    ax = axes[0]
    all_rel_times = {}
    for study in cs_event_studies:
        for r in study:
            rt = r['rel_time']
            if rt not in all_rel_times:
                all_rel_times[rt] = []
            all_rel_times[rt].append(r['ATT_gt'])
    
    if len(all_rel_times) > 0:
        rel_times = sorted(all_rel_times.keys())
        means = [np.mean(all_rel_times[rt]) for rt in rel_times]
        sds = [np.std(all_rel_times[rt]) / np.sqrt(len(all_rel_times[rt])) for rt in rel_times]
        
        ax.errorbar(rel_times, means, yerr=1.96*np.array(sds), fmt='o-', capsize=5, 
                    color='steelblue', ecolor='gray', markersize=6)
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        if tau_true is not None and not np.isnan(tau_true):
            ax.axhline(y=tau_true, color='red', linestyle=':', alpha=0.7, label=f'True ATT={tau_true:.2f}')
        ax.axvline(x=-0.5, color='black', linestyle='-', alpha=0.3)
        ax.set_xlabel('相对时间 (Event Time)')
        ax.set_ylabel('ATT(g,t)')
        ax.set_title(f'Callaway-Sant\'Anna 事件研究 - 场景 {scenario}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # SA 事件研究
    ax = axes[1]
    all_rel_times = {}
    for study in sa_event_studies:
        for r in study:
            rt = r['rel_time']
            if rt not in all_rel_times:
                all_rel_times[rt] = []
            all_rel_times[rt].append(r['coeff'])
    
    if len(all_rel_times) > 0:
        rel_times = sorted(all_rel_times.keys())
        means = [np.mean(all_rel_times[rt]) for rt in rel_times]
        sds = [np.std(all_rel_times[rt]) / np.sqrt(len(all_rel_times[rt])) for rt in rel_times]
        
        ax.errorbar(rel_times, means, yerr=1.96*np.array(sds), fmt='s-', capsize=5,
                    color='darkgreen', ecolor='gray', markersize=6)
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        if tau_true is not None and not np.isnan(tau_true):
            ax.axhline(y=tau_true, color='red', linestyle=':', alpha=0.7, label=f'True ATT={tau_true:.2f}')
        ax.axvline(x=-0.5, color='black', linestyle='-', alpha=0.3)
        ax.set_xlabel('相对时间 (Event Time)')
        ax.set_ylabel('系数')
        ax.set_title(f'Sun-Abraham 事件研究 - 场景 {scenario}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f'event_study_scenario_{scenario}.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  事件研究图已保存: event_study_scenario_{scenario}.png")


def plot_bias_variance_tradeoff(summaries):
    """
    绘制偏误-方差权衡图
    """
    methods = ['TWFE', 'Concurrent_PSM', 'Rolling_PSM', 'CS', 'SA', 'BJS']
    method_labels = ['TWFE', '同期 PSM-DID', '滚动 PSM-DID', 'CS (2021)', 'SA (2021)', 'BJS (2024)']
    colors = ['red', 'orange', 'gold', 'green', 'blue', 'purple']
    markers = ['o', 's', '^', 'D', 'v', '<']
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # 图1：偏误 vs 方差（按场景）
    ax = axes[0]
    for scenario in ['A', 'B', 'C', 'D']:
        if scenario not in summaries:
            continue
        s = summaries[scenario]
        for i, method in enumerate(methods):
            if method not in s:
                continue
            bias = abs(s[method]['bias'])
            variance = s[method]['mc_std'] ** 2
            ax.scatter(variance, bias, c=colors[i], marker=markers[i], s=100, 
                      label=f'{method_labels[i]}' if scenario == 'A' else '', alpha=0.7)
            ax.annotate(scenario, (variance, bias), fontsize=8, alpha=0.7)
    
    ax.set_xlabel('方差 (MC Std²)')
    ax.set_ylabel('|偏误|')
    ax.set_title('偏误-方差权衡 (各场景)')
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # 图2：RMSE 比较
    ax = axes[1]
    x = np.arange(len(methods))
    width = 0.2
    
    for j, scenario in enumerate(['A', 'B', 'C', 'D']):
        if scenario not in summaries:
            continue
        s = summaries[scenario]
        rmse_values = []
        for method in methods:
            if method in s:
                rmse_values.append(s[method]['rmse'])
            else:
                rmse_values.append(0)
        ax.bar(x + j * width - 1.5 * width, rmse_values, width, label=f'场景 {scenario}', alpha=0.8)
    
    ax.set_xticks(x)
    ax.set_xticklabels(method_labels, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('RMSE')
    ax.set_title('RMSE 比较 (各场景 × 各方法)')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'bias_variance_tradeoff.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  偏误-方差权衡图已保存: bias_variance_tradeoff.png")


def plot_coverage_heatmap(summaries):
    """
    绘制覆盖率热力图
    """
    methods = ['TWFE', 'Concurrent_PSM', 'Rolling_PSM', 'CS', 'SA', 'BJS']
    method_labels = ['TWFE', '同期 PSM-DID', '滚动 PSM-DID', 'CS (2021)', 'SA (2021)', 'BJS (2024)']
    scenarios = ['A', 'B', 'C', 'D']
    
    coverage_data = []
    for scenario in scenarios:
        if scenario not in summaries:
            continue
        row = []
        for method in methods:
            if method in summaries[scenario]:
                row.append(summaries[scenario][method]['coverage'])
            else:
                row.append(np.nan)
        coverage_data.append(row)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(coverage_data, cmap='RdYlGn', vmin=0.7, vmax=1.0, aspect='auto')
    
    ax.set_xticks(np.arange(len(methods)))
    ax.set_yticks(np.arange(len(scenarios)))
    ax.set_xticklabels(method_labels, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels([f'场景 {s}' for s in scenarios])
    
    # 添加数值标签
    for i in range(len(scenarios)):
        for j in range(len(methods)):
            val = coverage_data[i][j]
            if not np.isnan(val):
                text_color = 'white' if val < 0.85 else 'black'
                ax.text(j, i, f'{val:.3f}', ha='center', va='center', color=text_color, fontsize=9)
    
    ax.set_title('95% 置信区间覆盖率')
    plt.colorbar(im, ax=ax, label='覆盖率')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'coverage_heatmap.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  覆盖率热力图已保存: coverage_heatmap.png")


def create_summary_table(summaries):
    """
    创建汇总表格
    """
    methods = ['TWFE', 'Concurrent_PSM', 'Rolling_PSM', 'CS', 'SA', 'BJS']
    method_labels = ['TWFE', '同期 PSM-DID', '滚动 PSM-DID', 'CS (2021)', 'SA (2021)', 'BJS (2024)']
    
    for scenario in ['A', 'B', 'C', 'D']:
        if scenario not in summaries:
            continue
        s = summaries[scenario]
        
        print(f"\n{'='*80}")
        print(f"场景 {scenario}: {s.get('description', '')}")
        print(f"真实 ATT: {s['tau_true']:.4f}")
        print(f"模拟次数: {s['n_iterations']}")
        print(f"{'='*80}")
        print(f"{'方法':<20} {'偏误':>10} {'RMSE':>10} {'MAE':>10} {'MC Std':>10} {'平均 SE':>10} {'覆盖率':>10} {'有效N':>8}")
        print(f"{'-'*88}")
        
        for i, method in enumerate(methods):
            if method not in s:
                continue
            m = s[method]
            print(f"{method_labels[i]:<20} {m['bias']:>10.4f} {m['rmse']:>10.4f} {m['mae']:>10.4f} "
                  f"{m['mc_std']:>10.4f} {m['mean_se']:>10.4f} {m['coverage']:>10.3f} {m['n_valid']:>8}")
    
    # 保存为 CSV
    rows = []
    for scenario in ['A', 'B', 'C', 'D']:
        if scenario not in summaries:
            continue
        s = summaries[scenario]
        for i, method in enumerate(methods):
            if method not in s:
                continue
            m = s[method]
            rows.append({
                'Scenario': scenario,
                'Method': method_labels[i],
                'Bias': m['bias'],
                'RMSE': m['rmse'],
                'MAE': m['mae'],
                'MC_Std': m['mc_std'],
                'Mean_SE': m['mean_se'],
                'Coverage': m['coverage'],
                'N_Valid': m['n_valid']
            })
    
    df_table = pd.DataFrame(rows)
    df_table.to_csv(os.path.join(OUTPUT_DIR, 'simulation_results.csv'), index=False)
    print(f"\n结果已保存至: simulation_results.csv")


# ============================================================
# 5. 主程序
# ============================================================

def main():
    """
    主程序：运行所有场景的 Monte Carlo 模拟并生成图表
    """
    print("=" * 60)
    print("作业1：交错处理、匹配策略与 Monte Carlo 验证")
    print("=" * 60)
    
    # 模拟参数
    N = 600
    T = 12
    N_ITERATIONS = 200  # 完整模拟建议 1000+，这里用 200 演示
    
    print(f"\n模拟参数: N={N}, T={T}, 迭代次数={N_ITERATIONS}")
    
    summaries = {}
    
    # 运行各场景
    for scenario in ['A', 'B', 'C', 'D']:
        print(f"\n{'='*60}")
        summary, all_results = run_monte_carlo(scenario=scenario, n_iterations=N_ITERATIONS, N=N, T=T)
        summaries[scenario] = summary
        
        # 绘制事件研究图
        tau_true = summary['tau_true']
        plot_event_study(summary.get('cs_event_studies', []), 
                        summary.get('sa_event_studies', []), 
                        scenario, tau_true)
    
    # 绘制汇总图
    print(f"\n{'='*60}")
    print("生成汇总图表...")
    
    plot_bias_variance_tradeoff(summaries)
    plot_coverage_heatmap(summaries)
    create_summary_table(summaries)
    
    print(f"\n{'='*60}")
    print("所有模拟完成！")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()


