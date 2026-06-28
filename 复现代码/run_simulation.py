"""
作业1：交错处理、匹配策略与 Monte Carlo 验证
=============================================
经济与商务实证研究方法 — 2026 春季学期

高效版模拟代码 - 一键生成所有表格和图形
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
import warnings, os, time, json
warnings.filterwarnings('ignore')

np.random.seed(20260628)
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 1. DGP 设计
# ============================================================

def generate_dgp(scenario='A', N=600, T=12, seed=None):
    """统一 DGP 生成函数"""
    if seed is not None:
        np.random.seed(seed)
    
    alpha_i = np.random.normal(0, 1, N)
    X1_i = np.random.normal(0, 1, N)
    X2_i = np.random.binomial(1, 0.5, N)
    lambda_t = np.sin(np.linspace(0, 2*np.pi, T)) * 0.5
    
    # 处理分配
    if scenario == 'A':
        # 随机分配
        cohort_probs = np.array([0.2, 0.2, 0.2, 0.4])
        cohort_assignment = np.random.choice([1, 2, 3, 0], size=N, p=cohort_probs)
    elif scenario == 'B':
        # 基于协变量
        treat_prob = expit(0.3 + 0.6 * X1_i + 0.8 * X2_i)
        ever_treated = np.random.binomial(1, treat_prob)
        cohort_assignment = np.zeros(N, dtype=int)
        for i in range(N):
            if ever_treated[i]:
                g_prob = expit(-0.5 + 0.3 * X1_i[i])
                cohort_assignment[i] = 1 if g_prob < 0.33 else (2 if g_prob < 0.66 else 3)
    elif scenario == 'C':
        # 存在不可观测时变混淆
        U = np.random.normal(0, 1, (N, T))
        treat_prob = expit(0.3 + 0.5 * X1_i + 0.5 * X2_i + 0.8 * U[:, 0])
        ever_treated = np.random.binomial(1, treat_prob)
        cohort_assignment = np.zeros(N, dtype=int)
        for i in range(N):
            if ever_treated[i]:
                g_prob = expit(-0.3 + 0.2 * X1_i[i] + 0.5 * U[i, 0])
                cohort_assignment[i] = 1 if g_prob < 0.33 else (2 if g_prob < 0.66 else 3)
    else:  # D
        ever_treated = np.random.binomial(1, 0.6, N)
        cohort_assignment = np.zeros(N, dtype=int)
        for i in range(N):
            if ever_treated[i]:
                g_prob = np.random.uniform(0, 1)
                cohort_assignment[i] = 1 if g_prob < 0.33 else (2 if g_prob < 0.66 else 3)

    
    treatment_times = {1: 4, 2: 7, 3: 10, 0: np.inf}
    G_i = np.array([treatment_times[c] for c in cohort_assignment])
    
    # 生成结果
    Y0 = np.zeros((N, T))
    Y = np.zeros((N, T))
    D = np.zeros((N, T), dtype=int)
    
    tau = 1.5
    tau_cohort = {
        1: lambda k: 2.0 * np.exp(-0.3 * max(0, k)),
        2: lambda k: 1.5 * np.exp(-0.15 * max(0, k)),
        3: lambda k: 1.0 * np.exp(-0.05 * max(0, k)),
    }
    
    for t in range(T):
        if scenario == 'C':
            Y0[:, t] = alpha_i + 0.3 * X1_i + 0.5 * X2_i + lambda_t[t] + 0.8 * U[:, t] + np.random.normal(0, 0.5, N)
        else:
            Y0[:, t] = alpha_i + 0.3 * X1_i + 0.5 * X2_i + lambda_t[t] + np.random.normal(0, 0.5, N)
    
    for i in range(N):
        for t in range(T):
            D[i, t] = 1 if t >= G_i[i] else 0
            if D[i, t] == 1:
                if scenario == 'D':
                    k = t - int(G_i[i])
                    cohort = cohort_assignment[i]
                    Y[i, t] = Y0[i, t] + tau_cohort[cohort](k)
                else:
                    Y[i, t] = Y0[i, t] + tau
            else:
                Y[i, t] = Y0[i, t]
    
    # 构建面板数据（向量化）
    units = np.repeat(np.arange(N), T)
    times = np.tile(np.arange(T), N)
    Y_flat = Y.flatten()
    D_flat = D.flatten()
    G_flat = np.repeat(G_i, T)
    cohort_flat = np.repeat(cohort_assignment, T)
    X1_flat = np.repeat(X1_i, T)
    X2_flat = np.repeat(X2_i, T)
    
    df = pd.DataFrame({
        'unit': units, 'time': times, 'Y': Y_flat, 'D': D_flat,
        'G': G_flat, 'cohort': cohort_flat, 'X1': X1_flat, 'X2': X2_flat
    })
    df['post'] = (df['time'] >= df['G']).astype(int)
    df['rel_time'] = np.where(df['G'] != np.inf, df['time'] - df['G'], np.nan)
    
    # 真实 ATT
    if scenario == 'D':
        true_att_vals = []
        for cohort in [1, 2, 3]:
            mask = cohort_assignment == cohort
            g = treatment_times[cohort]
            for t in range(g, T):
                k = t - g
                true_att_vals.append(tau_cohort[cohort](k))
        tau_true = np.mean(true_att_vals) if true_att_vals else np.nan
    else:
        tau_true = tau
    
    return df, tau_true, cohort_assignment, G_i


# ============================================================
# 2. 估计方法
# ============================================================

def estimate_twfe(df):
    """TWFE"""
    unit_means = df.groupby('unit')[['Y', 'D']].transform('mean')
    time_means = df.groupby('time')[['Y', 'D']].transform('mean')
    grand_mean_Y = df['Y'].mean()
    grand_mean_D = df['D'].mean()
    Y_dm = df['Y'] - unit_means['Y'] - time_means['Y'] + grand_mean_Y
    D_dm = df['D'] - unit_means['D'] - time_means['D'] + grand_mean_D
    beta = np.sum(Y_dm * D_dm) / np.sum(D_dm ** 2)
    residuals = Y_dm - beta * D_dm
    sigma2 = np.sum(residuals ** 2) / (len(residuals) - 2)
    se = np.sqrt(sigma2 / np.sum(D_dm ** 2))
    return beta, se


def estimate_concurrent_psm_did(df):
    """同期 PSM-DID"""
    treatment_times = {1: 4, 2: 7, 3: 10}
    results = []
    
    for cohort in [1, 2, 3]:
        g_time = treatment_times[cohort]
        cohort_units = df[df['cohort'] == cohort]['unit'].unique()
        if len(cohort_units) == 0:
            continue
        
        control_units = df[(df['time'] == g_time - 1) & 
                          ((df['G'] > g_time) | (df['G'] == np.inf))]['unit'].unique()
        if len(control_units) == 0:
            continue
        
        pre_df = df[df['time'] == g_time - 1]
        pre_treated = pre_df[pre_df['unit'].isin(cohort_units)]
        pre_control = pre_df[pre_df['unit'].isin(control_units)]
        
        if len(pre_treated) < 2 or len(pre_control) < 2:
            continue
        
        X_match = pd.concat([pre_treated, pre_control])
        y_match = np.concatenate([np.ones(len(pre_treated)), np.zeros(len(pre_control))])
        
        try:
            logit = LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000)
            logit.fit(X_match[['X1', 'X2']], y_match)
            X_match['pscore'] = logit.predict_proba(X_match[['X1', 'X2']])[:, 1]
        except:
            continue
        
        t_ps = X_match[X_match['unit'].isin(cohort_units)][['unit', 'pscore']].drop_duplicates('unit')
        c_ps = X_match[X_match['unit'].isin(control_units)][['unit', 'pscore']].drop_duplicates('unit')
        
        if len(t_ps) == 0 or len(c_ps) == 0:
            continue
        
        nn = NearestNeighbors(n_neighbors=1, metric='euclidean')
        nn.fit(c_ps[['pscore']].values)
        _, indices = nn.kneighbors(t_ps[['pscore']].values)
        matched_controls = c_ps.iloc[indices.flatten()].index.values
        
        tp = df[(df['unit'].isin(cohort_units)) & (df['time'] == g_time)]['Y'].values
        tpre = df[(df['unit'].isin(cohort_units)) & (df['time'] == g_time - 1)]['Y'].values
        cp = df[(df['unit'].isin(matched_controls)) & (df['time'] == g_time)]['Y'].values
        cpre = df[(df['unit'].isin(matched_controls)) & (df['time'] == g_time - 1)]['Y'].values
        
        if len(tp) == 0 or len(cp) == 0:
            continue
        
        att = (tp - tpre).mean() - (cp - cpre).mean()
        se = np.sqrt(np.var(tp - tpre)/len(tp) + np.var(cp - cpre)/len(cp))
        results.append({'ATT': att, 'SE': se, 'n': len(cohort_units)})
    
    if len(results) == 0:
        return np.nan, np.nan
    w = np.array([r['n'] for r in results])
    att = np.average([r['ATT'] for r in results], weights=w)
    se = np.sqrt(np.average([r['SE']**2 for r in results], weights=w))
    return att, se


def estimate_rolling_psm_did(df):
    """滚动 PSM-DID"""
    T = int(df['time'].max())
    results = []
    
    for t in range(2, T + 1):
        newly = df[(df['time'] == t) & (df['D'] == 1) & (df['time'] == df['G'])]['unit'].unique()
        if len(newly) < 2:
            continue
        
        controls = df[(df['time'] == t) & (df['D'] == 0)]['unit'].unique()
        if len(controls) < 2:
            continue
        
        pre_df = df[df['time'] == t - 1]
        pre_t = pre_df[pre_df['unit'].isin(newly)]
        pre_c = pre_df[pre_df['unit'].isin(controls)]
        
        if len(pre_t) < 2 or len(pre_c) < 2:
            continue
        
        Xm = pd.concat([pre_t, pre_c])
        ym = np.concatenate([np.ones(len(pre_t)), np.zeros(len(pre_c))])
        
        try:
            logit = LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000)
            logit.fit(Xm[['X1', 'X2']], ym)
            Xm['pscore'] = logit.predict_proba(Xm[['X1', 'X2']])[:, 1]
        except:
            continue
        
        t_ps = Xm[Xm['unit'].isin(newly)][['unit', 'pscore']].drop_duplicates('unit')
        c_ps = Xm[Xm['unit'].isin(controls)][['unit', 'pscore']].drop_duplicates('unit')
        
        if len(t_ps) == 0 or len(c_ps) == 0:
            continue
        
        nn = NearestNeighbors(n_neighbors=1, metric='euclidean')
        nn.fit(c_ps[['pscore']].values)
        _, idx = nn.kneighbors(t_ps[['pscore']].values)
        mc = c_ps.iloc[idx.flatten()].index.values
        
        tp = df[(df['unit'].isin(newly)) & (df['time'] == t)]['Y'].values
        tpre = df[(df['unit'].isin(newly)) & (df['time'] == t - 1)]['Y'].values
        cp = df[(df['unit'].isin(mc)) & (df['time'] == t)]['Y'].values
        cpre = df[(df['unit'].isin(mc)) & (df['time'] == t - 1)]['Y'].values
        
        if len(tp) == 0 or len(cp) == 0:
            continue
        
        att_t = (tp - tpre).mean() - (cp - cpre).mean()
        results.append({'ATT': att_t, 'n': len(newly)})
    
    if len(results) == 0:
        return np.nan, np.nan
    w = np.array([r['n'] for r in results])
    att = np.average([r['ATT'] for r in results], weights=w)
    se = np.std([r['ATT'] for r in results]) / np.sqrt(len(results))
    return att, se


def estimate_cs(df):
    """Callaway-Sant'Anna"""
    never = df[df['cohort'] == 0]['unit'].unique()
    treatment_times = {1: 4, 2: 7, 3: 10}
    results = []
    
    for cohort in [1, 2, 3]:
        g = treatment_times[cohort]
        tu = df[df['cohort'] == cohort]['unit'].unique()
        if len(tu) == 0:
            continue
        for t in range(g, int(df['time'].max()) + 1):
            tp = df[(df['unit'].isin(tu)) & (df['time'] == t)]['Y'].values
            tpre = df[(df['unit'].isin(tu)) & (df['time'] == g - 1)]['Y'].values
            cp = df[(df['unit'].isin(never)) & (df['time'] == t)]['Y'].values
            cpre = df[(df['unit'].isin(never)) & (df['time'] == g - 1)]['Y'].values
            if len(tp) == 0 or len(cp) == 0:
                continue
            att_gt = (tp - tpre).mean() - (cp - cpre).mean()
            results.append({'ATT_gt': att_gt, 'rel_time': t - g, 'cohort': cohort, 'time': t})
    
    if len(results) == 0:
        return np.nan, np.nan, []
    att = np.mean([r['ATT_gt'] for r in results])
    se = np.std([r['ATT_gt'] for r in results]) / np.sqrt(len(results))
    return att, se, results


def estimate_sa(df):
    """Sun-Abraham"""
    never = df[df['cohort'] == 0]['unit'].unique()
    treatment_times = {1: 4, 2: 7, 3: 10}
    results = []
    
    for cohort in [1, 2, 3]:
        g = treatment_times[cohort]
        tu = df[df['cohort'] == cohort]['unit'].unique()
        if len(tu) == 0:
            continue
        
        max_t = int(df['time'].max())
        for rel_t in range(1 - g, max_t - g + 1):
            if rel_t == -1:
                continue
            t = g + rel_t
            if t < 1 or t > max_t:
                continue
            
            tv = df[(df['unit'].isin(tu)) & (df['time'] == t)]['Y'].values
            cv = df[(df['unit'].isin(never)) & (df['time'] == t)]['Y'].values
            tb = df[(df['unit'].isin(tu)) & (df['time'] == g - 1)]['Y'].values
            cb = df[(df['unit'].isin(never)) & (df['time'] == g - 1)]['Y'].values
            
            if len(tv) == 0 or len(cv) == 0:
                continue
            coeff = (tv - tb).mean() - (cv - cb).mean()
            results.append({'coeff': coeff, 'rel_time': rel_t, 'cohort': cohort})
    
    if len(results) == 0:
        return np.nan, np.nan, []
    post = [r['coeff'] for r in results if r['rel_time'] >= 0]
    att = np.mean(post) if post else np.nan
    se = np.std(post) / np.sqrt(len(post)) if len(post) > 1 else np.nan
    return att, se, results


def estimate_bjs(df):
    """Borusyak-Jaravel-Spiess"""
    untreated = df[df['D'] == 0]
    if len(untreated) < 10:
        return np.nan, np.nan
    
    unit_fe = untreated.groupby('unit')['Y'].mean()
    time_fe = untreated.groupby('time')['Y'].mean()
    grand_mean = untreated['Y'].mean()
    
    treated = df[df['D'] == 1].copy()
    if len(treated) == 0:
        return np.nan, np.nan
    
    treated['Y0_hat'] = treated['unit'].map(unit_fe).fillna(grand_mean) + \
                        treated['time'].map(time_fe).fillna(grand_mean) - grand_mean
    treated['tau_hat'] = treated['Y'] - treated['Y0_hat']
    att = treated['tau_hat'].mean()
    se = treated['tau_hat'].std() / np.sqrt(len(treated))
    return att, se


# ============================================================
# 3. Monte Carlo 模拟
# ============================================================

def run_single(scenario, N, T, seed):
    df, tau_true, cohort_assignment, G_i = generate_dgp(scenario, N, T, seed)
    results = {'tau_true': tau_true}
    
    for name, func in [('TWFE', estimate_twfe), ('Concurrent_PSM', estimate_concurrent_psm_did),
                       ('Rolling_PSM', estimate_rolling_psm_did)]:
        try:
            est, se = func(df)
            results[name] = est
            results[f'{name}_se'] = se
        except:
            results[name] = np.nan
            results[f'{name}_se'] = np.nan
    
    for name, func in [('CS', estimate_cs), ('SA', estimate_sa)]:
        try:
            est, se, details = func(df)
            results[name] = est
            results[f'{name}_se'] = se
            results[f'{name}_details'] = details
        except:
            results[name] = np.nan
            results[f'{name}_se'] = np.nan
            results[f'{name}_details'] = []
    
    try:
        est, se = estimate_bjs(df)
        results['BJS'] = est
        results['BJS_se'] = se
    except:
        results['BJS'] = np.nan
        results['BJS_se'] = np.nan
    
    return results


def run_monte_carlo(scenario, n_iterations, N=600, T=12):
    print(f"场景 {scenario}: 运行 {n_iterations} 次模拟...")
    t0 = time.time()
    all_results = []
    
    for i in range(n_iterations):
        seed = 20260628 + i * 100 + (ord(scenario) - ord('A')) * 10000
        r = run_single(scenario, N, T, seed)
        all_results.append(r)
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{n_iterations} ({time.time()-t0:.0f}s)")
    
    # 汇总
    methods = ['TWFE', 'Concurrent_PSM', 'Rolling_PSM', 'CS', 'SA', 'BJS']
    tau_true = np.nanmean([r['tau_true'] for r in all_results])
    
    summary = {'scenario': scenario, 'tau_true': tau_true, 'n': n_iterations}
    
    for m in methods:
        ests = [r[m] for r in all_results if m in r and not np.isnan(r.get(m, np.nan))]
        ses = [r[f'{m}_se'] for r in all_results if f'{m}_se' in r and not np.isnan(r.get(f'{m}_se', np.nan))]
        
        if len(ests) == 0:
            continue
        
        bias = np.mean(ests) - tau_true
        rmse = np.sqrt(np.mean((np.array(ests) - tau_true)**2))
        mae = np.median(np.abs(np.array(ests) - tau_true))
        mc_std = np.std(ests)
        mean_se = np.mean(ses) if ses else np.nan
        
        cov = 0
        n_cov = 0
        for r in all_results:
            if m in r and f'{m}_se' in r:
                e, s = r[m], r[f'{m}_se']
                if not np.isnan(e) and not np.isnan(s):
                    if e - 1.96*s <= tau_true <= e + 1.96*s:
                        cov += 1
                    n_cov += 1
        coverage = cov / n_cov if n_cov > 0 else np.nan
        
        summary[m] = {'bias': bias, 'rmse': rmse, 'mae': mae, 'mc_std': mc_std,
                      'mean_se': mean_se, 'coverage': coverage, 'n_valid': len(ests)}
    
    # 收集事件研究数据
    cs_details = []
    sa_details = []
    for r in all_results:
        if 'CS_details' in r and len(r['CS_details']) > 0:
            cs_details.append(r['CS_details'])
        if 'SA_details' in r and len(r['SA_details']) > 0:
            sa_details.append(r['SA_details'])
    
    summary['cs_details'] = cs_details
    summary['sa_details'] = sa_details
    
    print(f"  完成! 耗时: {time.time()-t0:.0f}s")
    return summary, all_results


# ============================================================
# 4. 可视化
# ============================================================

def plot_event_study(cs_details, sa_details, scenario, tau_true, save=True):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # CS
    ax = axes[0]
    rt_dict = {}
    for study in cs_details:
        for r in study:
            rt = r['rel_time']
            if rt not in rt_dict:
                rt_dict[rt] = []
            rt_dict[rt].append(r['ATT_gt'])
    
    if rt_dict:
        rts = sorted(rt_dict.keys())
        means = [np.mean(rt_dict[rt]) for rt in rts]
        sds = [np.std(rt_dict[rt]) / np.sqrt(len(rt_dict[rt])) for rt in rts]
        ax.errorbar(rts, means, yerr=1.96*np.array(sds), fmt='o-', capsize=4, color='steelblue')
        ax.axhline(y=0, color='gray', ls='--', alpha=0.5)
        if not np.isnan(tau_true):
            ax.axhline(y=tau_true, color='red', ls=':', alpha=0.7, label=f'True ATT={tau_true:.2f}')
        ax.axvline(x=-0.5, color='black', alpha=0.3)
        ax.set_xlabel('相对时间'); ax.set_ylabel('ATT')
        ax.set_title(f'CS 事件研究 - 场景 {scenario}')
        ax.legend()
    
    # SA
    ax = axes[1]
    rt_dict = {}
    for study in sa_details:
        for r in study:
            rt = r['rel_time']
            if rt not in rt_dict:
                rt_dict[rt] = []
            rt_dict[rt].append(r['coeff'])
    
    if rt_dict:
        rts = sorted(rt_dict.keys())
        means = [np.mean(rt_dict[rt]) for rt in rts]
        sds = [np.std(rt_dict[rt]) / np.sqrt(len(rt_dict[rt])) for rt in rts]
        ax.errorbar(rts, means, yerr=1.96*np.array(sds), fmt='s-', capsize=4, color='darkgreen')
        ax.axhline(y=0, color='gray', ls='--', alpha=0.5)
        if not np.isnan(tau_true):
            ax.axhline(y=tau_true, color='red', ls=':', alpha=0.7, label=f'True ATT={tau_true:.2f}')
        ax.axvline(x=-0.5, color='black', alpha=0.3)
        ax.set_xlabel('相对时间'); ax.set_ylabel('系数')
        ax.set_title(f'SA 事件研究 - 场景 {scenario}')
        ax.legend()
    
    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(OUTPUT_DIR, f'event_study_scenario_{scenario}.png'), dpi=150)
        plt.close()
    else:
        plt.show()


def plot_bias_variance(summaries):
    """偏误-方差权衡图"""
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = {'TWFE': 'red', 'Concurrent_PSM': 'blue', 'Rolling_PSM': 'cyan',
              'CS': 'green', 'SA': 'orange', 'BJS': 'purple'}
    markers = {'TWFE': 'o', 'Concurrent_PSM': 's', 'Rolling_PSM': '^',
               'CS': 'D', 'SA': 'v', 'BJS': '<'}
    
    for scenario in ['A', 'B', 'C', 'D']:
        s = summaries[scenario]
        for method in ['TWFE', 'Concurrent_PSM', 'Rolling_PSM', 'CS', 'SA', 'BJS']:
            if method in s:
                bias = abs(s[method]['bias'])
                var = s[method]['mc_std']**2
                ax.scatter(var, bias, c=colors[method], marker=markers[method], 
                          s=100, label=f'{method}' if scenario == 'A' else '', alpha=0.7)
                ax.annotate(scenario, (var, bias), fontsize=8, alpha=0.7)
    
    ax.set_xlabel('方差 (MC Std²)'); ax.set_ylabel('|偏误|')
    ax.set_title('偏误-方差权衡')
    ax.legend(loc='upper right', fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'bias_variance_tradeoff.png'), dpi=150)
    plt.close()


def plot_coverage_heatmap(summaries):
    """覆盖率热力图"""
    methods = ['TWFE', 'Concurrent_PSM', 'Rolling_PSM', 'CS', 'SA', 'BJS']
    scenarios = ['A', 'B', 'C', 'D']
    
    data = np.zeros((len(methods), len(scenarios)))
    for j, s in enumerate(scenarios):
        for i, m in enumerate(methods):
            if m in summaries[s]:
                data[i, j] = summaries[s][m]['coverage']
            else:
                data[i, j] = np.nan
    
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(data, cmap='RdYlGn', vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(len(scenarios)))
    ax.set_xticklabels([f'场景 {s}' for s in scenarios])
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods)
    
    for i in range(len(methods)):
        for j in range(len(scenarios)):
            val = data[i, j]
            if not np.isnan(val):
                ax.text(j, i, f'{val:.2f}', ha='center', va='center', 
                       color='white' if val < 0.5 else 'black', fontsize=9)
    
    plt.colorbar(im, label='覆盖率')
    ax.set_title('95% CI 覆盖率')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'coverage_heatmap.png'), dpi=150)
    plt.close()


def print_table(summary):
    """打印结果表格"""
    methods = ['TWFE', 'Concurrent_PSM', 'Rolling_PSM', 'CS', 'SA', 'BJS']
    s = summary['scenario']
    print(f"\n{'='*80}")
    print(f"场景 {s}: {summary.get('description', '')}")
    print(f"真实 ATT: {summary['tau_true']:.4f}")
    print(f"{'='*80}")
    print(f"{'方法':20s} {'偏误':>8s} {'RMSE':>8s} {'MAE':>8s} {'MC Std':>8s} {'Mean SE':>8s} {'覆盖率':>8s}")
    print(f"{'-'*70}")
    for m in methods:
        if m in summary:
            r = summary[m]
            print(f"{m:20s} {r['bias']:8.4f} {r['rmse']:8.4f} {r['mae']:8.4f} {r['mc_std']:8.4f} {r['mean_se']:8.4f} {r['coverage']:8.3f}")
    print()


# ============================================================
# 5. 主程序
# ============================================================

def main():
    N_ITERATIONS = 50  # 减少迭代次数以加快运行
    N = 600
    T = 12
    
    scenario_descriptions = {
        'A': '基准情形：平行趋势成立，存在never-treated，处理效应同质',
        'B': '匹配优势：处理分配与协变量相关，条件平行趋势成立',
        'C': '匹配局限：存在不可观测时变混淆，平行趋势不成立',
        'D': '动态异质性：处理效应随时间衰减，不同cohort效应不同'
    }
    
    all_summaries = {}
    
    for scenario in ['A', 'B', 'C', 'D']:
        print(f"\n{'#'*60}")
        print(f"# 场景 {scenario}: {scenario_descriptions[scenario]}")
        print(f"{'#'*60}")
        
        summary, all_results = run_monte_carlo(scenario, N_ITERATIONS, N, T)
        summary['description'] = scenario_descriptions[scenario]
        all_summaries[scenario] = summary
        
        # 打印表格
        print_table(summary)
        
        # 事件研究图
        if summary['cs_details'] or summary['sa_details']:
            plot_event_study(summary['cs_details'], summary['sa_details'], 
                           scenario, summary['tau_true'])
    
    # 偏误-方差图
    plot_bias_variance(all_summaries)
    
    # 覆盖率热力图
    plot_coverage_heatmap(all_summaries)
    
    # 保存汇总结果
    results_json = {}
    for s, summary in all_summaries.items():
        results_json[s] = {k: v for k, v in summary.items() if k not in ['cs_details', 'sa_details']}
    
    with open(os.path.join(OUTPUT_DIR, 'results_summary.json'), 'w') as f:
        json.dump(results_json, f, indent=2, default=str)
    
    print(f"\n{'='*60}")
    print("所有模拟完成！")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
