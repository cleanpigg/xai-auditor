import sys, os, time, json, urllib.request, math, random, statistics

sys.path.insert(0, os.path.abspath('xai-auditor/src'))
from xai_auditor.models.builtins import BuiltinLogisticRegression
from xai_auditor.explainers.shap_explainer import PermutationShapExplainer
from xai_auditor.metrics.drift import calculate_feature_psi, calculate_wasserstein_distance_1d
from xai_auditor.scoring.dimension_scores import score_drift

def load_all():
    url_wdbc = 'https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data'
    raw_wdbc = urllib.request.urlopen(urllib.request.Request(url_wdbc, headers={'User-Agent': 'Mozilla/5.0'})).read().decode('utf-8').strip()
    lines_wdbc = [l.strip() for l in raw_wdbc.split('\n') if l.strip()]
    X_wdbc = [[float(p) for p in l.split(',')[2:]] for l in lines_wdbc]
    y_wdbc = [1 if l.split(',')[1] == 'M' else 0 for l in lines_wdbc]
    fnames_wdbc = [f'wdbc_{i}' for i in range(30)]

    url_bank = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt'
    raw_bank = urllib.request.urlopen(urllib.request.Request(url_bank, headers={'User-Agent': 'Mozilla/5.0'})).read().decode('utf-8').strip()
    lines_bank = [l.strip() for l in raw_bank.split('\n') if l.strip()]
    X_bank = [[float(p) for p in l.split(',')[:4]] for l in lines_bank]
    y_bank = [int(float(l.split(',')[4])) for l in lines_bank]
    fnames_bank = ['var_wavelet', 'skew_wavelet', 'curt_wavelet', 'entropy_img']

    url_heart = 'https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/heart/heart.dat'
    raw_heart = urllib.request.urlopen(urllib.request.Request(url_heart, headers={'User-Agent': 'Mozilla/5.0'})).read().decode('utf-8').strip()
    lines_heart = [l.strip() for l in raw_heart.split('\n') if l.strip()]
    X_heart = [[float(p) for p in l.split()[:13]] for l in lines_heart]
    y_heart = [0 if int(float(l.split()[13])) == 1 else 1 for l in lines_heart]
    fnames_heart = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']

    return {
        'Banknote': (X_bank, y_bank, fnames_bank),
        'Statlog': (X_heart, y_heart, fnames_heart),
        'WDBC': (X_wdbc, y_wdbc, fnames_wdbc)
    }

print('Loading datasets and fitting models...')
datasets = load_all()

precomputed = {}
for dname, (X, y, fnames) in datasets.items():
    model = BuiltinLogisticRegression().fit(X, y)
    explainer = PermutationShapExplainer(model=model, background_data=X[:50], n_permutations=20, seed=42)
    all_attrs = []
    for row in X:
        exp = explainer.explain_instance(row, feature_names=fnames)
        all_attrs.append([abs(a) for a in exp.attributions])
    precomputed[dname] = {
        'X': X, 'y': y, 'fnames': fnames, 'model': model, 'attrs': all_attrs
    }

def calculate_feature_psi_quantile(baseline_values, monitoring_values, n_bins=4, eps=1e-4):
    if not baseline_values or not monitoring_values:
        return 0.0
    sorted_base = sorted(baseline_values)
    n_base = len(sorted_base)
    edges = []
    for i in range(1, n_bins):
        q = i / n_bins
        idx = int(round(q * (n_base - 1)))
        edges.append(sorted_base[idx])
    
    def get_counts(vals):
        counts = [0] * n_bins
        for v in vals:
            placed = False
            for b, edge in enumerate(edges):
                if v <= edge:
                    counts[b] += 1
                    placed = True
                    break
            if not placed:
                counts[-1] += 1
        return counts
    
    base_counts = get_counts(baseline_values)
    mon_counts = get_counts(monitoring_values)
    
    psi = 0.0
    for b in range(n_bins):
        p_base = max(eps, base_counts[b] / len(baseline_values))
        p_mon = max(eps, mon_counts[b] / len(monitoring_values))
        psi += (p_mon - p_base) * math.log(p_mon / p_base)
    return psi

def percentile(arr, p):
    if not arr: return 0.0
    s = sorted(arr)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c: return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)

def get_iid_split(attrs, seed=42):
    rng = random.Random(seed)
    indices = list(range(len(attrs)))
    rng.shuffle(indices)
    half = len(attrs) // 2
    base = [attrs[i] for i in indices[:half]]
    mon = [attrs[i] for i in indices[half:]]
    return base, mon

def apply_shift(attrs, shift_mult):
    if shift_mult == 0:
        return [list(r) for r in attrs]
    p = len(attrs[0])
    stds = []
    for j in range(p):
        col = [r[j] for r in attrs]
        stds.append(statistics.stdev(col) if len(col) > 1 and statistics.stdev(col) > 1e-8 else 1.0)
    shifted = []
    k_shift = max(1, p // 4)
    for r in attrs:
        new_r = list(r)
        for j in range(k_shift):
            new_r[j] += shift_mult * stds[j]
        shifted.append(new_r)
    return shifted

# Candidate scoring functions
def score_psi_equal_width_max(max_psi):
    return max(35, min(98, round((1.0 - 3.0 * max_psi) * 100)))

def score_psi_quantile_mean(mean_psi):
    return max(35, min(98, round((1.0 - 2.5 * mean_psi) * 100)))

def score_wasserstein_norm(mean_wass, baseline_std_avg):
    # Normalized wasserstein distance
    norm_w = mean_wass / max(1e-6, baseline_std_avg)
    return max(35, min(98, round((1.0 - 1.5 * norm_w) * 100)))

def score_combined_hybrid(mean_psi_quant, mean_wass, baseline_std_avg):
    norm_w = mean_wass / max(1e-6, baseline_std_avg)
    raw = (1.0 - (1.5 * mean_psi_quant + 1.0 * norm_w)) * 100
    return max(35, min(98, round(raw)))

print('\n======================================================================')
print('EXPERIMENT 1 & 7: WINDOW SIZE AND DISCRIMINATIVE ORDERING')
print('======================================================================')
for dname in ['Banknote', 'Statlog', 'WDBC']:
    attrs = precomputed[dname]['attrs']
    p = len(attrs[0])
    base_pool, mon_pool = get_iid_split(attrs, seed=42)
    max_half = len(base_pool)
    windows = [20, 50, 100, 200, 500]
    
    print(f'\n--- Dataset: {dname} (Features: {p}, Half N: {max_half}) ---')
    for w in windows:
        if w > max_half:
            continue
        base_w = base_pool[:w]
        mon_w_a = mon_pool[:w] # No drift
        mon_w_b = apply_shift(mon_pool, 0.5)[:w] # Mild
        mon_w_c = apply_shift(mon_pool, 1.5)[:w] # Moderate
        mon_w_d = apply_shift(mon_pool, 3.0)[:w] # Strong
        
        # Calculate Current Equal Width Max PSI
        def eval_cond(mon_sub):
            psis = [calculate_feature_psi([r[j] for r in base_w], [r[j] for r in mon_sub], n_bins=4) for j in range(p)]
            wasses = [calculate_wasserstein_distance_1d([r[j] for r in base_w], [r[j] for r in mon_sub]) for j in range(p)]
            max_p = max(psis)
            mean_p = statistics.mean(psis)
            mean_w = statistics.mean(wasses)
            sc = score_drift(max_p)
            return max_p, mean_p, mean_w, sc
        
        res_a = eval_cond(mon_w_a)
        res_b = eval_cond(mon_w_b)
        res_c = eval_cond(mon_w_c)
        res_d = eval_cond(mon_w_d)
        
        # Check ordering
        scores = [res_a[3], res_b[3], res_c[3], res_d[3]]
        if scores[0] > scores[1] > scores[2] > scores[3] and min(scores) > 35:
            ord_status = 'PASS (Strict)'
        elif scores[0] >= scores[1] >= scores[2] >= scores[3] and len(set(scores)) > 1:
            ord_status = 'PARTIAL (Weak)'
        elif scores[0] == scores[1] == scores[2] == scores[3] == 35:
            ord_status = 'FAIL (Floor Tied @ 35)'
        else:
            ord_status = 'FAIL (Inverted)'
            
        print(f'W={w:3d} | A(No): {res_a[3]:2d} (mPSI={res_a[0]:.3f}, W={res_a[2]:.4f}) | B(Mild): {res_b[3]:2d} (mPSI={res_b[0]:.3f}, W={res_b[2]:.4f}) | C(Mod): {res_c[3]:2d} (mPSI={res_c[0]:.3f}, W={res_c[2]:.4f}) | D(Str): {res_d[3]:2d} (mPSI={res_d[0]:.3f}, W={res_d[2]:.4f}) | Status: {ord_status}')

print('\n======================================================================')
print('EXPERIMENT 2: BINNING STRATEGY AND BIN COUNTS (Equal-width vs Quantile)')
print('======================================================================')
for dname in ['Banknote', 'WDBC']:
    attrs = precomputed[dname]['attrs']
    p = len(attrs[0])
    base_pool, mon_pool = get_iid_split(attrs, seed=42)
    print(f'\n--- Dataset: {dname} (IID No-Drift vs Strong Drift) ---')
    for w in [20, 50, 100, 200]:
        base_w = base_pool[:w]
        mon_w_iid = mon_pool[:w]
        mon_w_str = apply_shift(mon_pool, 3.0)[:w]
        for n_bins in [2, 4, 5, 10]:
            # Equal width
            eq_iid = [calculate_feature_psi([r[j] for r in base_w], [r[j] for r in mon_w_iid], n_bins=n_bins) for j in range(p)]
            eq_str = [calculate_feature_psi([r[j] for r in base_w], [r[j] for r in mon_w_str], n_bins=n_bins) for j in range(p)]
            # Quantile
            qu_iid = [calculate_feature_psi_quantile([r[j] for r in base_w], [r[j] for r in mon_w_iid], n_bins=n_bins) for j in range(p)]
            qu_str = [calculate_feature_psi_quantile([r[j] for r in base_w], [r[j] for r in mon_w_str], n_bins=n_bins) for j in range(p)]
            
            print(f'W={w:3d}, Bins={n_bins:2d} | EQ-Width: IID Max={max(eq_iid):6.3f}, Str Max={max(eq_str):6.3f} || QUANTILE: IID Max={max(qu_iid):6.3f}, Str Max={max(qu_str):6.3f} | IID Mean={statistics.mean(qu_iid):6.3f}, Str Mean={statistics.mean(qu_str):6.3f}')

print('\n======================================================================')
print('EXPERIMENT 3, 4, 7: AGGREGATION & METRICS DISCRIMINATION')
print('======================================================================')
for dname in ['Banknote', 'Statlog', 'WDBC']:
    attrs = precomputed[dname]['attrs']
    p = len(attrs[0])
    base_pool, mon_pool = get_iid_split(attrs, seed=42)
    base_stds = [statistics.stdev([r[j] for r in base_pool]) for j in range(p)]
    std_avg = statistics.mean(base_stds)
    
    print(f'\n--- Dataset: {dname} (Evaluating W=100 and W=200) ---')
    for w in [50, 100, 200]:
        if w > len(base_pool): continue
        base_w = base_pool[:w]
        conds = [
            ('A(No)', mon_pool[:w]),
            ('B(Mild)', apply_shift(mon_pool, 0.5)[:w]),
            ('C(Mod)', apply_shift(mon_pool, 1.5)[:w]),
            ('D(Str)', apply_shift(mon_pool, 3.0)[:w]),
        ]
        print(f'\nWindow = {w}:')
        for cname, m_sub in conds:
            q_psis = [calculate_feature_psi_quantile([r[j] for r in base_w], [r[j] for r in m_sub], n_bins=4) for j in range(p)]
            wasses = [calculate_wasserstein_distance_1d([r[j] for r in base_w], [r[j] for r in m_sub]) for j in range(p)]
            
            p_max = max(q_psis)
            p_mean = statistics.mean(q_psis)
            p_med = statistics.median(q_psis)
            p_p90 = percentile(q_psis, 90)
            w_mean = statistics.mean(wasses)
            
            sc_current = score_drift(p_max)
            sc_q_mean = score_psi_quantile_mean(p_mean)
            sc_wass = score_wasserstein_norm(w_mean, std_avg)
            sc_hybrid = score_combined_hybrid(p_mean, w_mean, std_avg)
            
            print(f'{cname:8s} | Q-PSI: Max={p_max:.3f}, Mean={p_mean:.3f}, Med={p_med:.3f}, P90={p_p90:.3f} | Wass={w_mean:.4f} | S(Curr)={sc_current:2d}, S(Q-Mean)={sc_q_mean:2d}, S(Wass)={sc_wass:2d}, S(Hyb)={sc_hybrid:2d}')

print('\n======================================================================')
print('EXPERIMENT 5: MONTE CARLO SAMPLE SIZE SENSITIVITY (30 Seeds on IID No-Drift)')
print('======================================================================')
for dname in ['Banknote', 'WDBC']:
    attrs = precomputed[dname]['attrs']
    p = len(attrs[0])
    print(f'\n--- Dataset: {dname} (30 Monte Carlo IID splits) ---')
    for w in [10, 20, 50, 100, 200]:
        eq_max_list = []
        q_mean_list = []
        wass_list = []
        score_curr_list = []
        score_hyb_list = []
        
        for seed in range(30):
            b_pool, m_pool = get_iid_split(attrs, seed=seed * 11 + 7)
            b_w = b_pool[:w]
            m_w = m_pool[:w]
            
            eq_psis = [calculate_feature_psi([r[j] for r in b_w], [r[j] for r in m_w], n_bins=4) for j in range(p)]
            q_psis = [calculate_feature_psi_quantile([r[j] for r in b_w], [r[j] for r in m_w], n_bins=4) for j in range(p)]
            wasses = [calculate_wasserstein_distance_1d([r[j] for r in b_w], [r[j] for r in m_w]) for j in range(p)]
            
            eq_max = max(eq_psis)
            q_mean = statistics.mean(q_psis)
            w_mean = statistics.mean(wasses)
            
            eq_max_list.append(eq_max)
            q_mean_list.append(q_mean)
            wass_list.append(w_mean)
            score_curr_list.append(score_drift(eq_max))
            score_hyb_list.append(score_psi_quantile_mean(q_mean))
            
        print(f'W={w:3d} | Curr Max PSI: {statistics.mean(eq_max_list):.3f} +/- {statistics.stdev(eq_max_list):.3f} | Score(Curr): {statistics.mean(score_curr_list):.1f} +/- {statistics.stdev(score_curr_list):.1f} || Quant Mean PSI: {statistics.mean(q_mean_list):.3f} +/- {statistics.stdev(q_mean_list):.3f} | Score(Hyb): {statistics.mean(score_hyb_list):.1f} +/- {statistics.stdev(score_hyb_list):.1f} | Wass: {statistics.mean(wass_list):.4f} +/- {statistics.stdev(wass_list):.4f}')

print('\n======================================================================')
print('EXPERIMENT 6: FALSE POSITIVE RATE (FPR) UNDER IID NO-DRIFT')
print('======================================================================')
# Strong drift warning defined as Drift Score < 60 (High/Critical Risk) or Max PSI > 0.25 (Standard regulatory threshold for drift)
for dname in ['Banknote', 'Statlog', 'WDBC']:
    attrs = precomputed[dname]['attrs']
    p = len(attrs[0])
    print(f'\n--- Dataset: {dname} FPR across 50 Monte Carlo IID splits ---')
    for w in [20, 50, 100, 200]:
        if w > len(attrs) // 2: continue
        fp_curr = 0
        fp_q_mean = 0
        fp_wass = 0
        fp_hybrid = 0
        
        base_stds = [statistics.stdev([r[j] for r in attrs]) for j in range(p)]
        std_avg = statistics.mean(base_stds)
        
        N_RUNS = 50
        for seed in range(N_RUNS):
            b_pool, m_pool = get_iid_split(attrs, seed=seed * 17 + 3)
            b_w = b_pool[:w]
            m_w = m_pool[:w]
            
            eq_psis = [calculate_feature_psi([r[j] for r in b_w], [r[j] for r in m_w], n_bins=4) for j in range(p)]
            q_psis = [calculate_feature_psi_quantile([r[j] for r in b_w], [r[j] for r in m_w], n_bins=4) for j in range(p)]
            wasses = [calculate_wasserstein_distance_1d([r[j] for r in b_w], [r[j] for r in m_w]) for j in range(p)]
            
            # Current scoring (warning if score < 60)
            if score_drift(max(eq_psis)) < 60:
                fp_curr += 1
            # Quantile mean scoring
            if score_psi_quantile_mean(statistics.mean(q_psis)) < 60:
                fp_q_mean += 1
            # Wasserstein scoring
            if score_wasserstein_norm(statistics.mean(wasses), std_avg) < 60:
                fp_wass += 1
            # Hybrid scoring
            if score_combined_hybrid(statistics.mean(q_psis), statistics.mean(wasses), std_avg) < 60:
                fp_hybrid += 1
                
        print(f'W={w:3d} | Current FPR (Score<60): {fp_curr/N_RUNS*100:5.1f}% | Quantile Mean FPR: {fp_q_mean/N_RUNS*100:5.1f}% | Wass FPR: {fp_wass/N_RUNS*100:5.1f}% | Hybrid FPR: {fp_hybrid/N_RUNS*100:5.1f}%')

print('\n======================================================================')
print('EXPERIMENT 8: FEATURE DIMENSIONALITY SCALING (4 vs 13 vs 30 Features)')
print('======================================================================')
for w in [20, 50, 100]:
    print(f'\nWindow = {w}:')
    for dname, p_count in [('Banknote (p=4)', 4), ('Statlog (p=13)', 13), ('WDBC (p=30)', 30)]:
        attrs = precomputed[dname.split()[0]]['attrs']
        p = len(attrs[0])
        b_pool, m_pool = get_iid_split(attrs, seed=42)
        b_w = b_pool[:w]
        m_w = m_pool[:w]
        eq_psis = [calculate_feature_psi([r[j] for r in b_w], [r[j] for r in m_w], n_bins=4) for j in range(p)]
        q_psis = [calculate_feature_psi_quantile([r[j] for r in b_w], [r[j] for r in m_w], n_bins=4) for j in range(p)]
        print(f'{dname:18s} | Equal-Width Max PSI: {max(eq_psis):6.3f}, Mean PSI: {statistics.mean(eq_psis):6.3f} || Quantile Max PSI: {max(q_psis):6.3f}, Mean PSI: {statistics.mean(q_psis):6.3f}')

print('\n======================================================================')
print('EXPERIMENT 9: ATTRIBUTION DISTRIBUTION SHAPES (Kurtosis, Skewness, Zeros)')
print('======================================================================')
for dname in ['Banknote', 'Statlog', 'WDBC']:
    attrs = precomputed[dname]['attrs']
    p = len(attrs[0])
    # Flatten all attribution values
    flat = [attrs[i][j] for i in range(len(attrs)) for j in range(p)]
    mean_val = statistics.mean(flat)
    var_val = statistics.variance(flat)
    std_val = math.sqrt(var_val)
    # Skewness: m3 / std^3
    m3 = statistics.mean([(x - mean_val)**3 for x in flat])
    skew = m3 / (std_val**3) if std_val > 0 else 0
    # Kurtosis: m4 / std^4 - 3 (excess kurtosis)
    m4 = statistics.mean([(x - mean_val)**4 for x in flat])
    kurt = (m4 / (std_val**4)) - 3.0 if std_val > 0 else 0
    # Zero / near-zero fraction (< 0.05 * std)
    near_zero = sum(1 for x in flat if abs(x) < 0.05 * std_val) / len(flat)
    
    print(f'Dataset: {dname:10s} | Skewness: {skew:6.2f} | Excess Kurtosis: {kurt:7.2f} | Near-Zero Attributions: {near_zero*100:4.1f}%')
