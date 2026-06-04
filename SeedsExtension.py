"""
seed_expander_batch.py
批量扩展所有噪声水平的所有数据文件
"""

import numpy as np
import pandas as pd
import os
from scipy.stats import pearsonr
import warnings
import glob

warnings.filterwarnings('ignore')


# ============================================================================
# ACV
# ============================================================================

class ACVCalculator:

    @staticmethod
    def pearson_corr(x, y):
        with np.errstate(invalid='ignore'):
            corr, _ = pearsonr(x, y)
            return 0.0 if np.isnan(corr) else abs(corr)

    @staticmethod
    def compute_acv(data, rows, cols):
        if len(rows) < 2 or len(cols) < 2:
            return 0.0

        sub = data[np.ix_(rows, cols)]

        row_corr = [
            ACVCalculator.pearson_corr(sub[i], sub[j])
            for i in range(len(rows))
            for j in range(i + 1, len(rows))
        ]

        col_corr = [
            ACVCalculator.pearson_corr(sub[:, i], sub[:, j])
            for i in range(len(cols))
            for j in range(i + 1, len(cols))
        ]

        row_acv = np.mean(row_corr) if row_corr else 0
        col_acv = np.mean(col_corr) if col_corr else 0

        return 2 * max(row_acv, col_acv)


# ============================================================================
# Expander
# ============================================================================

class SeedExpander:

    def __init__(self,
                 data,
                 l1_global,
                 l1_local,
                 l2_threshold,
                 max_cols,
                 min_seeds,
                 min_acv,
                 top_k,
                 seed):

        self.data = data
        self.l1_global = l1_global
        self.l1_local = l1_local
        self.l2_threshold = l2_threshold
        self.max_cols = max_cols
        self.min_seeds = min_seeds
        self.min_acv = min_acv
        self.top_k = top_k

        np.random.seed(seed)
        self.acv = ACVCalculator()

    # ===================== 选列 =====================
    def select_next_col(self, rows, cols, remaining):

        scores = []
        for c in remaining:
            acv = self.acv.compute_acv(self.data, rows, cols + [c])
            scores.append((c, acv))

        if not scores:
            return None, None

        scores.sort(key=lambda x: x[1], reverse=True)
        topk = scores[:self.top_k]

        acvs = np.array([x[1] for x in topk])
        probs = acvs / acvs.sum() if acvs.sum() > 0 else np.ones(len(acvs)) / len(acvs)

        idx = np.random.choice(len(topk), p=probs)
        return topk[idx]

    # ===================== 单种子扩展 =====================
    def expand_one(self, rows, init_cols):

        n_total = self.data.shape[1]
        cols = list(init_cols)
        remaining = list(set(range(n_total)) - set(cols))

        base_acv = self.acv.compute_acv(self.data, rows, cols)

        if base_acv < self.min_acv:
            return None

        current_acv = base_acv

        col, new_acv = self.select_next_col(rows, cols, remaining)
        if col is None:
            return None

        drop_g = max(0, (base_acv - new_acv) / base_acv)
        drop_l = max(0, (current_acv - new_acv) / current_acv)

        # ===== L1 =====
        if drop_g <= self.l1_global and drop_l <= self.l1_local:

            cols.append(col)
            remaining.remove(col)
            current_acv = new_acv

            while len(cols) < self.max_cols and remaining:

                c, acv2 = self.select_next_col(rows, cols, remaining)
                if c is None:
                    break

                dg = max(0, (base_acv - acv2) / base_acv)
                dl = max(0, (current_acv - acv2) / current_acv)

                if dg <= self.l1_global and dl <= self.l1_local:
                    cols.append(c)
                    remaining.remove(c)
                    current_acv = acv2
                else:
                    break

            cols = sorted(cols)

            return {
                'rows': rows,
                'cols': cols,
                'level': 'L1',
                'n_cols': len(cols),
                'acv': current_acv,
                'drop': drop_g
            }

        # ===== L2 =====
        elif drop_g <= self.l2_threshold:

            cols.append(col)
            cols = sorted(cols)

            final_acv = self.acv.compute_acv(self.data, rows, cols)

            return {
                'rows': rows,
                'cols': cols,
                'level': 'L2',
                'n_cols': len(cols),
                'acv': final_acv,
                'drop': drop_g
            }

        return None

    # ===================== 扩展全部 =====================
    def expand_all(self, seeds):

        results = []
        for s in seeds:

            if len(s['rows']) < 4:
                continue

            r = self.expand_one(s['rows'], s['cols'])
            if r:
                results.append(r)

        return results

    # ===================== 安全扰动补种子 =====================
    def ensure_min(self, seeds):

        if len(seeds) >= self.min_seeds:
            return seeds

        final = list(seeds)

        while len(final) < self.min_seeds:

            base = np.random.choice(seeds)
            new_cols = base['cols'].copy()

            all_cols = set(range(self.data.shape[1]))
            available = list(all_cols - set(new_cols))

            if not available:
                final.append({
                    'rows': base['rows'].copy(),
                    'cols': new_cols.copy(),
                    'level': base['level'],
                    'n_cols': len(new_cols),
                    'acv': base['acv'],
                    'drop': base['drop'],
                    'is_duplicate': True
                })
                continue

            idx = np.random.randint(len(new_cols))

            scores = []
            for c in available:
                test = new_cols.copy()
                test[idx] = c
                acv = self.acv.compute_acv(self.data, base['rows'], test)
                scores.append((c, acv))

            scores.sort(key=lambda x: x[1], reverse=True)
            topk = scores[:min(3, len(scores))]

            acvs = np.array([x[1] for x in topk])
            probs = acvs / acvs.sum() if acvs.sum() > 0 else np.ones(len(acvs)) / len(acvs)

            new_cols[idx] = np.random.choice([x[0] for x in topk], p=probs)

            new_cols = sorted(new_cols)

            final.append({
                'rows': base['rows'].copy(),
                'cols': new_cols,
                'level': base['level'],
                'n_cols': len(new_cols),
                'acv': self.acv.compute_acv(self.data, base['rows'], new_cols),
                'drop': base['drop'],
                'is_duplicate': True
            })

        return final

    # ===================== 统计 =====================
    def print_acv_stats(self, seeds):

        acvs = np.array([s['acv'] for s in seeds])

        print("\n========== ACV 分布 ==========")
        print(f"min: {acvs.min():.4f}")
        print(f"max: {acvs.max():.4f}")
        print(f"mean: {acvs.mean():.4f}")
        print(f"std: {acvs.std():.4f}")

        print("\n分位数:")
        for q in [10, 25, 50, 75, 90]:
            print(f"P{q}: {np.percentile(acvs, q):.4f}")

    # ===================== 主流程 =====================
    def run(self, seeds):

        expanded = self.expand_all(seeds)
        final = self.ensure_min(expanded)

        print(f"\n总种子数: {len(final)}")
        print(f"L1: {sum(s['level']=='L1' for s in final)}")
        print(f"L2: {sum(s['level']=='L2' for s in final)}")

        self.print_acv_stats(final)

        return final


# ============================================================================
# I/O
# ============================================================================

def load_data(path):
    return pd.read_csv(path, header=None).values.astype(float)


def load_seeds(path):
    df = pd.read_csv(path)
    seeds = []

    for _, r in df.iterrows():
        rows = [int(x) for x in str(r['row_indices']).split(',')] if pd.notna(r['row_indices']) else []
        cols = [int(x) for x in str(r['col_indices']).split(',')] if pd.notna(r['col_indices']) else []
        seeds.append({'rows': rows, 'cols': cols})

    return seeds


def save_seeds(seeds, path):

    res = []
    for i, s in enumerate(seeds):
        res.append({
            'seed_id': i + 1,
            'n_rows': len(s['rows']),
            'n_cols': s['n_cols'],
            'row_indices': ','.join(map(str, s['rows'])),
            'col_indices': ','.join(map(str, s['cols'])),
            'level': s['level'],
            'acv': s['acv'],
            'drop': s['drop']
        })

    pd.DataFrame(res).to_csv(path, index=False)
    print(f"保存到: {path}")


# ============================================================================
# 批量处理
# ============================================================================

def process_all_data():
    """
    处理所有噪声水平的所有数据文件
    """
    base_data_dir = "laohuangdata/noiseshift"
    base_seed_dir = "seeds_results"
    output_dir = "final_seeds"
    os.makedirs(output_dir, exist_ok=True)

    # 噪声水平
    noise_levels = [0, 0.02, 0.04, 0.06, 0.08, 0.1]

    # 存储统计信息
    all_stats = []

    for noise in noise_levels:
        print("\n" + "=" * 80)
        print(f"处理噪声水平: {noise}")
        print("=" * 80)

        # 处理 10 个数据文件
        for idx in range(1, 11):
            data_file = os.path.join(base_data_dir, f"shift20backmatrixnoise{noise}-{idx}.txt")
            seed_file = os.path.join(base_seed_dir, f"seeds_noise{noise}_{idx}.csv")

            if not os.path.exists(data_file):
                print(f"  警告: 数据文件不存在 {data_file}")
                continue

            if not os.path.exists(seed_file):
                print(f"  警告: 种子文件不存在 {seed_file}")
                continue

            print(f"\n  处理: noise={noise}, idx={idx}")

            # 加载数据
            data = load_data(data_file)
            seeds = load_seeds(seed_file)

            print(f"    数据: {data.shape}, 初始种子: {len(seeds)}")

            # 创建扩展器
            expander = SeedExpander(
                data=data,
                l1_global=0.05,
                l1_local=0.03,
                l2_threshold=0.25,
                max_cols=5,
                min_seeds=30,
                min_acv=0.5,
                top_k=3,
                seed=42
            )

            # 运行扩展
            final_seeds = expander.run(seeds)

            # 保存结果
            output_file = os.path.join(output_dir, f"final_seeds_noise{noise}_{idx}.csv")
            save_seeds(final_seeds, output_file)

            # 统计
            l1_count = sum(1 for s in final_seeds if s['level'] == 'L1')
            l2_count = sum(1 for s in final_seeds if s['level'] == 'L2')
            acvs = [s['acv'] for s in final_seeds]

            all_stats.append({
                'noise': noise,
                'idx': idx,
                'n_seeds': len(final_seeds),
                'l1': l1_count,
                'l2': l2_count,
                'acv_mean': np.mean(acvs),
                'acv_std': np.std(acvs)
            })

    # 保存统计汇总
    stats_df = pd.DataFrame(all_stats)
    stats_df.to_csv(os.path.join(output_dir, "expansion_stats.csv"), index=False)

    print("\n" + "=" * 80)
    print("所有数据处理完成")
    print("=" * 80)

    # 打印汇总
    print("\n统计汇总:")
    print(stats_df.groupby('noise').agg({
        'n_seeds': ['mean', 'std'],
        'l1': 'mean',
        'l2': 'mean',
        'acv_mean': 'mean'
    }).round(4))


# ============================================================================
# main
# ============================================================================

def main():
    process_all_data()


if __name__ == "__main__":
    main()