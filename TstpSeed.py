"""
种子检测器 - 用于噪声实验数据
"""

import numpy as np
import pandas as pd
import os
from itertools import combinations
import warnings

warnings.filterwarnings('ignore')


class SeedDetector:

    def __init__(self,
                 population_size=200,
                 generations=100,
                 elite_ratio=0.2,
                 tournament_size=3,
                 min_row_ratio=0.06,
                 max_row_ratio=0.5,
                 seed=42):

        self.population_size = population_size
        self.generations = generations
        self.elite_ratio = elite_ratio
        self.elite_count = max(1, int(population_size * elite_ratio))  # 至少保留1个
        self.tournament_size = tournament_size
        self.min_row_ratio = min_row_ratio
        self.max_row_ratio = max_row_ratio

        np.random.seed(seed)

    # ===================== 相似度 =====================
    def cosine_similarity_absolute(self, col1, col2):
        """计算两列余弦相似度的绝对值（论文公式10）"""
        norm1 = np.linalg.norm(col1)
        norm2 = np.linalg.norm(col2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return abs(np.dot(col1, col2) / (norm1 * norm2))

    # ===================== fitness =====================
    def fitness(self, individual, col1, col2):
        """
        纯余弦相似度绝对值，无任何惩罚
        """
        selected = individual == 1
        k = np.sum(selected)

        # 至少需要2行才能计算有意义的相似度
        if k < 2:
            return 0.0

        return self.cosine_similarity_absolute(col1[selected], col2[selected])

    # ===================== 初始化（窄高种子） =====================
    def initialize_population(self, n_rows):
        """
        初始化种群：每个个体都是窄高形状（5%~15%的行数）
        """
        population = []

        for _ in range(self.population_size):
            individual = np.zeros(n_rows, dtype=int)

            # 窄高初始化：行数控制在 5%~15%
            k = np.random.randint(int(0.05 * n_rows), int(0.15 * n_rows))
            k = max(2, k)  # 至少2行
            idx = np.random.choice(n_rows, k, replace=False)
            individual[idx] = 1

            population.append(individual)

        return np.array(population)

    # ===================== 锦标赛选择（标准版） =====================
    def tournament_selection(self, population, fitness_values, num):
        """
        锦标赛选择（有放回）
        population: 待选择的种群
        fitness_values: 对应的适应度
        num: 需要选择的个体数量
        """
        selected = []
        n = len(population)

        for _ in range(num):
            # 随机选择 tournament_size 个个体
            idx = np.random.choice(n, self.tournament_size, replace=False)
            # 选出适应度最高的
            best = idx[np.argmax(fitness_values[idx])]
            selected.append(population[best].copy())

        return np.array(selected)

    # ===================== Uniform交叉 =====================
    def uniform_crossover(self, p1, p2):
        """均匀交叉：每位以0.5概率交换"""
        mask = np.random.rand(len(p1)) < 0.5
        c1 = np.where(mask, p1, p2)
        c2 = np.where(mask, p2, p1)
        return c1, c2

    # ===================== 变异 + 修复 =====================
    def mutate(self, ind):
        """
        位翻转变异 + 修复机制
        保证个体行数在 [min_rows, max_rows] 范围内
        """
        m = len(ind)
        rate = 1.0 / m  # 每位变异概率

        # 变异
        mask = np.random.rand(m) < rate
        ind[mask] = 1 - ind[mask]

        # ===== 修复机制（强制合法） =====
        k = np.sum(ind)
        min_k = max(2, int(self.min_row_ratio * m))
        max_k = int(self.max_row_ratio * m)

        if k > max_k:
            # 行数过多：随机删除多余的行
            ones = np.where(ind == 1)[0]
            remove = np.random.choice(ones, k - max_k, replace=False)
            ind[remove] = 0

        elif k < min_k:
            # 行数过少：随机添加行
            zeros = np.where(ind == 0)[0]
            add = np.random.choice(zeros, min_k - k, replace=False)
            ind[add] = 1

        return ind

    # ===================== 核心进化 =====================
    def evolve_column_pair(self, col1, col2):
        """
        对单个列对执行进化算法
        关键修改：精英只保留，不参与选择
        """
        n_rows = len(col1)
        pop = self.initialize_population(n_rows)

        best_ind = None
        best_fit = -1

        for gen in range(self.generations):

            # 计算适应度
            fitness_vals = np.array([
                self.fitness(ind, col1, col2) for ind in pop
            ])

            # 更新全局最优
            idx = np.argmax(fitness_vals)
            if fitness_vals[idx] > best_fit:
                best_fit = fitness_vals[idx]
                best_ind = pop[idx].copy()

            # ========== 精英保留 ==========
            # 按适应度降序排序
            sorted_idx = np.argsort(fitness_vals)[::-1]
            # 精英直接进入下一代
            elites = pop[sorted_idx[:self.elite_count]].copy()

            # ========== 关键修改：精英不参与选择 ==========
            # 只从非精英中选择父代
            non_elite_idx = sorted_idx[self.elite_count:]
            non_elite_pop = pop[non_elite_idx]
            non_elite_fitness = fitness_vals[non_elite_idx]

            # 需要生成的子代数量
            need = self.population_size - self.elite_count

            # 从非精英中锦标赛选择父代
            parents = self.tournament_selection(non_elite_pop, non_elite_fitness, need)

            # ========== 交叉 ==========
            np.random.shuffle(parents)
            children = []

            for i in range(0, len(parents), 2):
                if i + 1 < len(parents):
                    c1, c2 = self.uniform_crossover(parents[i], parents[i + 1])
                    children.append(c1)
                    children.append(c2)
                else:
                    children.append(parents[i].copy())

            children = np.array(children[:need])

            # ========== 变异 ==========
            for i in range(len(children)):
                children[i] = self.mutate(children[i])

            # ========== 合并下一代 ==========
            # 精英 + 子代 = 下一代
            pop = np.vstack([elites, children])

        return best_ind, best_fit

    # ===================== 检测所有种子 =====================
    def detect_seeds(self, data, verbose=True):
        """
        检测所有列对的双聚类种子
        对应论文 Algorithm 1
        """
        m, n = data.shape
        min_rows = max(2, int(m * self.min_row_ratio))
        max_rows = int(m * self.max_row_ratio)

        if verbose:
            print(f"{m}×{n}, 行范围 [{min_rows},{max_rows}]")

        seeds = []
        pairs = list(combinations(range(n), 2))
        total = len(pairs)

        for i, (p, q) in enumerate(pairs):

            col1 = data[:, p]
            col2 = data[:, q]

            ind, fit = self.evolve_column_pair(col1, col2)

            rows = np.where(ind == 1)[0]

            seeds.append({
                'rows': rows.tolist(),
                'cols': [p, q],
                'fitness': fit,
                'n_rows': len(rows)
            })

            if verbose and (i + 1) % 50 == 0:
                print(f"  进度: {i+1}/{total}")

        # 过滤种子
        seeds = [
            s for s in seeds
            if min_rows <= s['n_rows'] <= max_rows
        ]

        if verbose:
            print(f"过滤前: {total}, 过滤后: {len(seeds)}")

        return seeds


# ============================================================================
# 数据加载和结果保存函数
# ============================================================================

def load_data(file_path: str) -> np.ndarray:
    """加载数据文件，格式: 逗号分隔的数值"""
    df = pd.read_csv(file_path, header=None)
    return df.values.astype(float)


def save_seeds_to_csv(seeds: list, output_path: str):
    """保存种子到 CSV 文件"""
    results = []
    for i, seed in enumerate(seeds):
        row_indices_str = ','.join(str(r) for r in seed['rows'])
        col_indices_str = ','.join(str(c) for c in seed['cols'])

        results.append({
            'seed_id': i + 1,
            'n_rows': seed['n_rows'],
            'n_cols': len(seed['cols']),
            'row_indices': row_indices_str,
            'col_indices': col_indices_str,
            'fitness': seed['fitness']
        })

    result_df = pd.DataFrame(results)
    result_df.to_csv(output_path, index=False)
    print(f"种子已保存到 {output_path}")


# ============================================================================
# 主程序 - 处理 noiseshift 文件夹下的所有数据
# ============================================================================

def process_noiseshift_data(base_dir: str = "laohuangdata/noiseshift",
                            output_dir: str = "seeds_results",
                            verbose: bool = True):
    """处理 noiseshift 文件夹下的所有数据"""
    os.makedirs(output_dir, exist_ok=True)

    noise_levels = [0, 0.02, 0.04, 0.06, 0.08, 0.1]

    # 创建种子检测器
    detector = SeedDetector(
        population_size=200,
        generations=100,
        elite_ratio=0.2,
        tournament_size=3,
        min_row_ratio=0.06,
        max_row_ratio=0.5,
        seed=42
    )

    all_results = {}

    for noise in noise_levels:
        print("\n" + "=" * 80)
        print(f"处理噪声水平: {noise}")
        print("=" * 80)

        noise_results = []

        for idx in range(1, 11):
            data_file = os.path.join(base_dir, f"shift20backmatrixnoise{noise}-{idx}.txt")

            if not os.path.exists(data_file):
                print(f"  警告: 文件不存在 {data_file}")
                continue

            print(f"\n  处理数据文件 {idx}/10: {os.path.basename(data_file)}")

            data_matrix = load_data(data_file)
            print(f"    数据维度: {data_matrix.shape[0]} 行 × {data_matrix.shape[1]} 列")

            seeds = detector.detect_seeds(data_matrix, verbose=verbose)

            result = {
                'noise': noise,
                'file_idx': idx,
                'data_file': os.path.basename(data_file),
                'n_genes': data_matrix.shape[0],
                'n_conditions': data_matrix.shape[1],
                'n_seeds': len(seeds),
                'seeds': seeds
            }
            noise_results.append(result)

            seed_csv_path = os.path.join(output_dir, f"seeds_noise{noise}_{idx}.csv")
            save_seeds_to_csv(seeds, seed_csv_path)

        all_results[noise] = noise_results

        n_seeds_list = [r['n_seeds'] for r in noise_results]
        print(f"\n噪声 {noise} 统计:")
        print(f"  种子数量: 最小={min(n_seeds_list)}, 最大={max(n_seeds_list)}, 平均={np.mean(n_seeds_list):.1f}")

    return all_results


def main():
    """主程序入口"""
    print("=" * 80)
    print("种子检测 - noiseshift 噪声实验数据")
    print("=" * 80)

    all_results = process_noiseshift_data(
        base_dir="laohuangdata/noiseshift",
        output_dir="seeds_results",
        verbose=True
    )

    print("\n" + "=" * 80)
    print("汇总统计")
    print("=" * 80)

    summary = []
    for noise, results in all_results.items():
        n_seeds_list = [r['n_seeds'] for r in results]
        summary.append({
            'noise': noise,
            'min_seeds': min(n_seeds_list),
            'max_seeds': max(n_seeds_list),
            'avg_seeds': np.mean(n_seeds_list),
            'std_seeds': np.std(n_seeds_list)
        })

    summary_df = pd.DataFrame(summary)
    print("\n种子数量统计:")
    print(summary_df.to_string(index=False))

    summary_df.to_csv('seeds_results/summary_statistics.csv', index=False)
    print("\n汇总统计已保存到 seeds_results/summary_statistics.csv")

    return all_results


if __name__ == "__main__":
    all_results = main()