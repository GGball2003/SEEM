"""
bebuo_main_final.py
BEBUO 主算法
"""

import numpy as np
import pandas as pd
import os
import random
import math
import warnings

warnings.filterwarnings('ignore')


# ============================================================================
# 双聚类个体类
# ============================================================================

class Bicluster:
    """双聚类个体"""

    def __init__(self, rows, cols, data):
        self.rows = sorted(list(set(rows)))
        self.cols = sorted(list(set(cols)))
        self.data = data
        self._msr = None
        self._volume = None
        self._f = None

    @property
    def volume(self):
        if self._volume is None:
            self._volume = len(self.rows) * len(self.cols)
        return self._volume

    @property
    def msr(self):
        if self._msr is None:
            if len(self.rows) < 2 or len(self.cols) < 2:
                self._msr = float('inf')
                return self._msr

            submat = self.data[np.ix_(self.rows, self.cols)]

            row_means = np.mean(submat, axis=1)
            col_means = np.mean(submat, axis=0)
            global_mean = np.mean(submat)

            residuals = submat - row_means[:, None] - col_means[None, :] + global_mean
            self._msr = np.mean(residuals ** 2)

        return self._msr

    def add_row(self, r):
        if r in self.rows:
            return self.copy()
        return Bicluster(self.rows + [r], self.cols, self.data)

    def remove_row(self, r):
        if r not in self.rows:
            return self.copy()
        new = [x for x in self.rows if x != r]
        if len(new) < 2:
            return self.copy()
        return Bicluster(new, self.cols, self.data)

    def add_col(self, c):
        if c in self.cols:
            return self.copy()
        return Bicluster(self.rows, self.cols + [c], self.data)

    def remove_col(self, c):
        if c not in self.cols:
            return self.copy()
        new = [x for x in self.cols if x != c]
        if len(new) < 2:
            return self.copy()
        return Bicluster(self.rows, new, self.data)

    # @property
    # def f(self):
    #     if self._f is None:
    #         if self.msr > 0 and self.msr != float('inf'):
    #             self._f = self.volume / self.msr
    #         else:
    #             self._f = 0
    #     return self._f

    @property
    def f(self):
        if self._f is None:
            λ = np.var(self.data) * 0.05
            α = 1.2
            if self.msr == float('inf'):
                return 0
            self._f = (self.volume ** α) / (self.msr + λ)
        return self._f

    def dominates(self, other):
        if self.msr == float('inf') or other.msr == float('inf'):
            return False
        if self.msr <= other.msr and self.volume >= other.volume:
            if self.msr < other.msr or self.volume > other.volume:
                return True
        return False


    def copy(self):
        return Bicluster(self.rows.copy(), self.cols.copy(), self.data)

    def __repr__(self):
        return f"B(rows={len(self.rows)}, cols={len(self.cols)}, msr={self.msr:.4f})"


class RCIndividual:
    """Pop-R&C 个体（行集+列集）"""

    def __init__(self, rows, cols, data):
        self.rows = sorted(list(set(rows)))
        self.cols = sorted(list(set(cols)))
        self.data = data
        self.fitness = -float('inf')

    def copy(self):
        rc = RCIndividual(self.rows.copy(), self.cols.copy(), self.data)
        rc.fitness = self.fitness
        return rc

    def __repr__(self):
        return f"RC(rows={len(self.rows)}, cols={len(self.cols)}, fit={self.fitness:.4f})"


# ============================================================================
# 评估指标（Recovery 和 Relevance）
# ============================================================================

def compute_jaccard(set1, set2):
    if not set1 or not set2:
        return 0.0
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    return intersection / union if union > 0 else 0.0


def evaluate_bicluster(found_bicluster, true_rows, true_cols):
    found_rows = set(found_bicluster.rows)
    found_cols = set(found_bicluster.cols)
    true_rows_set = set(true_rows)
    true_cols_set = set(true_cols)

    row_jaccard = compute_jaccard(found_rows, true_rows_set)
    col_jaccard = compute_jaccard(found_cols, true_cols_set)

    if len(true_rows_set) > 0 and len(true_cols_set) > 0:
        recovery = (len(found_rows & true_rows_set) / len(true_rows_set)) * \
                   (len(found_cols & true_cols_set) / len(true_cols_set))
    else:
        recovery = 0.0

    if len(found_rows) > 0 and len(found_cols) > 0:
        relevance = (len(found_rows & true_rows_set) / len(found_rows)) * \
                    (len(found_cols & true_cols_set) / len(found_cols))
    else:
        relevance = 0.0

    return recovery, relevance, row_jaccard, col_jaccard


# ============================================================================
# 非支配排序 + 拥挤距离
# ============================================================================

def non_dominated_sort(population):
    if not population:
        return []

    fronts = [[]]
    domination_count = [0] * len(population)
    dominated_by = [[] for _ in range(len(population))]

    for i, p in enumerate(population):
        for j, q in enumerate(population):
            if i == j:
                continue
            if p.dominates(q):
                dominated_by[i].append(j)
            elif q.dominates(p):
                domination_count[i] += 1
        if domination_count[i] == 0:
            fronts[0].append(i)

    i = 0
    while fronts[i]:
        next_front = []
        for idx in fronts[i]:
            for j in dominated_by[idx]:
                domination_count[j] -= 1
                if domination_count[j] == 0:
                    next_front.append(j)
        i += 1
        if next_front:
            fronts.append(next_front)
        else:
            break

    return fronts


def crowding_distance(population, front_indices):
    if len(front_indices) <= 2:
        return [float('inf')] * len(front_indices)

    distances = [0.0] * len(front_indices)

    # MSR 目标（越小越好）
    msr_values = [population[i].msr for i in front_indices]
    msr_min, msr_max = min(msr_values), max(msr_values)
    if msr_max > msr_min:
        sorted_idx = sorted(range(len(front_indices)), key=lambda x: msr_values[x])
        distances[sorted_idx[0]] = float('inf')
        distances[sorted_idx[-1]] = float('inf')
        for j in range(1, len(front_indices) - 1):
            distances[sorted_idx[j]] += (msr_values[sorted_idx[j+1]] - msr_values[sorted_idx[j-1]]) / (msr_max - msr_min)

    # 体积目标（越大越好）
    vol_values = [population[i].volume for i in front_indices]
    vol_min, vol_max = min(vol_values), max(vol_values)
    if vol_max > vol_min:
        sorted_idx = sorted(range(len(front_indices)), key=lambda x: vol_values[x])
        distances[sorted_idx[0]] = float('inf')
        distances[sorted_idx[-1]] = float('inf')
        for j in range(1, len(front_indices) - 1):
            distances[sorted_idx[j]] += (vol_values[sorted_idx[j+1]] - vol_values[sorted_idx[j-1]]) / (vol_max - vol_min)

    return distances


def dbscan_outlier_selection(population, front_indices, n_select, eps=0.3, min_samples=2):
    """DBSCAN 离群点优先选择"""
    if len(front_indices) <= n_select:
        return front_indices

    points = []
    for idx in front_indices:
        msr = population[idx].msr
        vol = -population[idx].volume
        points.append([msr, vol])

    points = np.array(points)

    # Z-Score 无量纲化
    mean = np.mean(points, axis=0)
    std = np.std(points, axis=0)
    std[std == 0] = 1
    points_norm = (points - mean) / std

    n = len(points_norm)
    neighbor_counts = np.zeros(n, dtype=int)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            dist = np.linalg.norm(points_norm[i] - points_norm[j])
            if dist < eps:
                neighbor_counts[i] += 1

    outliers = [front_indices[i] for i in range(n) if neighbor_counts[i] < min_samples]
    inliers = [front_indices[i] for i in range(n) if neighbor_counts[i] >= min_samples]

    selected = outliers.copy()

    if len(selected) < n_select and inliers:
        distances = crowding_distance(population, inliers)
        need = n_select - len(selected)
        sorted_inliers = [inliers[i] for i in sorted(range(len(inliers)), key=lambda x: -distances[x])]
        selected.extend(sorted_inliers[:need])

    return selected[:n_select]


# ============================================================================
# Pop-R&C 适应度计算
# ============================================================================

class FitnessRC:
    @staticmethod
    def delta_row(B, r, min_cols=3):
        if r in B.rows:
            if len(B.rows) <= 2 or len(B.cols) <= min_cols:
                return 0.0
            B_new = B.remove_row(r)
        else:
            B_new = B.add_row(r)

        if len(B_new.cols) < min_cols:
            return 0.0

        diff = B.msr - B_new.msr
        denom = (B.msr + B_new.msr) / 2 + 1e-8
        return diff / denom

    @staticmethod
    def delta_col(B, c, min_cols=3):
        if c in B.cols:
            if len(B.cols) <= min_cols:
                return 0.0
            B_new = B.remove_col(c)
        else:
            B_new = B.add_col(c)

        if len(B_new.cols) < min_cols:
            return 0.0

        diff = B.msr - B_new.msr
        denom = (B.msr + B_new.msr) / 2 + 1e-8
        return diff / denom

    @classmethod
    def compute(cls, rc, pop_b, min_cols=3):
        if not pop_b:
            return -float('inf')

        best_total = -float('inf')

        for B in pop_b:
            if set(rc.rows) == set(B.rows) and set(rc.cols) == set(B.cols):
                continue
            total = 0.0
            for r in rc.rows:
                total += cls.delta_row(B, r, min_cols)
            for c in rc.cols:
                total += cls.delta_col(B, c, min_cols)

            if total > best_total:
                best_total = total

        # return best_total / (len(rc.rows) + len(rc.cols))
        return best_total


# ============================================================================
# Pop-R&C 进化（BEB-UO 文献版本）
# ============================================================================

class RCEvolution:
    def __init__(self, data, n_rows, n_cols,
                 elite_ratio=0.2,
                 eliminate_ratio=0.25,
                 beta=1.5,
                 min_rows=4,
                 max_rows=100,
                 min_cols=3,
                 max_cols=30,
                 seed=42):

        self.data = data
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.elite_ratio = elite_ratio
        self.eliminate_ratio = eliminate_ratio
        self.beta = beta
        self.min_rows = min_rows
        self.max_rows = max_rows
        self.min_cols = min_cols
        self.max_cols = max_cols

        np.random.seed(seed)
        random.seed(seed)
        self.fitness_calc = FitnessRC()

    def _levy_step(self):
        beta = self.beta
        sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2) /
                 (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
        u = np.random.normal(0, sigma ** 2)
        v = np.random.normal(0, 1)
        return u / (abs(v) ** (1 / beta))

    def _levy_mutate(self, rc):
        new = rc.copy()
        step = self._levy_step()
        if step > 0.5 and len(new.rows) < self.max_rows:
            r = np.random.randint(self.n_rows)
            if r not in new.rows:
                new.rows.append(r)
        elif step < -0.5 and len(new.rows) > self.min_rows:
            idx = np.random.randint(len(new.rows))
            new.rows.pop(idx)

        step2 = self._levy_step()
        if step2 > 0.5 and len(new.cols) < self.max_cols:
            c = np.random.randint(self.n_cols)
            if c not in new.cols:
                new.cols.append(c)
        elif step2 < -0.5 and len(new.cols) > self.min_cols:
            idx = np.random.randint(len(new.cols))
            new.cols.pop(idx)

        new.rows.sort()
        new.cols.sort()
        return new

    def _random_walk(self, base):
        new = base.copy()
        if np.random.random() < 0.5:
            if len(new.rows) > self.min_rows:
                idx = np.random.randint(len(new.rows))
                new.rows[idx] = np.random.randint(self.n_rows)
        else:
            if len(new.cols) > self.min_cols:
                idx = np.random.randint(len(new.cols))
                new.cols[idx] = np.random.randint(self.n_cols)

        new.rows = sorted(set(new.rows))
        new.cols = sorted(set(new.cols))
        return new

    def evolve(self, pop_rc, pop_b):
        if not pop_rc or not pop_b:
            return pop_rc if pop_rc else []

        n = len(pop_rc)
        elite_n = max(1, int(n * self.elite_ratio))
        eliminate_n = max(1, int(n * self.eliminate_ratio))

        # 1. 按适应度排序
        sorted_rc = sorted(pop_rc, key=lambda x: x.fitness, reverse=True)

        # 2. 精英保留
        new_pop = [rc.copy() for rc in sorted_rc[:elite_n]]

        # 3. 对非精英进行莱维飞行
        candidates = []
        for rc in sorted_rc[elite_n:]:
            child = self._levy_mutate(rc)
            child.fitness = self.fitness_calc.compute(child, pop_b, self.min_cols)
            candidates.append(child)

        # 4. 合并并淘汰最差
        all_individuals = new_pop + candidates
        all_individuals.sort(key=lambda x: x.fitness, reverse=True)
        survivors = all_individuals[:n - eliminate_n]

        # 5. 随机游走补充
        while len(survivors) < n:
            base = random.choice(sorted_rc[:elite_n])
            new_rc = self._random_walk(base)
            new_rc.fitness = self.fitness_calc.compute(new_rc, pop_b, self.min_cols)
            survivors.append(new_rc)

        return survivors


# ============================================================================
# Pop-B 进化（NSGA-II + DBSCAN + 自适应变异率 + 最差个体替换）
# ============================================================================

class BEvolution:
    def __init__(self, data,
                 tournament_size=3,
                 crossover_rate=0.8,
                 base_mutation_rate=0.01,
                 min_mutation_rate=0.001,
                 max_mutation_rate=0.05,
                 replace_ratio=0.05,
                 min_rows=4,
                 max_rows=100,
                 min_cols=3,
                 max_cols=30,
                 seed=42):

        self.data = data
        self.tournament_size = tournament_size
        self.crossover_rate = crossover_rate
        self.base_mutation_rate = base_mutation_rate
        self.min_mutation_rate = min_mutation_rate
        self.max_mutation_rate = max_mutation_rate
        self.replace_ratio = replace_ratio
        self.min_rows = min_rows
        self.max_rows = max_rows
        self.min_cols = min_cols
        self.max_cols = max_cols

        np.random.seed(seed)
        random.seed(seed)

    def _get_adaptive_mutation_rate(self, fitness, min_fitness, max_fitness):
        """
        根据适应度计算自适应变异率
        适应度越高（MSR 越小），变异率越低
        适应度越低（MSR 越大），变异率越高
        """
        if max_fitness == min_fitness:
            return self.base_mutation_rate

        # 归一化适应度：0=最好，1=最差
        norm_fitness = (fitness - min_fitness) / (max_fitness - min_fitness)
        norm_fitness = max(0, min(1, norm_fitness))

        # 变异率随适应度线性变化
        mutation_rate = self.min_mutation_rate + norm_fitness * (self.max_mutation_rate - self.min_mutation_rate)

        return mutation_rate

    def pareto_best(self, candidates):
        if not candidates:
            return None

        if len(candidates) == 1:
            return candidates[0]

        pareto_front = []
        n = len(candidates)

        for i in range(n):
            is_dominated = False
            for j in range(n):
                if i != j and candidates[j].dominates(candidates[i]):
                    is_dominated = True
                    break
            if not is_dominated:
                pareto_front.append(candidates[i])

        if len(pareto_front) == 1:
            return pareto_front[0]

        distances = crowding_distance(pareto_front, list(range(len(pareto_front))))
        best_idx = np.argmax(distances)
        return pareto_front[best_idx]

    def tournament_selection(self, pop_b):
        if len(pop_b) < 2:
            return pop_b[0].copy(), pop_b[0].copy()

        candidates1 = random.sample(pop_b, min(self.tournament_size, len(pop_b)))
        candidates2 = random.sample(pop_b, min(self.tournament_size, len(pop_b)))

        parent1 = self.pareto_best(candidates1)
        parent2 = self.pareto_best(candidates2)

        return parent1.copy(), parent2.copy()

    def crossover(self, parent1, parent2):
        if np.random.random() > self.crossover_rate:
            return parent1.copy(), parent2.copy()

        # 行交叉
        if len(parent1.rows) > 1 and len(parent2.rows) > 1:
            row_point = np.random.randint(1, min(len(parent1.rows), len(parent2.rows)))
            new_rows1 = parent1.rows[:row_point] + parent2.rows[row_point:]
            new_rows2 = parent2.rows[:row_point] + parent1.rows[row_point:]
        else:
            new_rows1, new_rows2 = parent1.rows.copy(), parent2.rows.copy()

        # 列交叉
        if len(parent1.cols) > 1 and len(parent2.cols) > 1:
            col_point = np.random.randint(1, min(len(parent1.cols), len(parent2.cols)))
            new_cols1 = parent1.cols[:col_point] + parent2.cols[col_point:]
            new_cols2 = parent2.cols[:col_point] + parent1.cols[col_point:]
        else:
            new_cols1, new_cols2 = parent1.cols.copy(), parent2.cols.copy()

        new_rows1 = sorted(list(set(new_rows1)))[:self.max_rows]
        new_cols1 = sorted(list(set(new_cols1)))[:self.max_cols]
        new_rows2 = sorted(list(set(new_rows2)))[:self.max_rows]
        new_cols2 = sorted(list(set(new_cols2)))[:self.max_cols]

        if len(new_rows1) < self.min_rows or len(new_cols1) < self.min_cols:
            new_rows1, new_cols1 = parent1.rows.copy(), parent1.cols.copy()
        if len(new_rows2) < self.min_rows or len(new_cols2) < self.min_cols:
            new_rows2, new_cols2 = parent2.rows.copy(), parent2.cols.copy()

        return Bicluster(new_rows1, new_cols1, self.data), Bicluster(new_rows2, new_cols2, self.data)

    def mutate(self, individual, mutation_rate):
        """使用指定的变异率进行变异"""
        new = individual.copy()

        # 变异行
        if np.random.random() < mutation_rate:
            if np.random.random() < 0.5 and len(new.rows) < self.max_rows:
                r = np.random.randint(self.data.shape[0])
                if r not in new.rows:
                    new.rows.append(r)
            else:
                if len(new.rows) > self.min_rows:
                    idx = np.random.randint(len(new.rows))
                    new.rows.pop(idx)

        # 变异列
        if np.random.random() < mutation_rate:
            if np.random.random() < 0.5 and len(new.cols) < self.max_cols:
                c = np.random.randint(self.data.shape[1])
                if c not in new.cols:
                    new.cols.append(c)
            else:
                if len(new.cols) > self.min_cols:
                    idx = np.random.randint(len(new.cols))
                    new.cols.pop(idx)

        new.rows.sort()
        new.cols.sort()
        return new

    def generate_random_individual(self):
        """随机生成一个新个体"""
        m, n = self.data.shape
        n_rows = np.random.randint(self.min_rows, min(self.max_rows, m) + 1)
        n_cols = np.random.randint(self.min_cols, min(self.max_cols, n) + 1)

        rows = sorted(np.random.choice(m, n_rows, replace=False))
        cols = sorted(np.random.choice(n, n_cols, replace=False))

        return Bicluster(rows, cols, self.data)

    def environment_selection(self, combined_pop, n):
        if not combined_pop:
            return []

        fronts = non_dominated_sort(combined_pop)
        new_pop = []

        for front in fronts:
            if len(new_pop) + len(front) <= n:
                new_pop.extend([combined_pop[i] for i in front])
            else:
                needed = n - len(new_pop)
                selected = dbscan_outlier_selection(combined_pop, front, needed, eps=0.3, min_samples=2)
                new_pop.extend([combined_pop[i] for i in selected])
                break

        return new_pop

    def evolve(self, pop_b, pop_rc, n):
        """完整进化一代（带自适应变异率和最差个体替换）"""
        if len(pop_b) < 2:
            return pop_b

        # ========== 1. 计算每个个体的自适应变异率 ==========
        # 获取有效的 MSR 值（排除 inf）
        valid_msrs = [b.msr for b in pop_b if b.msr != float('inf')]
        if valid_msrs:
            min_msr = min(valid_msrs)
            max_msr = max(valid_msrs)
        else:
            min_msr, max_msr = 0, 1

        # ========== 2. 生成子代（使用自适应变异率） ==========
        offspring = []
        for _ in range(n // 2):
            p1, p2 = self.tournament_selection(pop_b)
            c1, c2 = self.crossover(p1, p2)

            # 根据父代适应度计算变异率（取父代 MSR 的平均值）
            if p1.msr != float('inf') and p2.msr != float('inf'):
                avg_msr = (p1.msr + p2.msr) / 2
                mut_rate = self._get_adaptive_mutation_rate(avg_msr, min_msr, max_msr)
            else:
                mut_rate = self.base_mutation_rate

            offspring.append(self.mutate(c1, mut_rate))
            offspring.append(self.mutate(c2, mut_rate))

        # ========== 3. 合并并环境选择 ==========
        combined = pop_b + offspring
        new_pop_b = self.environment_selection(combined, n)

        # ========== 4. 创新点2：替换最差的 replace_ratio 个个体 ==========
        replace_count = max(1, int(len(new_pop_b) * self.replace_ratio))

        # 按 MSR 排序（MSR 越小越好）
        sorted_pop = sorted(new_pop_b, key=lambda x: x.msr if x.msr != float('inf') else float('inf'))

        # 保留前 (n - replace_count) 个好个体
        keep_count = n - replace_count
        kept_individuals = sorted_pop[:keep_count]

        # 生成随机新个体替换最差的 replace_count 个
        new_random_individuals = [self.generate_random_individual() for _ in range(replace_count)]

        # 合并
        new_pop_b = kept_individuals + new_random_individuals

        # 打乱顺序，避免随机个体集中在末尾
        random.shuffle(new_pop_b)

        # 调试输出
        if len(kept_individuals) > 0:
            best_msr = kept_individuals[0].msr if kept_individuals[0].msr != float('inf') else 0
            worst_msr = kept_individuals[-1].msr if kept_individuals[-1].msr != float('inf') else 0
            # print(f"  [B进化] 保留 {keep_count} 个, 替换 {replace_count} 个, "
            #       f"best_msr={best_msr:.6f}, worst_msr={worst_msr:.6f}")

        return new_pop_b


# ============================================================================
# 交互：Pop-R&C → Pop-B 候选生成
# ============================================================================

class Interaction:
    def __init__(self, data,
                 min_rows=4,
                 max_rows=100,
                 min_cols=3,
                 max_cols=30,
                 seed=42):

        self.data = data
        self.min_rows = min_rows
        self.max_rows = max_rows
        self.min_cols = min_cols
        self.max_cols = max_cols
        np.random.seed(seed)
        random.seed(seed)

    def generate_candidates(self, pop_b, pop_rc, generation=0):
        if not pop_b or not pop_rc:
            return []

        candidates = []
        total_pairs = len(pop_b) * len(pop_rc)

        for rc in pop_rc:
            for b in pop_b:
                new_rows = list(set(rc.rows + b.rows))
                new_cols = list(set(rc.cols + b.cols))

                if not (self.min_rows <= len(new_rows) <= self.max_rows):
                    continue
                if not (self.min_cols <= len(new_cols) <= self.max_cols):
                    continue

                candidate = Bicluster(new_rows, new_cols, self.data)

                if candidate.volume > b.volume:
                    candidates.append(candidate)
                elif candidate.msr <= b.msr * 1.2:
                    candidates.append(candidate)

        seen = set()
        unique_candidates = []
        for c in candidates:
            key = (tuple(c.rows), tuple(c.cols))
            if key not in seen:
                seen.add(key)
                unique_candidates.append(c)

        if generation % 20 == 0 and unique_candidates:
            cand_cols = [len(c.cols) for c in unique_candidates]
            print(f"[交互] 全交互: {len(pop_b)}×{len(pop_rc)}={total_pairs} 对 → "
                  f"生成 {len(unique_candidates)} 个候选, 列数 min={min(cand_cols)}, max={max(cand_cols)}")

        return unique_candidates


# ============================================================================
# 分支机制
# ============================================================================

class BranchManager:
    def __init__(self, data, seeds, n_pop, max_generations,
                 lambda_period=5, epsilon=0.01, delta=2.0,
                 min_rows=4, max_rows=100, min_cols=3, max_cols=30,
                 seed=42):
        self.data = data
        self.seeds = seeds
        self.n_pop = n_pop
        self.max_generations = max_generations
        self.lambda_period = lambda_period
        self.epsilon = epsilon
        self.delta = delta
        self.min_rows = min_rows
        self.max_rows = max_rows
        self.min_cols = min_cols
        self.max_cols = max_cols
        self.seed = seed

        self.f_history = []
        self.best_volume = None
        self.last_branch_gen = -10

    def check_and_branch(self, pop_b, generation):
        if generation - self.last_branch_gen < self.lambda_period:
            return None

        if generation < self.lambda_period or generation % self.lambda_period != 0:
            return None
        if not pop_b:
            return None

        best_b = max(pop_b, key=lambda x: x.f)
        self.f_history.append(best_b.f)

        if len(self.f_history) < 2 * self.lambda_period:
            return None

        ma_recent = np.mean(self.f_history[-self.lambda_period:])
        ma_prev = np.mean(self.f_history[-2 * self.lambda_period:-self.lambda_period])

        dma = abs(ma_recent - ma_prev) / (ma_prev + 1e-8)

        if dma < self.epsilon:
            if self.best_volume is None:
                self.best_volume = best_b.volume

            volume_limit = int(self.best_volume * self.delta)

            from copy import deepcopy
            branch_algo = BEBUO(
                data=self.data, seeds=self.seeds,
                n_pop=self.n_pop, max_generations=self.max_generations - generation,
                lambda_period=self.lambda_period, epsilon=self.epsilon, delta=self.delta,
                min_rows=self.min_rows, max_rows=self.max_rows,
                min_cols=self.min_cols, max_cols=self.max_cols,
                volume_limit=volume_limit, seed=self.seed + generation
            )
            branch_algo.pop_b = deepcopy(pop_b)
            branch_algo.pop_rc = [RCIndividual(b.rows, b.cols, self.data) for b in branch_algo.pop_b]
            branch_algo._update_rc_fitness()
            branch_algo.volume_limit = volume_limit

            self.last_branch_gen = generation

            print(f"\n[分支触发] 第{generation}代, dMA={dma:.6f}, V_limit={volume_limit}")
            return branch_algo

        return None


# ============================================================================
# 主算法 BEBUO
# ============================================================================

class BEBUO:
    def __init__(self, data, seeds,
                 n_pop=100,
                 max_generations=100,
                 lambda_period=5,
                 epsilon=0.01,
                 delta=2.0,
                 min_rows=4,
                 max_rows=100,
                 min_cols=3,
                 max_cols=30,
                 volume_limit=None,
                 seed=42):

        self.data = data
        self.seeds = seeds
        self.n_pop = n_pop
        self.max_generations = max_generations
        self.min_rows = min_rows
        self.max_rows = max_rows
        self.min_cols = min_cols
        self.max_cols = max_cols
        self.volume_limit = volume_limit
        self.seed = seed

        np.random.seed(seed)
        random.seed(seed)

        self.rc_evolution = RCEvolution(
            data, data.shape[0], data.shape[1],
            min_rows=min_rows, max_rows=max_rows,
            min_cols=min_cols, max_cols=max_cols,
            seed=seed
        )
        self.b_evolution = BEvolution(
            data,
            min_rows=min_rows, max_rows=max_rows,
            min_cols=min_cols, max_cols=max_cols,
            seed=seed
        )
        self.interaction = Interaction(
            data,
            min_rows=min_rows, max_rows=max_rows,
            min_cols=min_cols, max_cols=max_cols,
            seed=seed
        )
        self.branch_manager = BranchManager(
            data, seeds, n_pop, max_generations,
            lambda_period, epsilon, delta,
            min_rows, max_rows, min_cols, max_cols,
            seed
        )

        self.pop_b = []
        self.pop_rc = []
        self.branches = []
        self.all_results = []

        self._initialize_populations()

    def _initialize_populations(self):
        if not self.seeds:
            print("错误: 没有种子数据！")
            return

        n_seeds = min(self.n_pop, len(self.seeds))
        selected_seeds = random.sample(self.seeds, n_seeds)

        seed_cols = [len(seed['cols']) for seed in selected_seeds]
        print(f"\n📊 初始化种子统计:")
        print(f"   种子列数分布: min={min(seed_cols)}, max={max(seed_cols)}, mean={np.mean(seed_cols):.1f}")

        for seed in selected_seeds:
            rows = seed.get('rows', [])
            cols = seed.get('cols', [])
            if len(rows) >= self.min_rows and len(cols) >= self.min_cols:
                self.pop_b.append(Bicluster(rows, cols, self.data))
                self.pop_rc.append(RCIndividual(rows, cols, self.data))

        while len(self.pop_b) < self.n_pop and self.pop_b:
            template = random.choice(self.pop_b)
            self.pop_b.append(template.copy())
            self.pop_rc.append(RCIndividual(template.rows, template.cols, self.data))

        self._update_rc_fitness()

        b_cols = [len(b.cols) for b in self.pop_b]
        rc_cols = [len(rc.cols) for rc in self.pop_rc]
        print(f"\n📊 初始化后种群统计:")
        print(f"   Pop-B 列数: min={min(b_cols)}, max={max(b_cols)}, mean={np.mean(b_cols):.1f}")
        print(f"   Pop-RC 列数: min={min(rc_cols)}, max={max(rc_cols)}, mean={np.mean(rc_cols):.1f}")
        print(f"初始化完成: Pop-B = {len(self.pop_b)}, Pop-R&C = {len(self.pop_rc)}")

    def _update_rc_fitness(self):
        for rc in self.pop_rc:
            rc.fitness = FitnessRC.compute(rc, self.pop_b, self.min_cols)

    def _apply_volume_constraint(self, b):
        if self.volume_limit is not None:
            return b.volume <= self.volume_limit
        return True

    def run(self, true_rows=None, true_cols=None, data_idx=1, noise=0):
        print("\n" + "=" * 60)
        print("BEBUO 主算法开始")
        if self.volume_limit:
            print(f"分支模式: 体积限制 ≤ {self.volume_limit}")
        print("=" * 60)

        for gen in range(self.max_generations):
            # 1. 进化 Pop-R&C
            if self.pop_rc and self.pop_b:
                self.pop_rc = self.rc_evolution.evolve(self.pop_rc, self.pop_b)

            # 2. 生成子代
            offspring = self.b_evolution.evolve(self.pop_b, self.pop_rc, self.n_pop)

            # 3. 交互生成候选
            candidates = self.interaction.generate_candidates(self.pop_b, self.pop_rc, generation=gen)

            # 4. 合并并选择下一代 Pop-B
            combined = self.pop_b + offspring + candidates
            if self.volume_limit:
                combined = [b for b in combined if self._apply_volume_constraint(b)]

            self.pop_b = self.b_evolution.environment_selection(combined, self.n_pop)

            # 5. 更新 RC 适应度
            if self.pop_rc and self.pop_b:
                self._update_rc_fitness()

            # 6. 输出
            if self.pop_b and gen % 20 == 0:
                best_b = max(self.pop_b, key=lambda x: x.f)
                avg_rc = np.mean([rc.fitness for rc in self.pop_rc]) if self.pop_rc else 0
                print(f"Gen {gen:3d}: best_msr={best_b.msr:.6f}, best_vol={best_b.volume}, "
                      f"best_cols={len(best_b.cols)}, best_f={best_b.f:.2f}, avg_rc_fitness={avg_rc:.4f}")

                if true_rows is not None and true_cols is not None:
                    rec, rel, _, _ = evaluate_bicluster(best_b, true_rows, true_cols)
                    print(f"        recovery={rec:.4f}, relevance={rel:.4f}")

            # 7. 分支检查（仅主分支）
            if self.volume_limit is None:
                branch = self.branch_manager.check_and_branch(self.pop_b, gen)
                if branch:
                    self.branches.append(branch)

        # 收集结果
        for b in self.pop_b:
            if b.f > 0:
                self.all_results.append((b.f, b))

        for branch in self.branches:
            print(f"\n启动分支算法...")
            branch_result = branch.run(true_rows, true_cols, data_idx, noise)
            if branch_result:
                self.all_results.append((branch_result.f, branch_result))

        if self.all_results:
            best_f, best_b = max(self.all_results, key=lambda x: x[0])
        else:
            best_f, best_b = -float('inf'), None

        print("\n" + "=" * 60)
        if best_b:
            print(f"算法完成！最优结果: f={best_f:.2f}, MSR={best_b.msr:.4f}, Volume={best_b.volume}")
            print(f"行数={len(best_b.rows)}, 列数={len(best_b.cols)}")

            if true_rows is not None and true_cols is not None:
                recovery, relevance, row_jaccard, col_jaccard = evaluate_bicluster(best_b, true_rows, true_cols)
                print(f"\n与真实双聚类对比:")
                print(f"  真实行数: {len(true_rows)}, 真实列数: {len(true_cols)}")
                print(f"  Recovery: {recovery:.4f}")
                print(f"  Relevance: {relevance:.4f}")
                print(f"  行 Jaccard: {row_jaccard:.4f}")
                print(f"  列 Jaccard: {col_jaccard:.4f}")

                save_results_to_csv(best_b, true_rows, true_cols, data_idx, noise)
        else:
            print("算法完成！未找到有效结果。")
        print("=" * 60)

        return best_b


# ============================================================================
# 保存结果到 CSV
# ============================================================================

def save_results_to_csv(bicluster, true_rows, true_cols, data_idx=1, noise=0):
    os.makedirs("results", exist_ok=True)

    found_rows = set(bicluster.rows)
    found_cols = set(bicluster.cols)
    true_rows_set = set(true_rows)
    true_cols_set = set(true_cols)

    results = []

    results.append(['属性', '值'])
    results.append(['数据索引', data_idx])
    results.append(['噪声水平', noise])
    results.append(['找到的行数', len(bicluster.rows)])
    results.append(['找到的列数', len(bicluster.cols)])
    results.append(['MSR', bicluster.msr])
    results.append(['体积 V', bicluster.volume])
    results.append(['综合评分 f = V/MSR', bicluster.f])
    results.append(['找到的行索引', ','.join(map(str, sorted(bicluster.rows)))])
    results.append(['找到的列索引', ','.join(map(str, sorted(bicluster.cols)))])

    results.append(['真实行数', len(true_rows)])
    results.append(['真实列数', len(true_cols)])
    results.append(['真实行索引', ','.join(map(str, sorted(true_rows)))])
    results.append(['真实列索引', ','.join(map(str, sorted(true_cols)))])

    recovery, relevance, row_jaccard, col_jaccard = evaluate_bicluster(bicluster, true_rows, true_cols)
    results.append(['Recovery', recovery])
    results.append(['Relevance', relevance])
    results.append(['行 Jaccard', row_jaccard])
    results.append(['列 Jaccard', col_jaccard])

    correct_rows = found_rows & true_rows_set
    correct_cols = found_cols & true_cols_set
    missed_rows = true_rows_set - found_rows
    missed_cols = true_cols_set - found_cols
    extra_rows = found_rows - true_rows_set
    extra_cols = found_cols - true_cols_set

    results.append(['正确找回的行', ','.join(map(str, sorted(correct_rows)))])
    results.append(['正确找回的列', ','.join(map(str, sorted(correct_cols)))])
    results.append(['未找回的行', ','.join(map(str, sorted(missed_rows)))])
    results.append(['未找回的列', ','.join(map(str, sorted(missed_cols)))])
    results.append(['多余的行', ','.join(map(str, sorted(extra_rows)))])
    results.append(['多余的列', ','.join(map(str, sorted(extra_cols)))])

    output_path = f"results/final_bicluster_noise{noise}_{data_idx}.csv"
    df = pd.DataFrame(results[1:], columns=results[0])
    df.to_csv(output_path, index=False)
    print(f"\n结果已保存到: {output_path}")


# ============================================================================
# 加载函数
# ============================================================================

def load_true_indices(file_path):
    with open(file_path, 'r') as f:
        lines = f.readlines()
    rows = [int(x.strip()) for x in lines[0].strip().split(',')]
    cols = [int(x.strip()) for x in lines[1].strip().split(',')]
    return rows, cols


def load_seeds(csv_path):
    if not os.path.exists(csv_path):
        print(f"错误: 文件不存在 {csv_path}")
        return []

    df = pd.read_csv(csv_path)
    seeds = []

    for _, row in df.iterrows():
        try:
            rows_str = str(row['row_indices'])
            cols_str = str(row['col_indices'])

            rows = [int(x) for x in rows_str.split(',') if x.strip()] if rows_str not in ['nan', ''] else []
            cols = [int(x) for x in cols_str.split(',') if x.strip()] if cols_str not in ['nan', ''] else []

            if len(rows) >= 4 and len(cols) >= 3:
                seeds.append({'rows': rows, 'cols': cols})
        except Exception:
            continue

    return seeds


def load_data(file_path):
    return pd.read_csv(file_path, header=None).values.astype(float)


# ============================================================================
# 处理单个数据文件
# ============================================================================

def process_single_file(data_file, seed_file, index_file, noise, idx, output_dir="results"):
    print("\n" + "=" * 80)
    print(f"处理: 噪声={noise}, 文件索引={idx}")
    print("=" * 80)

    if not os.path.exists(data_file):
        print(f"错误: 数据文件不存在 {data_file}")
        return None

    data = load_data(data_file)
    m, n = data.shape
    print(f"数据维度: {m} 行 × {n} 列")

    if not os.path.exists(seed_file):
        print(f"错误: 种子文件不存在 {seed_file}")
        return None

    seeds = load_seeds(seed_file)
    print(f"种子数量: {len(seeds)}")

    if len(seeds) == 0:
        print("错误: 没有找到有效的种子！")
        return None

    if not os.path.exists(index_file):
        print(f"错误: 真实索引文件不存在 {index_file}")
        true_rows, true_cols = None, None
    else:
        true_rows, true_cols = load_true_indices(index_file)
        print(f"真实双聚类: {len(true_rows)} 行 × {len(true_cols)} 列")

    bebuo = BEBUO(
        data=data, seeds=seeds,
        n_pop=100, max_generations=100,
        lambda_period=5, epsilon=0.01, delta=2.0,
        min_rows=4, max_rows=m,
        min_cols=3, max_cols=n,
        seed=42
    )

    best = bebuo.run(true_rows, true_cols, idx, noise)

    return best


# ============================================================================
# 主程序
# ============================================================================

def main():
    print("=" * 80)
    print("BEBUO 主算法 - 基于扩展种子的双种群协同进化（自适应变异率 + 最差个体替换）")
    print("=" * 80)

    base_data_dir = "laohuangdata/noiseshift"
    base_seed_dir = "final_seeds"
    base_index_dir = "laohuangdata/noiseshift"

    # 噪声水平列表
    noise_levels = [0, 0.02, 0.04, 0.06, 0.08, 0.1]

    # 存储所有结果
    all_results = []

    for noise in noise_levels:
        print("\n" + "=" * 80)
        print(f"处理噪声水平: {noise}")
        print("=" * 80)

        # 每个噪声水平有 10 个文件
        for idx in range(1, 11):
            data_file = f"{base_data_dir}/shift20backmatrixnoise{noise}-{idx}.txt"
            seed_file = f"{base_seed_dir}/final_seeds_noise{noise}_{idx}.csv"
            index_file = f"{base_index_dir}/shift20noiseindex{noise}-{idx}.txt"

            # 检查文件是否存在
            if not os.path.exists(data_file):
                print(f"  警告: 数据文件不存在 {data_file}")
                continue
            if not os.path.exists(seed_file):
                print(f"  警告: 种子文件不存在 {seed_file}")
                continue
            if not os.path.exists(index_file):
                print(f"  警告: 索引文件不存在 {index_file}")
                continue

            print(f"\n处理: 噪声={noise}, 索引={idx}")
            print(f"  数据文件: {data_file}")
            print(f"  种子文件: {seed_file}")
            print(f"  索引文件: {index_file}")

            # 处理单个文件
            best = process_single_file(data_file, seed_file, index_file, noise, idx)

            if best:
                all_results.append({
                    'noise': noise,
                    'idx': idx,
                    'volume': best.volume,
                    'msr': best.msr,
                    'f': best.f,
                    'n_rows': len(best.rows),
                    'n_cols': len(best.cols),
                    'recovery': evaluate_bicluster(best,
                                                   load_true_indices(index_file)[0],
                                                   load_true_indices(index_file)[1])[0]
                })

    # 打印汇总统计
    print("\n" + "=" * 80)
    print("所有数据处理完成！汇总统计:")
    print("=" * 80)

    # 转换为 DataFrame 并保存
    import pandas as pd
    df_results = pd.DataFrame(all_results)

    if len(df_results) > 0:
        print("\n按噪声水平统计:")
        print(df_results.groupby('noise').agg({
            'volume': ['mean', 'std'],
            'f': ['mean', 'std'],
            'recovery': ['mean', 'std'],
            'n_rows': 'mean',
            'n_cols': 'mean'
        }).round(4))

        # 保存到 CSV
        df_results.to_csv("results/all_results_summary.csv", index=False)
        print("\n详细结果已保存到: results/all_results_summary.csv")
    else:
        print("没有成功处理任何文件！")


if __name__ == "__main__":
    main()