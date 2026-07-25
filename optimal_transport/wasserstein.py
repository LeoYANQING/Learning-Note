from scipy.optimize import linprog
import numpy as np

# 1. 目标函数：总运费最低
# 我们把 2x2 的矩阵展平成一维列表: [T_AX, T_AY, T_BX, T_BY]
c_obj = [2, 5, 4, 1]

# 2. 限制条件 (等式约束 A_eq * T = b_eq)
# 每一行代表一个方程的系数，对应未知数顺序 [T_AX, T_AY, T_BX, T_BY]
A_eq = [
    [1, 1, 0, 0],  # 方程 1: 工厂 A 供 3 吨 (T_AX + T_AY = 3)
    [0, 0, 1, 1],  # 方程 2: 工厂 B 供 7 吨 (T_BX + T_BY = 7)
    [1, 0, 1, 0],  # 方程 3: 门店 X 需 4 吨 (T_AX + T_BX = 4)
    [0, 1, 0, 1]   # 方程 4: 门店 Y 需 6 吨 (T_AY + T_BY = 6)
]
b_eq = [3, 7, 4, 6] # 方程右边的常数

# 3. 边界条件: 所有运输量必须 >= 0
bounds = [(0, None), (0, None), (0, None), (0, None)]

# 4. 求解线性规划 (使用单纯形法改进的高效算法)
res = linprog(c_obj, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')

print("\n--- 传统最优传输 (线性规划) 结果 ---")
if res.success:
    # 将一维结果重新变回 2x2 矩阵以便观察
    optimal_T = np.round(res.x.reshape(2, 2), 2)
    print("绝对完美的运输方案 T:")
    print(optimal_T)
    print("最低总成本:", res.fun)
else:
    print("求解失败")