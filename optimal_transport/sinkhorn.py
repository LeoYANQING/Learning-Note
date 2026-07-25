import numpy as np

# 1. 准备已知数据
r = np.array([3.0, 7.0])  # 供应量 (工厂 A, B)
c = np.array([4.0, 6.0])  # 需求量 (门店 X, Y)
C = np.array([[2.0, 5.0], 
              [4.0, 1.0]]) # 成本矩阵

# 2. Sinkhorn 算法参数
epsilon = 1.0  # 控制模糊度的参数
n_iters = 100  # 交替迭代的次数

# 3. 将成本转化为“亲和力”矩阵 K
# 公式: K = exp(-C / epsilon)
K = np.exp(-C / epsilon)

# 初始化列缩放系数 v (行缩放系数 u 会在循环中计算)
v = np.ones(len(c))

# 4. 开始 Sinkhorn 交替缩放迭代
for i in range(n_iters):
    # 第一步：更新行系数 u，强行满足供应量 r
    u = r / np.dot(K, v)
    
    # 第二步：更新列系数 v，强行满足需求量 c
    v = c / np.dot(K.T, u)

# 5. 计算最终的运输方案 P
# 公式: P = diag(u) * K * diag(v)
P = np.diag(u) @ K @ np.diag(v)

print("--- Sinkhorn 算法结果 ---")
print("最终运输方案矩阵 P:")
print(np.round(P, 2))
print("Sinkhorn 总成本:", np.round(np.sum(P * C), 2))