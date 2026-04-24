import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
import os
import matplotlib as mpl

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'KaiTi', 'Arial Unicode MS']  # 使用支持中文的字体
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号

# 1. 读取当前目录中的Excel数据
file_path = 'data.xlsx'  # 当前目录中的文件

# 检查文件是否存在
if not os.path.exists(file_path):
    print(f"错误: 文件 '{file_path}' 不存在！请确保文件在当前目录中。")
    exit()

try:
    df = pd.read_excel(file_path)
except Exception as e:
    print(f"读取文件时出错: {e}")
    exit()

# 2. 数据检查
print("数据前5行:")
print(df.head())
print("\n数据统计描述:")
print(df.describe())

# 检查是否有足够的列
if len(df.columns) < 2:
    print("错误: Excel文件至少需要两列（小区编号和CGEI数值）")
    exit()

# 3. 提取CGEI数据
# 假设第一列是小区编号，第二列是CGEI数值
df.columns = ['小区编号', 'CGEI']  # 重命名列以便清晰
X = df[['CGEI']].values  # 提取CGEI列并转换为二维数组

# 4. 执行K-means聚类
try:
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)  # 设置聚类数为4
    clusters = kmeans.fit_predict(X)  # 执行聚类
except Exception as e:
    print(f"聚类过程中出错: {e}")
    exit()

# 5. 获取聚类中心并排序
cluster_centers = kmeans.cluster_centers_.flatten()  # 获取聚类中心值
sorted_indices = np.argsort(cluster_centers)[::-1]  # 从大到小排序的索引

# 6. 创建等级映射
# 根据聚类中心大小分配等级标签
grade_mapping = {}
grades = ['长势极好', '好', '一般', '差']
for i, idx in enumerate(sorted_indices):
    grade_mapping[idx] = grades[i]

# 7. 将聚类结果和等级标签添加到数据框
df['Cluster'] = clusters
df['长势等级'] = df['Cluster'].map(grade_mapping)

# 8. 结果可视化
plt.figure(figsize=(12, 8))

# 直方图 - 按等级着色
plt.subplot(2, 1, 1)
sns.histplot(data=df, x='CGEI', hue='长势等级',
             palette=['darkgreen', 'lightgreen', 'orange', 'red'],
             kde=True, element='step', stat='density', common_norm=False)
plt.title('CGEI分布与长势等级')
plt.xlabel('CGEI值')
plt.ylabel('密度')

# 箱线图 - 按等级分组
plt.subplot(2, 1, 2)
# 修复FutureWarning: 使用hue参数并设置legend=False
sns.boxplot(data=df, x='长势等级', y='CGEI', hue='长势等级',
            order=grades,  # 按等级顺序排列
            palette=['darkgreen', 'lightgreen', 'orange', 'red'],
            legend=False)  # 不显示图例
plt.title('各长势等级的CGEI分布')
plt.xlabel('长势等级')
plt.ylabel('CGEI值')

plt.tight_layout()
plt.savefig('CGEI聚类结果.png', dpi=300)

# 尝试显示图表，如果失败则只保存不显示
try:
    plt.show()
except Exception as e:
    print(f"显示图表时出错: {e}")
    print("图表已保存为 'CGEI聚类结果.png'，请查看文件")

# 9. 结果统计
print("\n各等级统计信息:")
print(df.groupby('长势等级')['CGEI'].agg(['count', 'min', 'max', 'mean', 'std']))

print("\n聚类中心与等级对应关系:")
for i, center in enumerate(cluster_centers):
    cluster_idx = np.where(sorted_indices == i)[0][0]
    print(f"聚类{i}: 中心值={center:.4f} -> {grades[cluster_idx]}")

# 10. 保存结果到新Excel文件
output_file = 'CGEI聚类结果.xlsx'
try:
    df.to_excel(output_file, index=False)
    print(f"\n结果已保存到: {output_file}")
except Exception as e:
    print(f"保存结果时出错: {e}")

# 11. 显示最终结果
print("\n最终结果预览:")
print(df[['小区编号', 'CGEI', '长势等级']].head(10))