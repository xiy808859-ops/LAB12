# eda.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 创建必要的目录
os.makedirs('data', exist_ok=True)
os.makedirs('reports/figures', exist_ok=True)

# 加载数据
df = pd.read_csv('data/life_expectancy_data.csv')
print("="*60)
print("数据探索性分析 (EDA)")
print("="*60)
print(f"数据形状: {df.shape}")
print(f"列名: {df.columns.tolist()}")

# 1. 数据基本信息
print("\n" + "="*60)
print("1. 数据基本信息")
print("="*60)
print(df.info())

# 2. 缺失值分析
print("\n" + "="*60)
print("2. 缺失值分析")
print("="*60)
missing_values = df.isnull().sum()
missing_percentage = (missing_values / len(df)) * 100
missing_df = pd.DataFrame({
    '缺失值数量': missing_values,
    '缺失百分比': missing_percentage
})
print(missing_df[missing_df['缺失值数量'] > 0])

# 3. 处理缺失值
print("\n" + "="*60)
print("3. 处理缺失值")
print("="*60)
numeric_cols = df.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())
print("缺失值已用中位数填充")

# 4. 目标变量分析
target = 'Life expectancy '
print(f"\n目标变量: {target}")
print(f"描述统计:\n{df[target].describe()}")

# 5. 特征分析 - 确定最重要的特征
print("\n" + "="*60)
print("4. 特征重要性分析")
print("="*60)

# 准备数据
features = df.drop(columns=[target, 'Country'])
features = pd.get_dummies(features, columns=['Status'], drop_first=True)

# 计算与目标变量的相关性
correlations = {}
for col in features.columns:
    if col in df.columns:
        corr = df[col].corr(df[target])
    else:
        corr = features[col].corr(df[target])
    correlations[col] = abs(corr)

# 按相关性排序
feature_importance = pd.DataFrame({
    'Feature': list(correlations.keys()),
    'Correlation': list(correlations.values())
}).sort_values('Correlation', ascending=False)

print("\n特征与目标变量的相关性（绝对值）:")
print(feature_importance.head(15))

# 保存特征重要性
feature_importance.to_csv('reports/feature_importance.csv', index=False)

# 6. 数据分割
print("\n" + "="*60)
print("5. 数据分割 (60%训练, 20%测试, 20%仿真)")
print("="*60)

X = features
y = df[target]

# 第一次分割
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42
)

# 第二次分割
X_test, X_sim, y_test, y_sim = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)

print(f"训练集: {X_train.shape}")
print(f"测试集: {X_test.shape}")
print(f"仿真集: {X_sim.shape}")

# 保存数据
X_train.to_csv('data/X_train.csv', index=False)
X_test.to_csv('data/X_test.csv', index=False)
X_sim.to_csv('data/X_sim.csv', index=False)
y_train.to_csv('data/y_train.csv', index=False)
y_test.to_csv('data/y_test.csv', index=False)
y_sim.to_csv('data/y_sim.csv', index=False)

# 7. 可视化
print("\n" + "="*60)
print("6. 生成可视化图表")
print("="*60)

# 图1: 目标变量分布
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.hist(df[target], bins=30, edgecolor='black', alpha=0.7, color='steelblue')
plt.xlabel('Life expectancy')
plt.ylabel('Frequency')
plt.title('Life expectancy distribution')

plt.subplot(1, 2, 2)
plt.boxplot([df[df['Status']=='Developed'][target], 
             df[df['Status']=='Developing'][target]], 
            labels=['developed country', 'developing country'])
plt.ylabel('Life expectancy')
plt.title('Life expectancy in different countries')
plt.tight_layout()
plt.savefig('reports/figures/target_distribution.png', dpi=150)
plt.close()

# 图2: 相关性热图
plt.figure(figsize=(14, 12))
numeric_features = features.select_dtypes(include=[np.number])
corr_matrix = numeric_features.corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', 
            cmap='coolwarm', center=0, square=True, 
            linewidths=0.5, cbar_kws={"shrink": 0.8})
plt.title('Feature Correlation Heatmap', fontsize=14)
plt.tight_layout()
plt.savefig('reports/figures/correlation_heatmap.png', dpi=150)
plt.close()

# 图3: 特征重要性条形图
plt.figure(figsize=(12, 8))
top_features = feature_importance.head(15)
plt.barh(range(len(top_features)), top_features['Correlation'].values, color='steelblue')
plt.yticks(range(len(top_features)), top_features['Feature'].values)
plt.xlabel('absolute value of correlation coefficient')
plt.title('The 15 features most correlated with the target variable')
plt.tight_layout()
plt.savefig('reports/figures/top_features.png', dpi=150)
plt.close()

print("\n" + "="*60)
print("EDA完成！")
print("生成的文件:")
print("  - data/X_train.csv, X_test.csv, X_sim.csv")
print("  - data/y_train.csv, y_test.csv, y_sim.csv")
print("  - reports/feature_importance.csv")
print("  - reports/figures/")
print("="*60)