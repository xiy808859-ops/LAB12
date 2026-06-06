# decision_tree/decision_tree_train.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 获取当前脚本所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.dirname(current_dir)
data_dir = os.path.join(base_dir, 'data')

# 加载数据
X_train = pd.read_csv(os.path.join(data_dir, 'X_train.csv'))
y_train = pd.read_csv(os.path.join(data_dir, 'y_train.csv')).squeeze()

print("="*50)
print("决策树模型训练")
print("="*50)
print(f"训练集大小: {X_train.shape}")

# 只选择数值型列
numeric_columns = X_train.select_dtypes(include=[np.number]).columns.tolist()
X_train = X_train[numeric_columns]

# 训练决策树模型
print("\n开始训练决策树模型...")
model = DecisionTreeRegressor(
    random_state=42, 
    max_depth=10,  # 限制深度，避免过拟合
    min_samples_split=10,
    min_samples_leaf=5
)
model.fit(X_train, y_train)

# 训练集预测和评估
y_train_pred = model.predict(X_train)
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
train_mae = mean_absolute_error(y_train, y_train_pred)
train_r2 = r2_score(y_train, y_train_pred)

print("\n训练集性能评估:")
print("-"*50)
print(f"训练集 - RMSE: {train_rmse:.4f}, MAE: {train_mae:.4f}, R²: {train_r2:.4f}")

# 保存模型
joblib.dump(model, os.path.join(current_dir, 'decision_tree_model.pkl'))
print(f"\n模型已保存到: {os.path.join(current_dir, 'decision_tree_model.pkl')}")

# 保存特征列名，供验证和测试使用
feature_columns = X_train.columns.tolist()
joblib.dump(feature_columns, os.path.join(current_dir, 'feature_columns.pkl'))
print(f"特征列名已保存到: {os.path.join(current_dir, 'feature_columns.pkl')}")

# ========== 绘图 ==========
# 1. 训练集真实值 vs 预测值
plt.figure(figsize=(8, 6))
plt.scatter(y_train, y_train_pred, alpha=0.5, s=20, c='steelblue', edgecolors='white', linewidth=0.5)
min_val = min(y_train.min(), y_train_pred.min())
max_val = max(y_train.max(), y_train_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='理想线')
plt.xlabel('真实值', fontsize=12)
plt.ylabel('预测值', fontsize=12)
plt.title(f'决策树训练集：真实值 vs 预测值\nR² = {train_r2:.4f}', fontsize=14)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(current_dir, 'train_true_vs_pred.png'), dpi=150, bbox_inches='tight')
plt.close()

# 2. 特征关系图（特征重要性）
importances = model.feature_importances_
feature_names = X_train.columns
sorted_idx = np.argsort(importances)[-15:]  # 取前15个
plt.figure(figsize=(10, 8))
plt.barh(range(len(sorted_idx)), importances[sorted_idx], color='steelblue')
plt.yticks(range(len(sorted_idx)), feature_names[sorted_idx])
plt.xlabel('importance', fontsize=12)
plt.ylabel('feature', fontsize=12)
plt.title('Decision Tree: Feature Importance', fontsize=14)
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(current_dir, 'feature_importance.png'), dpi=150, bbox_inches='tight')
plt.close()

# 3. 训练集误差分布图
residuals = y_train - y_train_pred
plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='零误差线')
plt.axvline(x=residuals.mean(), color='orange', linestyle='-', linewidth=2, 
           label=f'均值: {residuals.mean():.2f}')
plt.xlabel('残差', fontsize=12)
plt.ylabel('频数', fontsize=12)
plt.title(f'决策树训练集：误差分布\n均值={residuals.mean():.2f}, 标准差={residuals.std():.2f}', fontsize=14)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(current_dir, 'train_error_distribution.png'), dpi=150, bbox_inches='tight')
plt.close()

# 4. 决策树可视化图（树形结构）
plt.figure(figsize=(20, 12))
plot_tree(
    model, 
    feature_names=feature_names,
    filled=True, 
    rounded=True,
    fontsize=8,
    max_depth=3  # 限制显示深度，避免图像过于复杂
)
plt.title('Decision tree structure visualization', fontsize=16)
plt.tight_layout()
plt.savefig(os.path.join(current_dir, 'decision_tree_structure.png'), dpi=150, bbox_inches='tight')
plt.close()

# 5. 决策树深度与性能关系图（可选）
depths = range(1, 21)
train_scores = []
val_scores = []

# 使用训练集的一部分作为验证集来评估不同深度
from sklearn.model_selection import train_test_split
X_train_sub, X_val_sub, y_train_sub, y_val_sub = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42
)

for depth in depths:
    temp_model = DecisionTreeRegressor(random_state=42, max_depth=depth, min_samples_split=10)
    temp_model.fit(X_train_sub, y_train_sub)
    train_r2_temp = r2_score(y_train_sub, temp_model.predict(X_train_sub))
    val_r2_temp = r2_score(y_val_sub, temp_model.predict(X_val_sub))
    train_scores.append(train_r2_temp)
    val_scores.append(val_r2_temp)

plt.figure(figsize=(10, 6))
plt.plot(depths, train_scores, marker='o', label='训练集R²', linewidth=2)
plt.plot(depths, val_scores, marker='s', label='验证集R²', linewidth=2)
plt.xlabel('决策树最大深度', fontsize=12)
plt.ylabel('R²分数', fontsize=12)
plt.title('决策树深度与模型性能关系', fontsize=14)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(current_dir, 'depth_performance.png'), dpi=150, bbox_inches='tight')
plt.close()

# 保存训练集评估指标
metrics = pd.DataFrame({
    'Dataset': ['训练集'],
    'RMSE': [train_rmse],
    'MAE': [train_mae],
    'R2': [train_r2]
})
metrics.to_csv(os.path.join(current_dir, 'train_metrics.csv'), index=False)

print("\n训练图表已保存:")
print("  - train_true_vs_pred.png (训练集真实值vs预测值)")
print("  - feature_importance.png (特征重要性)")
print("  - train_error_distribution.png (训练集误差分布)")
print("  - decision_tree_structure.png (决策树结构可视化)")
print("  - depth_performance.png (深度与性能关系图)")
print("  - train_metrics.csv (训练集评估指标)")
print("\n决策树模型训练完成！")