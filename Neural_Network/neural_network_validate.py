# neural_network/neural_network_validate.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 设置随机种子
tf.random.set_seed(42)
np.random.seed(42)

# 获取当前脚本所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.dirname(current_dir)
data_dir = os.path.join(base_dir, 'data')

# 加载数据（验证集）
X_val = pd.read_csv(os.path.join(data_dir, 'X_sim.csv'))
y_val = pd.read_csv(os.path.join(data_dir, 'y_sim.csv')).squeeze()

print("="*50)
print("神经网络模型验证")
print("="*50)
print(f"验证集大小: {X_val.shape}")

# 加载训练好的模型和scaler
model_path = os.path.join(current_dir, 'neural_network_model.keras')
scaler_path = os.path.join(current_dir, 'scaler.pkl')

if not os.path.exists(model_path):
    print(f"错误: 模型文件 {model_path} 不存在，请先运行 neural_network_train.py")
    exit(1)

model = keras.models.load_model(model_path)
scaler = joblib.load(scaler_path)
print(f"模型已加载: {model_path}")
print(f"标准化器已加载: {scaler_path}")

# 加载训练时使用的特征列名
feature_columns_path = os.path.join(current_dir, 'feature_columns.pkl')
if os.path.exists(feature_columns_path):
    feature_columns = joblib.load(feature_columns_path)
    X_val = X_val[feature_columns]
    print(f"使用特征列: {len(feature_columns)} 个")
else:
    numeric_columns = X_val.select_dtypes(include=[np.number]).columns.tolist()
    X_val = X_val[numeric_columns]
    print(f"使用数值型列: {len(numeric_columns)} 个")

# 标准化验证集
X_val_scaled = scaler.transform(X_val)

# 预测验证集
y_val_pred = model.predict(X_val_scaled).flatten()

# 评估指标
val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
val_mae = mean_absolute_error(y_val, y_val_pred)
val_r2 = r2_score(y_val, y_val_pred)

print("\n验证集性能评估:")
print("-"*50)
print(f"验证集 - RMSE: {val_rmse:.4f}, MAE: {val_mae:.4f}, R²: {val_r2:.4f}")

# ========== 绘图 ==========
# 1. 验证集真实值 vs 预测值
plt.figure(figsize=(8, 6))
plt.scatter(y_val, y_val_pred, alpha=0.5, s=20, c='steelblue', edgecolors='white', linewidth=0.5)
min_val = min(y_val.min(), y_val_pred.min())
max_val = max(y_val.max(), y_val_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='理想线')
plt.xlabel('真实值', fontsize=12)
plt.ylabel('预测值', fontsize=12)
plt.title(f'神经网络验证集：真实值 vs 预测值\nR² = {val_r2:.4f}', fontsize=14)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(current_dir, 'val_true_vs_pred.png'), dpi=150, bbox_inches='tight')
plt.close()

# 2. 验证集误差分布图
residuals = y_val - y_val_pred
plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='零误差线')
plt.axvline(x=residuals.mean(), color='orange', linestyle='-', linewidth=2, 
           label=f'均值: {residuals.mean():.2f}')
plt.xlabel('残差', fontsize=12)
plt.ylabel('频数', fontsize=12)
plt.title(f'神经网络验证集：误差分布\n均值={residuals.mean():.2f}, 标准差={residuals.std():.2f}', fontsize=14)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(current_dir, 'val_error_distribution.png'), dpi=150, bbox_inches='tight')
plt.close()

# 3. 验证集残差 vs 预测值图
plt.figure(figsize=(8, 6))
plt.scatter(y_val_pred, residuals, alpha=0.5, s=20, c='steelblue', edgecolors='white', linewidth=0.5)
plt.axhline(y=0, color='red', linestyle='--', linewidth=2, label='零误差线')
plt.xlabel('预测值', fontsize=12)
plt.ylabel('残差', fontsize=12)
plt.title('神经网络验证集：残差 vs 预测值', fontsize=14)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(current_dir, 'val_residuals_vs_pred.png'), dpi=150, bbox_inches='tight')
plt.close()

# 保存验证集评估指标
metrics = pd.DataFrame({
    'Dataset': ['验证集'],
    'RMSE': [val_rmse],
    'MAE': [val_mae],
    'R2': [val_r2]
})
metrics.to_csv(os.path.join(current_dir, 'val_metrics.csv'), index=False)

print("\n验证图表已保存:")
print("  - val_true_vs_pred.png (验证集真实值vs预测值)")
print("  - val_error_distribution.png (验证集误差分布)")
print("  - val_residuals_vs_pred.png (验证集残差vs预测值)")
print("  - val_metrics.csv (验证集评估指标)")
print("\n神经网络模型验证完成！")