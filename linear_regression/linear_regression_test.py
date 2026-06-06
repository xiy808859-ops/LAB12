# linear_regression/linear_regression_test.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 获取当前脚本所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.dirname(current_dir)
data_dir = os.path.join(base_dir, 'data')

# 加载数据
X_test = pd.read_csv(os.path.join(data_dir, 'X_test.csv'))
y_test = pd.read_csv(os.path.join(data_dir, 'y_test.csv')).squeeze()

print("="*50)
print("线性回归模型测试")
print("="*50)
print(f"测试集大小: {X_test.shape}")

# 加载训练好的模型和scaler
model_path = os.path.join(current_dir, 'linear_regression_model.pkl')
scaler_path = os.path.join(current_dir, 'scaler.pkl')

if not os.path.exists(model_path):
    print(f"错误: 模型文件 {model_path} 不存在，请先运行 linear_regression_train.py")
    exit(1)

model = joblib.load(model_path)
scaler = joblib.load(scaler_path)
print(f"模型已加载: {model_path}")
print(f"标准化器已加载: {scaler_path}")

# 加载训练时使用的特征列名
feature_columns_path = os.path.join(current_dir, 'feature_columns.pkl')
if os.path.exists(feature_columns_path):
    feature_columns = joblib.load(feature_columns_path)
    X_test = X_test[feature_columns]
    print(f"使用特征列: {len(feature_columns)} 个")
else:
    numeric_columns = X_test.select_dtypes(include=[np.number]).columns.tolist()
    X_test = X_test[numeric_columns]
    print(f"使用数值型列: {len(numeric_columns)} 个")

# 标准化测试集
X_test_scaled = scaler.transform(X_test)

# 预测测试集
y_test_pred = model.predict(X_test_scaled)

# 评估指标
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
test_mae = mean_absolute_error(y_test, y_test_pred)
test_r2 = r2_score(y_test, y_test_pred)

print("\n测试集性能评估:")
print("-"*50)
print(f"测试集 - RMSE: {test_rmse:.4f}, MAE: {test_mae:.4f}, R²: {test_r2:.4f}")

# ========== 绘图 ==========
# 1. 测试集真实值 vs 预测值
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_test_pred, alpha=0.5, s=20, c='steelblue', edgecolors='white', linewidth=0.5)
min_val = min(y_test.min(), y_test_pred.min())
max_val = max(y_test.max(), y_test_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Ideal line')
plt.xlabel('True value', fontsize=12)
plt.ylabel('Predicted value', fontsize=12)
plt.title(f'Linear Regression Test Set: True Values ​​vs. Predicted Values\nR² = {test_r2:.4f}', fontsize=14)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(current_dir, 'test_true_vs_pred.png'), dpi=150, bbox_inches='tight')
plt.close()

# 2. 测试集误差分布图
residuals = y_test - y_test_pred
plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='zero error line')
plt.axvline(x=residuals.mean(), color='orange', linestyle='-', linewidth=2, 
           label=f'mean: {residuals.mean():.2f}')
plt.xlabel('residual', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.title(f'Linear regression test：Error distribution\nmean={residuals.mean():.2f}, Standard deviation={residuals.std():.2f}', fontsize=14)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(current_dir, 'test_error_distribution.png'), dpi=150, bbox_inches='tight')
plt.close()

# 3. 测试集残差 vs 预测值图
plt.figure(figsize=(8, 6))
plt.scatter(y_test_pred, residuals, alpha=0.5, s=20, c='steelblue', edgecolors='white', linewidth=0.5)
plt.axhline(y=0, color='red', linestyle='--', linewidth=2, label='Zero error line')
plt.xlabel('Predicted value', fontsize=12)
plt.ylabel('residual', fontsize=12)
plt.title('Linear Regression Test Set: Residuals vs. Predicted Values', fontsize=14)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(current_dir, 'test_residuals_vs_pred.png'), dpi=150, bbox_inches='tight')
plt.close()

# 保存测试集评估指标
metrics = pd.DataFrame({
    'Dataset': ['测试集'],
    'RMSE': [test_rmse],
    'MAE': [test_mae],
    'R2': [test_r2]
})
metrics.to_csv(os.path.join(current_dir, 'test_metrics.csv'), index=False)

# 保存预测结果
predictions = pd.DataFrame({
    '真实值': y_test,
    '预测值': y_test_pred,
    '残差': residuals
})
predictions.to_csv(os.path.join(current_dir, 'test_predictions.csv'), index=False)

print("\n测试图表已保存:")
print("  - test_true_vs_pred.png (测试集真实值vs预测值)")
print("  - test_error_distribution.png (测试集误差分布)")
print("  - test_residuals_vs_pred.png (测试集残差vs预测值)")
print("  - test_metrics.csv (测试集评估指标)")
print("  - test_predictions.csv (测试集预测结果)")
print("\n线性回归模型测试完成！")