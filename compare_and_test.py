# compare_and_test.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
from catboost import CatBoostRegressor
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 加载数据 - 使用测试集作为最终评估集
X_test = pd.read_csv('data/X_test.csv')
y_test = pd.read_csv('data/y_test.csv').squeeze()

print("="*60)
print("模型比较与评估 - 使用测试集")
print("="*60)

# 只选择数值型列
numeric_columns = X_test.select_dtypes(include=[np.number]).columns.tolist()
X_test = X_test[numeric_columns]

# 定义模型路径和名称
models = {
    'Linear Regression': ('linear_regression/linear_regression_model.pkl', 'linear_regression/scaler.pkl'),
    'Decision Tree': ('decision_tree/decision_tree_model.pkl', None),
    'CatBoost': ('catboost/catboost_model.cbm', None),
    'XGBoost': ('xgboost/xgboost_model.json', None),
    'Neural Network (MLP)': ('neural_network/mlp_model.pkl', 'neural_network/scaler.pkl')
}

results = []
predictions = {}  # 存储每个模型的预测值

for name, (model_path, scaler_path) in models.items():
    print(f"\n评估 {name}...")
    
    # 检查模型文件是否存在
    if not os.path.exists(model_path):
        print(f"  警告: {model_path} 不存在，跳过")
        continue
    
    # 加载模型
    try:
        if name == 'CatBoost':
            model = CatBoostRegressor()
            model.load_model(model_path)
        elif name == 'XGBoost':
            model = xgb.XGBRegressor()
            model.load_model(model_path)
        else:
            model = joblib.load(model_path)
        
        # 如果存在scaler，则对X_test进行转换
        if scaler_path and os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
            X = scaler.transform(X_test)
        else:
            X = X_test.values
        
        # 预测
        y_pred = model.predict(X)
        predictions[name] = y_pred
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        results.append([name, rmse, mae, r2])
        
        print(f"  测试集 - RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")
    except Exception as e:
        print(f"  加载 {name} 时出错: {e}")

# 创建结果DataFrame
df_results = pd.DataFrame(results, columns=['Model', 'RMSE', 'MAE', 'R2'])
df_results.sort_values('RMSE', inplace=True)

print("\n" + "="*60)
print("测试集模型性能比较（按RMSE升序）:")
print("="*60)
print(df_results.to_string(index=False))

# 保存比较结果
df_results.to_csv('model_comparison_test.csv', index=False)
print("\n比较结果已保存到 model_comparison_test.csv")

# 找出最优模型
if len(results) > 0:
    best_model_name = df_results.iloc[0]['Model']
    best_rmse = df_results.iloc[0]['RMSE']
    print(f"\n{'='*60}")
    print(f"最优模型: {best_model_name} (RMSE={best_rmse:.4f})")
    print(f"{'='*60}")
    
    # ========== 1. 创建所有模型性能对比图 ==========
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # RMSE对比图
    axes[0].barh(df_results['Model'], df_results['RMSE'], color='steelblue')
    axes[0].set_xlabel('RMSE ', fontsize=12)
    axes[0].grid(axis='x', alpha=0.3)
    
    # MAE对比图
    axes[1].barh(df_results['Model'], df_results['MAE'], color='coral')
    axes[1].set_xlabel('MAE ', fontsize=12)
    axes[1].grid(axis='x', alpha=0.3)
    
    # R²对比图
    axes[2].barh(df_results['Model'], df_results['R2'], color='seagreen')
    axes[2].set_xlabel('R² ', fontsize=12)
    axes[2].grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('model_comparison_test.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("模型性能对比图已保存到 model_comparison_test.png")
    
    # ========== 2. 绘制所有模型的真实值vs预测值对比图 ==========
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx, (name, pred) in enumerate(predictions.items()):
        if idx < 6:
            ax = axes[idx]
            ax.scatter(y_test, pred, alpha=0.4, s=20, c='steelblue', edgecolors='white', linewidth=0.5)
            min_val = min(y_test.min(), pred.min())
            max_val = max(y_test.max(), pred.max())
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1.5, label='理想线')
            
            r2_val = r2_score(y_test, pred)
            ax.set_xlabel('真实值', fontsize=10)
            ax.set_ylabel('预测值', fontsize=10)
            ax.set_title(f'{name}\nR² = {r2_val:.4f}', fontsize=12)
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
    
    # 隐藏多余的子图
    for idx in range(len(predictions), 6):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    plt.savefig('all_models_comparison_test.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("所有模型对比图已保存到 all_models_comparison_test.png")
    
    # ========== 3. 绘制所有模型的误差分布对比图 ==========
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx, (name, pred) in enumerate(predictions.items()):
        if idx < 6:
            ax = axes[idx]
            residuals = y_test - pred
            ax.hist(residuals, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
            ax.axvline(x=0, color='red', linestyle='--', linewidth=1.5, label='零误差线')
            ax.axvline(x=residuals.mean(), color='orange', linestyle='-', linewidth=1.5, label=f'均值: {residuals.mean():.2f}')
            
            ax.set_xlabel('残差', fontsize=10)
            ax.set_ylabel('频数', fontsize=10)
            ax.set_title(f'{name}\n均值={residuals.mean():.2f}, 标准差={residuals.std():.2f}', fontsize=12)
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
    
    # 隐藏多余的子图
    for idx in range(len(predictions), 6):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    plt.savefig('all_models_error_distribution_test.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("所有模型误差分布对比图已保存到 all_models_error_distribution_test.png")
    
    # ========== 4. 创建性能指标汇总表 ==========
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.axis('tight')
    ax.axis('off')
    
    # 创建表格数据
    table_data = df_results[['Model', 'RMSE', 'MAE', 'R2']].values
    table_data = [[row[0], f"{row[1]:.4f}", f"{row[2]:.4f}", f"{row[3]:.4f}"] for row in table_data]
    
    # 创建表格
    table = ax.table(cellText=table_data,
                     colLabels=['模型', 'RMSE', 'MAE', 'R2'],
                     cellLoc='center',
                     loc='center',
                     colWidths=[0.3, 0.2, 0.2, 0.2])
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.2, 1.5)
    
    # 设置表头样式
    for i in range(4):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
   
    
    plt.title('模型性能指标汇总表 (测试集)', fontsize=14, pad=20)
    plt.tight_layout()
    plt.savefig('model_performance_table_test.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("模型性能指标汇总表已保存到 model_performance_table_test.png")
    
    # ========== 5. 保存最优模型的预测结果 ==========
    best_pred = predictions[best_model_name]
    residuals = y_test - best_pred
    best_predictions = pd.DataFrame({
        '真实值': y_test,
        '预测值': best_pred,
        '残差': residuals
    })
    best_predictions.to_csv('best_model_predictions.csv', index=False)
    print("最优模型预测结果已保存到 best_model_predictions.csv")
    
    print("\n" + "="*60)
    print("所有图表生成完成！")
    print("="*60)
    print("\n生成的文件列表:")
    print("  - model_comparison_test.csv (性能指标数据)")
    print("  - model_comparison_test.png (各模型性能对比图)")
    print("  - all_models_comparison_test.png (所有模型对比图)")
    print("  - all_models_error_distribution_test.png (所有模型误差分布对比)")
    print("  - model_performance_table_test.png (性能指标汇总表)")
    print("  - best_model_predictions.csv (最优模型预测结果)")
    
else:
    print("\n没有成功加载任何模型，请检查模型文件是否存在。")