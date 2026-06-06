# neural_network/neural_network_train.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib
import datetime

# 设置随机种子，保证可重复性
tf.random.set_seed(42)
np.random.seed(42)

# 获取当前脚本所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.dirname(current_dir)
data_dir = os.path.join(base_dir, 'data')

# 加载数据
X_train = pd.read_csv(os.path.join(data_dir, 'X_train.csv'))
y_train = pd.read_csv(os.path.join(data_dir, 'y_train.csv')).squeeze()

print("="*50)
print("神经网络模型训练 (TensorFlow/Keras)")
print("="*50)
print(f"训练集大小: {X_train.shape}")

# 只选择数值型列
numeric_columns = X_train.select_dtypes(include=[np.number]).columns.tolist()
X_train = X_train[numeric_columns]

# 标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

print(f"\n特征数量: {X_train_scaled.shape[1]}")
print(f"样本数量: {X_train_scaled.shape[0]}")

# 创建TensorBoard日志目录
log_dir = os.path.join(current_dir, "logs", "fit", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
tensorboard_callback = callbacks.TensorBoard(
    log_dir=log_dir,
    histogram_freq=1,  # 每1个epoch记录直方图
    write_graph=True,
    write_images=True,
    update_freq='epoch'
)

print(f"\nTensorBoard日志目录: {log_dir}")
class LayerHistogramCallback(tf.keras.callbacks.Callback):
    def __init__(self, log_dir):
        super().__init__()
        self.log_dir = log_dir
        self.writer = tf.summary.create_file_writer(log_dir + '/layer_weights')
    
    def on_epoch_end(self, epoch, logs=None):
        with self.writer.as_default():
            for layer in self.model.layers:
                # 检查层是否有可训练的权重
                if len(layer.get_weights()) > 0:
                    weights = layer.get_weights()[0]  # 权重矩阵
                    # 使用 'weights/имя_слоя' 命名空间，这样在 TensorBoard 中会分开显示
                    tf.summary.histogram(f'weights/{layer.name}', weights, step=epoch)
                    
                    # 如果有偏置，也记录
                    if len(layer.get_weights()) > 1:
                        biases = layer.get_weights()[1]
                        tf.summary.histogram(f'biases/{layer.name}', biases, step=epoch)
# 构建神经网络模型
model = keras.Sequential([
    layers.Input(shape=(X_train_scaled.shape[1],)),
    layers.Dense(128, activation='relu', name='hidden_1'),
    layers.Dropout(0.2, name='dropout_1'),
    layers.Dense(64, activation='relu', name='hidden_2'),
    layers.Dropout(0.2, name='dropout_2'),
    layers.Dense(32, activation='relu', name='hidden_3'),
    layers.Dense(1, name='output')
])

# 编译模型
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='mse',
    metrics=['mae', 'mse']
)

# 打印模型结构
print("\n模型结构:")
model.summary()

# 创建早停回调
early_stopping = callbacks.EarlyStopping(
    monitor='val_loss',
    patience=20,
    restore_best_weights=True,
    verbose=1
)
layer_hist_callback = LayerHistogramCallback(log_dir)
# 创建模型检查点回调
checkpoint = callbacks.ModelCheckpoint(
    os.path.join(current_dir, 'best_model.keras'),
    monitor='val_loss',
    save_best_only=True,
    verbose=1
)

# 训练模型
print("\n开始训练神经网络模型...")
history = model.fit(
    X_train_scaled, y_train,
    validation_split=0.1,  # 使用10%的训练数据作为验证集
    epochs=200,
    batch_size=32,
    callbacks=[tensorboard_callback, early_stopping, checkpoint, layer_hist_callback],
    verbose=1
    
)



# 加载最佳模型
model = keras.models.load_model(os.path.join(current_dir, 'best_model.keras'))
print(f"\n最佳模型已加载: {os.path.join(current_dir, 'best_model.keras')}")

# 训练集预测和评估
y_train_pred = model.predict(X_train_scaled).flatten()
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
train_mae = mean_absolute_error(y_train, y_train_pred)
train_r2 = r2_score(y_train, y_train_pred)

print("\n训练集性能评估:")
print("-"*50)
print(f"训练集 - RMSE: {train_rmse:.4f}, MAE: {train_mae:.4f}, R²: {train_r2:.4f}")

# 保存模型和scaler
model.save(os.path.join(current_dir, 'neural_network_model.keras'))
joblib.dump(scaler, os.path.join(current_dir, 'scaler.pkl'))
print(f"\n模型已保存到: {os.path.join(current_dir, 'neural_network_model.keras')}")
print(f"标准化器已保存到: {os.path.join(current_dir, 'scaler.pkl')}")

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
plt.title(f'神经网络训练集：真实值 vs 预测值\nR² = {train_r2:.4f}', fontsize=14)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(current_dir, 'train_true_vs_pred.png'), dpi=150, bbox_inches='tight')
plt.close()

# 2. 特征关系图（使用第一层权重的绝对值均值作为特征重要性近似）
weights = model.layers[0].get_weights()[0]  # 第一层权重
importance = np.mean(np.abs(weights), axis=1)
feature_names = X_train.columns
sorted_idx = np.argsort(importance)[-15:]  # 取前15个
plt.figure(figsize=(10, 8))
plt.barh(range(len(sorted_idx)), importance[sorted_idx], color='steelblue')
plt.yticks(range(len(sorted_idx)), feature_names[sorted_idx])
plt.xlabel('重要性（平均绝对权重）', fontsize=12)
plt.ylabel('特征', fontsize=12)
plt.title('神经网络：特征重要性（近似）', fontsize=14)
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
plt.title(f'神经网络训练集：误差分布\n均值={residuals.mean():.2f}, 标准差={residuals.std():.2f}', fontsize=14)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(current_dir, 'train_error_distribution.png'), dpi=150, bbox_inches='tight')
plt.close()

# 4. 训练损失曲线图
plt.figure(figsize=(8, 6))
plt.plot(history.history['loss'], label='train loss', linewidth=2)
plt.plot(history.history['val_loss'], label='val loss', linewidth=2)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss value', fontsize=12)
plt.title('Neural network training loss curve', fontsize=14)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(current_dir, 'train_loss_curve.png'), dpi=150, bbox_inches='tight')
plt.close()

# 5. 训练MAE曲线图
plt.figure(figsize=(8, 6))
plt.plot(history.history['mae'], label='train MAE', linewidth=2)
plt.plot(history.history['val_mae'], label='val MAE', linewidth=2)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('MAE', fontsize=12)
plt.title('Neural Network Training MAE Curve', fontsize=14)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(current_dir, 'train_mae_curve.png'), dpi=150, bbox_inches='tight')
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
print("  - train_loss_curve.png (训练损失曲线)")
print("  - train_mae_curve.png (训练MAE曲线)")
print("  - train_metrics.csv (训练集评估指标)")

print("\n" + "="*50)
print("TensorBoard使用说明:")
print("="*50)
print(f"在终端运行以下命令启动TensorBoard:")
print(f"tensorboard --logdir={log_dir}")
print(f"\n或者启动TensorBoard查看所有训练记录:")
print(f"tensorboard --logdir={os.path.join(current_dir, 'logs')}")
print("="*50)

print("\n神经网络模型训练完成！")