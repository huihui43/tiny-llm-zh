import re
import matplotlib.pyplot as plt
import numpy as np

# 读取日志文件并提取loss数据
log_file = 'outputs/ckpt/ptm_tiny_llm_92m_epoch1/train_202603182225.log'

# 读取整个文件内容
with open(log_file, 'r', encoding='utf-8') as f:
    content = f.read()

# 提取loss、step和learning_rate
steps = []
losses = []
learning_rates = []

# 使用正则表达式匹配包含step和loss的行
# 匹配格式: step/292612 ... {'loss': xxx, 'learning_rate': xxx}
pattern = r'(\d+)/292612[^\{]*\{\'loss\':\s*([\d.]+),\s*\'learning_rate\':\s*([\d.e-]+)'

matches = re.findall(pattern, content)

for step, loss, lr in matches:
    steps.append(int(step))
    losses.append(float(loss))
    learning_rates.append(float(lr))

print(f"提取到 {len(steps)} 个数据点")
print(f"Loss范围: {min(losses):.4f} - {max(losses):.4f}")

# 创建图表
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

# 绘制Loss曲线
ax1.plot(steps, losses, 'b-', linewidth=2, label='Loss')
ax1.set_xlabel('Training Steps', fontsize=12)
ax1.set_ylabel('Loss', fontsize=12)
ax1.set_title('Training Loss Curve (TinyLLM 92M Pre-training)', fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.legend(fontsize=11)

# 添加一些统计信息
ax1.text(0.02, 0.98, f'Total steps: {len(steps)}\nInitial loss: {losses[0]:.4f}\nFinal loss: {losses[-1]:.4f}', 
         transform=ax1.transAxes, fontsize=10, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# 绘制Learning Rate曲线
ax2.plot(steps, learning_rates, 'r-', linewidth=2, label='Learning Rate')
ax2.set_xlabel('Training Steps', fontsize=12)
ax2.set_ylabel('Learning Rate', fontsize=12)
ax2.set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.legend(fontsize=11)

plt.tight_layout()

# 保存图表
output_file = 'loss_curve.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"图表已保存到: {output_file}")

# 同时保存一个只显示loss的简化版本
fig, ax = plt.subplots(1, 1, figsize=(14, 6))
ax.plot(steps, losses, 'b-', linewidth=2, label='Loss')
ax.set_xlabel('Training Steps', fontsize=12)
ax.set_ylabel('Loss', fontsize=12)
ax.set_title('Training Loss Curve (TinyLLM 92M Pre-training)', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.legend(fontsize=11)

# 添加趋势线（使用移动平均）
if len(losses) > 10:
    window_size = min(50, len(losses) // 10)
    moving_avg = np.convolve(losses, np.ones(window_size)/window_size, mode='valid')
    ma_steps = steps[window_size-1:]
    ax.plot(ma_steps, moving_avg, 'r--', linewidth=2, alpha=0.7, 
            label=f'Moving Average (window={window_size})')
    ax.legend(fontsize=11)

output_file2 = 'loss_curve_simple.png'
plt.savefig(output_file2, dpi=300, bbox_inches='tight')
print(f"简化版图表已保存到: {output_file2}")

plt.close()

print("\n数据统计:")
print(f"  总步数: {max(steps)}")
print(f"  记录点数: {len(steps)}")
print(f"  Loss变化: {losses[0]:.4f} → {losses[-1]:.4f} (降低 {((losses[0]-losses[-1])/losses[0]*100):.1f}%)")
print(f"  Learning Rate范围: {min(learning_rates):.2e} - {max(learning_rates):.2e}")