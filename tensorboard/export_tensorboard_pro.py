"""
专业版 TensorBoard 导出工具
- 数据平滑处理（平滑系数 0.85）
- 现代化网页设计
- 分组展示图表
"""

import os
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

def smooth_data(values, smoothing=0.85):
    """
    使用指数移动平均进行数据平滑
    smoothing: 0.8-0.9 之间，值越大越平滑
    """
    smoothed = []
    last = values[0]
    for point in values:
        smoothed_val = last * smoothing + (1 - smoothing) * point
        smoothed.append(smoothed_val)
        last = smoothed_val
    return smoothed


def extract_tensorboard_data(log_dir):
    """从 TensorBoard 日志中提取数据"""
    event_acc = EventAccumulator(log_dir)
    event_acc.Reload()
    
    tags = event_acc.Tags()['scalars']
    
    data = {}
    for tag in tags:
        events = event_acc.Scalars(tag)
        steps = [e.step for e in events]
        values = [e.value for e in events]
        
        # 对数据进行平滑处理
        smoothed_values = smooth_data(values, smoothing=0.85)
        
        data[tag] = {
            'steps': steps,
            'values': values,
            'smoothed': smoothed_values
        }
    
    return data


def generate_professional_charts(data, output_dir='./web_output_pro'):
    """生成专业的图表"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置 matplotlib 样式
    plt.style.use('seaborn-v0_8-darkgrid')
    
    # 颜色方案
    colors = {
        'play': '#1f77b4',    # 蓝色
        'action': '#ff7f0e',  # 橙色
        'claim': '#2ca02c',   # 绿色
    }
    
    for tag, values in data.items():
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # 绘制原始数据（半透明）
        ax.plot(values['steps'], values['values'], 
                alpha=0.3, linewidth=1, label='Original', color='gray')
        
        # 绘制平滑后的数据
        color = '#1f77b4'  # 默认蓝色
        if 'play' in tag.lower():
            color = colors['play']
        elif 'action' in tag.lower():
            color = colors['action']
        elif 'claim' in tag.lower():
            color = colors['claim']
        
        ax.plot(values['steps'], values['smoothed'], 
                linewidth=2.5, label='Smoothed (α=0.85)', color=color)
        
        # 设置标题和标签
        ax.set_title(tag, fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('Step', fontsize=12)
        ax.set_ylabel('Value', fontsize=12)
        ax.legend(loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.3)
        
        # 保存图片
        safe_tag = tag.replace('/', '_').replace(' ', '_')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/{safe_tag}.png', dpi=200, bbox_inches='tight')
        plt.close()
    
    print(f'Generated {len(data)} charts in {output_dir}/')


def generate_professional_html(data, output_dir='./web_output_pro'):
    """生成专业的 HTML 页面"""
    
    # 按类别组织图表
    categories = {
        'Training Metrics': {},
        'Validation Metrics': {},
        'Action Details': {}
    }
    
    for tag in data.keys():
        safe_tag = tag.replace('/', '_').replace(' ', '_')
        if tag.startswith('Train/'):
            categories['Training Metrics'][tag] = safe_tag
        elif tag.startswith('Val_Action/'):
            categories['Action Details'][tag] = safe_tag
        elif tag.startswith('Val/'):
            categories['Validation Metrics'][tag] = safe_tag
    
    # HTML 模板
    html_content = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🀄 Mahjong AI Training Dashboard</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 1400px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            overflow: hidden;
        }
        
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 40px;
            text-align: center;
        }
        
        .header h1 {
            font-size: 42px;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
        }
        
        .header p {
            font-size: 18px;
            opacity: 0.9;
        }
        
        .content {
            display: flex;
        }
        
        .sidebar {
            width: 280px;
            background: #2c3e50;
            color: white;
            padding: 30px 20px;
            max-height: 800px;
            overflow-y: auto;
        }
        
        .sidebar h3 {
            font-size: 14px;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 15px;
            color: #3498db;
            border-bottom: 2px solid #3498db;
            padding-bottom: 8px;
        }
        
        .sidebar ul {
            list-style: none;
            margin-bottom: 30px;
        }
        
        .sidebar li {
            margin-bottom: 8px;
        }
        
        .sidebar a {
            color: #ecf0f1;
            text-decoration: none;
            display: block;
            padding: 8px 12px;
            border-radius: 6px;
            transition: all 0.3s;
            font-size: 13px;
        }
        
        .sidebar a:hover {
            background: #34495e;
            padding-left: 20px;
            color: #3498db;
        }
        
        .main-content {
            flex: 1;
            padding: 40px;
            background: #f8f9fa;
        }
        
        .section {
            background: white;
            padding: 30px;
            margin-bottom: 30px;
            border-radius: 12px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.07);
        }
        
        .section h2 {
            color: #2c3e50;
            font-size: 28px;
            margin-bottom: 25px;
            padding-bottom: 15px;
            border-bottom: 3px solid #3498db;
            display: flex;
            align-items: center;
        }
        
        .section h2::before {
            content: "📊";
            margin-right: 10px;
            font-size: 32px;
        }
        
        .chart-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(500px, 1fr));
            gap: 30px;
        }
        
        .chart-item {
            background: #f8f9fa;
            padding: 20px;
            border-radius: 10px;
            border: 1px solid #e1e8ed;
            transition: transform 0.3s, box-shadow 0.3s;
        }
        
        .chart-item:hover {
            transform: translateY(-5px);
            box-shadow: 0 8px 16px rgba(0,0,0,0.1);
        }
        
        .chart-item h3 {
            color: #34495e;
            font-size: 16px;
            margin-bottom: 15px;
            padding: 10px;
            background: white;
            border-radius: 6px;
            border-left: 4px solid #3498db;
        }
        
        .chart-item img {
            width: 100%;
            border-radius: 8px;
            display: block;
        }
        
        .stats-bar {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px 40px;
            display: flex;
            justify-content: space-around;
            text-align: center;
        }
        
        .stat-item h4 {
            font-size: 14px;
            opacity: 0.9;
            margin-bottom: 8px;
        }
        
        .stat-item p {
            font-size: 24px;
            font-weight: bold;
        }
        
        .badge {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 12px;
            font-size: 11px;
            font-weight: bold;
            margin-left: 10px;
        }
        
        .badge-train {
            background: #3498db;
            color: white;
        }
        
        .badge-val {
            background: #2ecc71;
            color: white;
        }
        
        .badge-action {
            background: #e74c3c;
            color: white;
        }
        
        ::-webkit-scrollbar {
            width: 8px;
        }
        
        ::-webkit-scrollbar-track {
            background: #34495e;
        }
        
        ::-webkit-scrollbar-thumb {
            background: #3498db;
            border-radius: 4px;
        }
        
        @media (max-width: 768px) {
            .content {
                flex-direction: column;
            }
            
            .sidebar {
                width: 100%;
                max-height: none;
            }
            
            .chart-grid {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🀄 Mahjong AI Training Dashboard</h1>
            <p>Training Results Visualization with Smoothed Metrics (α=0.85)</p>
        </div>
        
        <div class="stats-bar">
            <div class="stat-item">
                <h4>Total Metrics</h4>
                <p>""" + str(len(data)) + """</p>
            </div>
            <div class="stat-item">
                <h4>Training</h4>
                <p>""" + str(len(categories['Training Metrics'])) + """</p>
            </div>
            <div class="stat-item">
                <h4>Validation</h4>
                <p>""" + str(len(categories['Validation Metrics'])) + """</p>
            </div>
            <div class="stat-item">
                <h4>Actions</h4>
                <p>""" + str(len(categories['Action Details'])) + """</p>
            </div>
        </div>
        
        <div class="content">
            <div class="sidebar">
                <h3>📋 Navigation</h3>
                <ul>
                    <li><a href="#training">Training Metrics</a></li>
                    <li><a href="#validation">Validation Metrics</a></li>
                    <li><a href="#actions">Action Details</a></li>
                </ul>
                
                <h3>🎯 Quick Links</h3>
                <ul>
"""
    
    # 添加快速链接
    for tag in sorted(categories['Training Metrics'].keys())[:5]:
        safe_tag = categories['Training Metrics'][tag]
        html_content += f'                    <li><a href="#{safe_tag}">{tag.split("/")[1]}</a></li>\n'
    
    html_content += """                </ul>
            </div>
            
            <div class="main-content">
"""
    
    # 添加训练指标部分
    if categories['Training Metrics']:
        html_content += """                <div id="training" class="section">
                    <h2>Training Metrics<span class="badge badge-train">TRAIN</span></h2>
                    <div class="chart-grid">
"""
        
        for tag, safe_tag in sorted(categories['Training Metrics'].items()):
            display_name = tag.replace('Train/', '')
            html_content += f"""                        <div class="chart-item" id="{safe_tag}">
                            <h3>{display_name}</h3>
                            <img src="{safe_tag}.png" alt="{tag}">
                        </div>
"""
        
        html_content += """                    </div>
                </div>
"""
    
    # 添加验证指标部分
    if categories['Validation Metrics']:
        html_content += """                <div id="validation" class="section">
                    <h2>Validation Metrics<span class="badge badge-val">VALIDATION</span></h2>
                    <div class="chart-grid">
"""
        
        for tag, safe_tag in sorted(categories['Validation Metrics'].items()):
            display_name = tag.replace('Val/', '')
            html_content += f"""                        <div class="chart-item" id="{safe_tag}">
                            <h3>{display_name}</h3>
                            <img src="{safe_tag}.png" alt="{tag}">
                        </div>
"""
        
        html_content += """                    </div>
                </div>
"""
    
    # 添加动作详情部分
    if categories['Action Details']:
        html_content += """                <div id="actions" class="section">
                    <h2>Action Detail Metrics<span class="badge badge-action">ACTIONS</span></h2>
                    <div class="chart-grid">
"""
        
        for tag, safe_tag in sorted(categories['Action Details'].items()):
            display_name = tag.replace('Val_Action/', '')
            html_content += f"""                        <div class="chart-item" id="{safe_tag}">
                            <h3>{display_name}</h3>
                            <img src="{safe_tag}.png" alt="{tag}">
                        </div>
"""
        
        html_content += """                    </div>
                </div>
"""
    
    html_content += """            </div>
        </div>
    </div>
    
    <script>
        // 平滑滚动
        document.querySelectorAll('a[href^="#"]').forEach(anchor => {
            anchor.addEventListener('click', function (e) {
                e.preventDefault();
                const target = document.querySelector(this.getAttribute('href'));
                if (target) {
                    target.scrollIntoView({
                        behavior: 'smooth',
                        block: 'start'
                    });
                }
            });
        });
    </script>
</body>
</html>
"""
    
    # 保存 HTML
    with open(f'{output_dir}/index.html', 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f'✅ Professional HTML report generated at: {output_dir}/index.html')


def main():
    log_dir = './logs/my_training_log'
    output_dir = './web_output_pro'
    
    print('🔍 Extracting data from TensorBoard...')
    data = extract_tensorboard_data(log_dir)
    print(f'   Found {len(data)} metrics')
    
    print('\n📊 Generating professional charts with smoothing (α=0.85)...')
    generate_professional_charts(data, output_dir)
    
    print('\n🎨 Generating professional HTML page...')
    generate_professional_html(data, output_dir)
    
    print('\n' + '='*60)
    print('✨ Done! Open the following file in your browser:')
    print(f'   {os.path.abspath(output_dir)}/index.html')
    print('='*60)


if __name__ == '__main__':
    main()
