#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
麻将数据分析脚本
分析对局中吃碰杠补杠等操作的占比
"""

import json
import os
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
import numpy as np

class MahjongDataAnalyzer:
    def __init__(self):
        """初始化分析器"""
        self.action_counts = defaultdict(int)
        self.total_actions = 0
        self.games_analyzed = 0
        self.player_action_counts = defaultdict(lambda: defaultdict(int))
        
    def analyze_json_file(self, file_path):
        """分析单个JSON文件"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 如果data是列表，遍历每个游戏
            if isinstance(data, list):
                games = data
            else:
                games = [data]
            
            for game in games:
                self.analyze_single_game(game)
                self.games_analyzed += 1
                
        except Exception as e:
            print(f"分析文件 {file_path} 时出错: {e}")
    
    def analyze_single_game(self, game_data):
        """分析单个游戏数据"""
        if 'responses' not in game_data:
            return
            
        responses = game_data['responses']
        
        # 遍历每个玩家的响应
        for player_id, player_responses in enumerate(responses):
            for response in player_responses:
                self.analyze_response(response, player_id)
    
    def analyze_response(self, response, player_id):
        """分析单个响应动作"""
        self.total_actions += 1
        
        # 统计不同类型的动作
        if response == "PASS":
            self.action_counts["PASS"] += 1
            self.player_action_counts[player_id]["PASS"] += 1
        elif response.startswith("PLAY"):
            self.action_counts["PLAY"] += 1
            self.player_action_counts[player_id]["PLAY"] += 1
        elif response.startswith("CHI"):
            self.action_counts["CHI"] += 1
            self.player_action_counts[player_id]["CHI"] += 1
        elif response.startswith("PENG"):
            self.action_counts["PENG"] += 1
            self.player_action_counts[player_id]["PENG"] += 1
        elif response.startswith("GANG") or response.startswith("ANGANG") or response.startswith("MINGGANG"):
            self.action_counts["GANG"] += 1
            self.player_action_counts[player_id]["GANG"] += 1
        elif response.startswith("BUGANG"):
            self.action_counts["BUGANG"] += 1
            self.player_action_counts[player_id]["BUGANG"] += 1
        elif response.startswith("HU"):
            self.action_counts["HU"] += 1
            self.player_action_counts[player_id]["HU"] += 1
        else:
            self.action_counts["OTHER"] += 1
            self.player_action_counts[player_id]["OTHER"] += 1
    
    def analyze_folder(self, folder_path):
        """分析文件夹中的所有JSON文件"""
        if not os.path.exists(folder_path):
            print(f"文件夹不存在: {folder_path}")
            return
            
        for filename in os.listdir(folder_path):
            if filename.endswith('.json'):
                file_path = os.path.join(folder_path, filename)
                print(f"正在分析文件: {filename}")
                self.analyze_json_file(file_path)
    
    def print_statistics(self):
        """打印统计结果"""
        print("=" * 60)
        print("麻将对局动作统计分析")
        print("=" * 60)
        print(f"分析的游戏数量: {self.games_analyzed}")
        print(f"总动作数量: {self.total_actions}")
        print("\n各动作类型统计:")
        print("-" * 40)
        
        # 按数量排序
        sorted_actions = sorted(self.action_counts.items(), key=lambda x: x[1], reverse=True)
        
        for action, count in sorted_actions:
            percentage = (count / self.total_actions) * 100 if self.total_actions > 0 else 0
            print(f"{action:10s}: {count:6d} 次 ({percentage:6.2f}%)")
        
        print("\n详细分析:")
        print("-" * 40)
        
        # 计算特殊动作占比
        special_actions = ["CHI", "PENG", "GANG", "BUGANG", "HU"]
        special_total = sum(self.action_counts[action] for action in special_actions)
        special_percentage = (special_total / self.total_actions) * 100 if self.total_actions > 0 else 0
        
        print(f"特殊动作总数 (吃碰杠胡): {special_total} 次 ({special_percentage:.2f}%)")
        print(f"PASS动作占比: {(self.action_counts['PASS'] / self.total_actions) * 100:.2f}%")
        print(f"PLAY动作占比: {(self.action_counts['PLAY'] / self.total_actions) * 100:.2f}%")
        
        # 打印每个玩家的统计
        print("\n各玩家动作统计:")
        print("-" * 40)
        for player_id in range(4):
            if player_id in self.player_action_counts:
                player_total = sum(self.player_action_counts[player_id].values())
                print(f"玩家 {player_id}: 总动作数 {player_total}")
                for action, count in self.player_action_counts[player_id].items():
                    percentage = (count / player_total) * 100 if player_total > 0 else 0
                    print(f"  {action:10s}: {count:4d} ({percentage:5.1f}%)")
    
    def plot_statistics(self):
        """绘制统计图表"""
        if self.total_actions == 0:
            print("没有数据可以绘制图表")
            return
            
        import matplotlib.pyplot as plt
        import numpy as np
        
        # 设置中文字体
        try:
            plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
            plt.rcParams['axes.unicode_minus'] = False
        except:
            # 如果中文字体不可用，使用默认字体
            pass
        
        # 创建图表
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 动作类型饼图
        actions = list(self.action_counts.keys())
        counts = list(self.action_counts.values())
        colors = plt.cm.Set3(np.linspace(0, 1, len(actions)))
        
        wedges, texts, autotexts = ax1.pie(counts, labels=actions, autopct='%1.1f%%', 
                                          colors=colors, startangle=90)
        ax1.set_title('动作类型分布', fontsize=14, fontweight='bold')
        
        # 2. 动作频次柱状图
        ax2.bar(actions, counts, color=colors)
        ax2.set_title('各动作频次统计', fontsize=14, fontweight='bold')
        ax2.set_ylabel('频次')
        ax2.tick_params(axis='x', rotation=45)
        
        # 3. 特殊动作对比
        special_actions = ["CHI", "PENG", "GANG", "BUGANG", "HU"]
        special_counts = [self.action_counts[action] for action in special_actions]
        
        ax3.bar(special_actions, special_counts, color='lightcoral')
        ax3.set_title('特殊动作统计 (吃碰杠胡)', fontsize=14, fontweight='bold')
        ax3.set_ylabel('频次')
        
        # 4. 玩家动作对比
        players = list(range(4))
        action_types = ["PASS", "PLAY", "CHI", "PENG", "GANG"]
        
        x = np.arange(len(players))
        width = 0.15
        
        for i, action in enumerate(action_types):
            player_counts = [self.player_action_counts[p][action] for p in players]
            ax4.bar(x + i * width, player_counts, width, label=action)
        
        ax4.set_title('各玩家动作分布', fontsize=14, fontweight='bold')
        ax4.set_xlabel('玩家ID')
        ax4.set_ylabel('动作次数')
        ax4.set_xticks(x + width * 2)
        ax4.set_xticklabels([f'玩家{i}' for i in players])
        ax4.legend()
        
        plt.tight_layout()
        plt.show()
    
    def save_results_to_file(self, output_file):
        """保存分析结果到文件"""
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("麻将对局动作统计分析报告\n")
            f.write("=" * 60 + "\n")
            f.write(f"分析的游戏数量: {self.games_analyzed}\n")
            f.write(f"总动作数量: {self.total_actions}\n\n")
            
            f.write("各动作类型统计:\n")
            f.write("-" * 40 + "\n")
            
            sorted_actions = sorted(self.action_counts.items(), key=lambda x: x[1], reverse=True)
            for action, count in sorted_actions:
                percentage = (count / self.total_actions) * 100 if self.total_actions > 0 else 0
                f.write(f"{action:10s}: {count:6d} 次 ({percentage:6.2f}%)\n")
            
            # 保存详细统计
            special_actions = ["CHI", "PENG", "GANG", "BUGANG", "HU"]
            special_total = sum(self.action_counts[action] for action in special_actions)
            special_percentage = (special_total / self.total_actions) * 100 if self.total_actions > 0 else 0
            
            f.write(f"\n特殊动作总数 (吃碰杠胡): {special_total} 次 ({special_percentage:.2f}%)\n")
            f.write(f"PASS动作占比: {(self.action_counts['PASS'] / self.total_actions) * 100:.2f}%\n")
            f.write(f"PLAY动作占比: {(self.action_counts['PLAY'] / self.total_actions) * 100:.2f}%\n")


def main():
    """主函数"""
    analyzer = MahjongDataAnalyzer()
    
    # 要分析的文件和文件夹列表
    data_sources = [
        r"F:\mjdata\mjdata\training_data4",  # 示例数据文件夹路径
        # 如果您有其他数据文件夹，请在这里添加路径
        # r"f:\mjdata\mjdata\training_data2",  # 如果可以访问的话
    ]
    
    print("开始分析麻将数据...")
    
    for source in data_sources:
        if os.path.isfile(source) and source.endswith('.json'):
            print(f"分析文件: {source}")
            analyzer.analyze_json_file(source)
        elif os.path.isdir(source):
            print(f"分析文件夹: {source}")
            analyzer.analyze_folder(source)
        else:
            print(f"跳过不存在的路径: {source}")
    
    if analyzer.games_analyzed == 0:
        print("没有找到可分析的数据文件")
        return
    
    # 输出统计结果
    analyzer.print_statistics()
    
    # 保存结果到文件
    output_file = "mahjong_analysis_report.txt"
    analyzer.save_results_to_file(output_file)
    print(f"\n分析报告已保存到: {output_file}")
    
    # 绘制图表（可选）
    try:
        import matplotlib.pyplot as plt
        analyzer.plot_statistics()
    except ImportError:
        print("\n注意: 需要安装matplotlib库才能显示图表")
        print("安装命令: pip install matplotlib")
    except Exception as e:
        print(f"\n绘图时出现错误: {e}")


if __name__ == "__main__":
    main()
