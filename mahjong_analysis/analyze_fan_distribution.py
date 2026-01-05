import os
from collections import defaultdict
import argparse
import matplotlib.pyplot as plt
import matplotlib
from datetime import datetime


parser = argparse.ArgumentParser(description='Analyze Fan Distribution')
parser.add_argument('-p', '--path', type=str, default=r'F:\mjdata\mjdata\output2017', 
                    help='path to raw data folder')
args = parser.parse_args()


def analyze_fan_distribution(data_path):
    """分析番数和操作数分布"""
    
    # 统计数据
    total_games = 0
    huang_zhuang = 0
    
    fan_range = {
        '0-7番': (0, 7),
        '8-15番(青铜)': (8, 15),
        '16-23番(白银)': (16, 23),
        '24-31番(黄金)': (24, 31),
        '32-47番(铂金)': (32, 47),
        '48-63番(钻石)': (48, 63),
        '64+番(王者)': (64, 999),
    }
    
    action_ranges = {
        '<30步': (0, 29),
        '30-40步': (30, 39),
        '40-50步': (40, 49),
        '50-60步': (50, 59),
        '60-70步': (60, 69),
        '70-80步': (70, 79),
        '80-90步': (80, 89),
        '90+步': (90, 999),
    }
    
    fan_counts = defaultdict(int)
    action_counts_dict = defaultdict(int)
    all_fanshu = []
    all_actions = []
    
    # 读取所有txt文件
    dirs = os.listdir(data_path)
    files = []
    for dir in dirs:
        subfolder = os.path.join(data_path, dir)
        if os.path.isdir(subfolder):
            for file in os.listdir(subfolder):
                files.append(os.path.join(subfolder, file))
    
    print(f'Found {len(files)} txt files')
    print('Analyzing...')
    
    for file_idx, file in enumerate(files):
        if file_idx % 1000 == 0:
            print(f'Progress: {file_idx}/{len(files)}')
        
        try:
            with open(file, encoding='utf-8') as f:
                line = f.readline()
                count = 1
                outcome = ''
                fanxing = []
                action_count = 0
                
                while line:
                    line = line.strip('\n').split('\t')
                    
                    if count == 2:
                        outcome = line[-1]
                        fanxing = list(map(lambda x: x.strip("'"), line[2].strip('[]').split(',')))
                        total_games += 1
                        
                        if outcome == '荒庄':
                            huang_zhuang += 1
                        else:
                            # 计算番数
                            fanshu = 0
                            for fan in fanxing:
                                try:
                                    description, this_score = fan.split('-')
                                except:
                                    description = fan
                                    if description == '全带五':
                                        this_score = 16
                                    elif description == '三同刻':
                                        this_score = 16
                                    else:
                                        this_score = 0
                                
                                if description == '花牌':
                                    continue
                                
                                fanshu += int(this_score)
                            
                            all_fanshu.append(fanshu)
                            
                            # 番数区间统计
                            for range_name, (min_fan, max_fan) in fan_range.items():
                                if min_fan <= fanshu <= max_fan:
                                    fan_counts[range_name] += 1
                                    break
                    
                    if count > 6:
                        action = line[1]
                        if action not in ['补花']:
                            action_count += 1
                    
                    count += 1
                    line = f.readline()
                
                # 记录操作数
                if action_count > 0 and outcome != '荒庄':
                    all_actions.append(action_count)
                    
                    # 操作数区间统计
                    for range_name, (min_act, max_act) in action_ranges.items():
                        if min_act <= action_count <= max_act:
                            action_counts_dict[range_name] += 1
                            break
        except Exception as e:
            print(f'Error reading {file}: {e}')
            continue
    
    # 输出统计结果
    print("\n" + "="*70)
    print(" "*25 + "番数与操作数分布报告")
    print("="*70)
    print(f"\n总对局数: {total_games:,}")
    print(f"荒庄数: {huang_zhuang:,} ({huang_zhuang/total_games*100:.2f}%)")
    print(f"胡牌数: {total_games - huang_zhuang:,} ({(total_games-huang_zhuang)/total_games*100:.2f}%)")
    
    valid_games = total_games - huang_zhuang
    
    # 番数分布
    print("\n" + "-"*70)
    print("番数区间分布:")
    print("-"*70)
    print(f"{'区间':<20s} {'数量':>10s} {'占比':>10s} {'柱状图'}")
    print("-"*70)
    
    for range_name in ['0-7番', '8-15番(青铜)', '16-23番(白银)', '24-31番(黄金)', 
                       '32-47番(铂金)', '48-63番(钻石)', '64+番(王者)']:
        count = fan_counts[range_name]
        percentage = count / valid_games * 100 if valid_games > 0 else 0
        bar = '█' * int(percentage / 2)
        print(f"{range_name:<20s} {count:>10,d} {percentage:>9.2f}% {bar}")
    
    if all_fanshu:
        print(f"\n平均番数: {sum(all_fanshu)/len(all_fanshu):.1f}")
        print(f"最低番数: {min(all_fanshu)}")
        print(f"最高番数: {max(all_fanshu)}")
    
    # 操作数分布
    print("\n" + "-"*70)
    print("操作数区间分布:")
    print("-"*70)
    print(f"{'区间':<20s} {'数量':>10s} {'占比':>10s} {'柱状图'}")
    print("-"*70)
    
    for range_name in ['<30步', '30-40步', '40-50步', '50-60步', 
                       '60-70步', '70-80步', '80-90步', '90+步']:
        count = action_counts_dict[range_name]
        percentage = count / valid_games * 100 if valid_games > 0 else 0
        bar = '█' * int(percentage / 2)
        print(f"{range_name:<20s} {count:>10,d} {percentage:>9.2f}% {bar}")
    
    if all_actions:
        print(f"\n平均操作数: {sum(all_actions)/len(all_actions):.1f}")
        print(f"最少操作数: {min(all_actions)}")
        print(f"最多操作数: {max(all_actions)}")
    
    # 高手数据统计
    print("\n" + "-"*70)
    print("高手数据统计 (黄金及以上 + 操作数40-90步):")
    print("-"*70)
    
    expert_count = sum(fan_counts[k] for k in ['24-31番(黄金)', '32-47番(铂金)', 
                                                '48-63番(钻石)', '64+番(王者)'])
    expert_percentage = expert_count / valid_games * 100 if valid_games > 0 else 0
    print(f"黄金及以上对局数: {expert_count:,} ({expert_percentage:.2f}%)")
    
    expert_action_count = sum(action_counts_dict[k] for k in ['40-50步', '50-60步', 
                                                               '60-70步', '70-80步', '80-90步'])
    expert_action_percentage = expert_action_count / valid_games * 100 if valid_games > 0 else 0
    print(f"操作数40-90步对局数: {expert_action_count:,} ({expert_action_percentage:.2f}%)")
    
    print("\n" + "="*70)
    
 


if __name__ == '__main__':
    analyze_fan_distribution(args.path)
