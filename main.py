# main.py

import sys
import os
sys.path.append('src')

from task1_time_segmentation import TimeSegmentationAnalyzer
from task2_signal_optimization import SignalOptimizationEngine
from task3_parking_analysis import CruisingVehicleDetector
from task4_control_evaluation import TrafficControlEvaluator
from config.attachments_config import print_config_summary, get_data_config

import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['DejaVu Serif']

def main():
    """主执行函数 - 基于真实附件的版本"""
    print("=== 交通流量管控分析系统 - 真实数据版本 ===\n")
    
    # 打印配置信息
    print_config_summary()
    
    # 数据路径
    data_path = "data/raw/data.csv"
 
    try:
        # 创建结果目录
        os.makedirs('results', exist_ok=True)
        
        # === 任务1：时段划分与车流量估计 ===
        print("\n【任务1】时段划分与车流量估计")
        analyzer = TimeSegmentationAnalyzer()
        
        # 加载数据
        data_paths = ["data/raw/data.csv", "data100.xlsx", "data.csv", "../data.csv"]
        # data_paths = ["data/raw/data100.xlsx"]
        data_loaded = False
        
        for path in data_paths:
            if os.path.exists(path):
                analyzer.load_and_preprocess_data(path)
                data_loaded = True
                break
        
        if not data_loaded:
            raise FileNotFoundError("未找到数据文件")
        
        # 执行任务1分析
        analyzer.calculate_hourly_flow()
        analyzer.segment_time_periods()
        analyzer.identify_traffic_phases()
        analyzer.estimate_phase_flows_by_segments()
        
        print("✓ 任务1完成：时段划分和车流量估计")
        
        # === 任务2：信号灯优化配置 ===
        print("\n【任务2】信号灯优化配置")
        optimizer = SignalOptimizationEngine(task1_analyzer=analyzer)
        
        # 加载交通流数据
        optimizer.load_traffic_flows_from_task1()
        
        # 执行信号优化
        optimal_timings = optimizer.optimize_all_periods()
        
        print("✓ 任务2完成：信号灯优化配置")
        
        # === 任务3：巡游车辆识别与停车需求预测 ===
        print("\n【任务3】巡游车辆识别与停车需求预测")
        parking_analyzer = CruisingVehicleDetector(task1_analyzer=analyzer)
        
        # 加载五一黄金周数据
        parking_analyzer.load_holiday_data()
        
        # 识别巡游车辆
        cruising_vehicles = parking_analyzer.identify_cruising_vehicles()
        
        # 估算停车需求
        parking_demand = parking_analyzer.estimate_parking_demand()
        
        print("✓ 任务3完成：巡游车辆识别与停车需求预测")
        
        # === 任务4：交通管控措施效果评价 ===
        print("\n【任务4】交通管控措施效果评价")
        evaluator = TrafficControlEvaluator(
            task1_analyzer=analyzer,
            task2_optimizer=optimizer, 
            task3_parking=parking_analyzer
        )
        
        # 生成基准场景
        evaluator.generate_baseline_scenario()
        
        # 模拟管控场景
        evaluator.simulate_controlled_scenario()
        
        # 评价管控效果
        evaluation_results = evaluator.evaluate_control_effectiveness()
        
        print("✓ 任务4完成：交通管控措施效果评价")
        
        # === 生成报告和可视化 ===
        print("\n【结果输出】")
        
        # 任务1可视化
        analyzer.visualize_results()
        task1_report = analyzer.generate_report()
        
        # 任务2可视化
        optimizer.visualize_optimization_results()
        task2_report = optimizer.generate_optimization_report()
        
        # 任务3可视化
        parking_analyzer.visualize_cruising_analysis()
        task3_report = parking_analyzer.generate_parking_report()
        
        # 任务4可视化
        evaluator.visualize_evaluation_results()
        task4_report = evaluator.generate_evaluation_report()
        
        # 打印综合报告
        print("\n=== 综合分析报告 ===")
        print(f"数据规模：{task1_report['data_count']}条记录")
        print(f"时段划分：{len(task1_report['time_segments'])}个时段")
        print(f"优化交叉口：{task2_report['optimization_summary']['优化交叉口数量']}个")
        print(f"平均综合速度：{task2_report['optimization_summary']['平均综合速度']}km/h")
        
        print(f"\n五一黄金周停车分析：")
        print(f"分析车辆总数：{task3_report['total_vehicles_analyzed']}辆")
        print(f"识别巡游车辆：{task3_report['cruising_vehicles_identified']}辆")
        print(f"巡游率：{task3_report['cruising_rate']:.1%}")
        
        print(f"\n管控措施效果评价：")
        print(f"总体效果等级：{task4_report['evaluation_summary']['总体效果等级']}")
        print(f"平均综合评分：{task4_report['evaluation_summary']['平均综合评分']}")
        
        print("\n各道路管控效果：")
        for road, result in task4_report['road_specific_results'].items():
            print(f"{road}: 评分{result['综合评分']}, 等级{result['管控效果等级']}, "
                  f"效率改善{result['交通效率改善率']}")
        
        print("\n管控措施效果排名：")
        for i, measure in enumerate(task4_report['control_measures_ranking'], 1):
            print(f"{i}. {measure['措施名称']}: {measure['效果评分']}分 - {measure['主要贡献']}")
        
        print("\n改进建议：")
        for i, recommendation in enumerate(task4_report['recommendations'], 1):
            print(f"{i}. {recommendation}")
        
        return analyzer, optimizer, parking_analyzer, evaluator
        
    except Exception as e:
        print(f"分析过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None, None

if __name__ == "__main__":
    analyzer, optimizer, parking_analyzer, evaluator = main()