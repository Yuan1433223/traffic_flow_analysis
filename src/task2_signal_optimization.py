# src/task2_signal_optimization.py

import pandas as pd
import numpy as np
from scipy.optimize import differential_evolution, minimize
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

@dataclass
class IntersectionInfo:
    """交叉口信息数据结构"""
    name: str
    location: Tuple[float, float]  # (x, y) 坐标
    road1: str  # 主路1名称
    road2: str  # 主路2名称
    distance_to_next: float  # 到下个交叉口距离(米)

@dataclass
class SignalTiming:
    """信号配时方案数据结构"""
    cycle_time: int  # 周期时长(秒)
    green_time_ns: int  # 南北向绿灯时间
    green_time_ew: int  # 东西向绿灯时间
    yellow_time: int  # 黄灯时间
    all_red_time: int  # 全红时间

class SignalOptimizationEngine:
    """信号灯优化配置引擎"""
    
    def __init__(self, task1_analyzer=None):
        """
        初始化优化引擎
        Args:
            task1_analyzer: 任务1的分析器实例
        """
        self.task1_analyzer = task1_analyzer
        self.intersections = self._initialize_intersections()
        self.traffic_flows = {}
        self.optimal_timings = {}
        self.optimization_results = {}
        
        # 交通流参数
        self.free_flow_speed = 50  # km/h 自由流速度
        self.jam_density = 0.2     # veh/m 阻塞密度
        self.saturation_flow = 1800  # veh/h 饱和流量
###########################################################################################      
    def _initialize_intersections(self):
        """初始化交叉口信息 - 基于附件1的实际距离"""
        # 从附件1加载实际距离数据
        distance_data = self._load_intersection_distances()

        intersections = [
            IntersectionInfo("经中路-环北路", (0, 1800), "经中路", "环北路", 
                            distance_data.get("经中路-环北路", 200)),
            IntersectionInfo("经中路-纬一路", (0, 1600), "经中路", "纬一路", 
                            distance_data.get("经中路-纬一路", 200)),
            IntersectionInfo("经中路-纬二路", (0, 1400), "经中路", "纬二路", 
                            distance_data.get("经中路-纬二路", 200)),
            IntersectionInfo("经中路-纬中路", (0, 1200), "经中路", "纬中路", 
                            distance_data.get("经中路-纬中路", 200)),
            IntersectionInfo("经中路-纬三路", (0, 1000), "经中路", "纬三路", 
                            distance_data.get("经中路-纬三路", 200)),
            IntersectionInfo("经中路-纬四路", (0, 800), "经中路", "纬四路", 
                            distance_data.get("经中路-纬四路", 200)),
            IntersectionInfo("经中路-纬五路", (0, 600), "经中路", "纬五路", 
                            distance_data.get("经中路-纬五路", 200)),
            IntersectionInfo("经中路-纬六路", (0, 400), "经中路", "纬六路", 
                            distance_data.get("经中路-纬六路", 200)),
            IntersectionInfo("经中路-环南路", (0, 0), "经中路", "环南路", 0),

            IntersectionInfo("纬中路-环西路", (-1750, 1200), "纬中路", "环西路", 
                            distance_data.get("纬中路-环西路", 500)),
            IntersectionInfo("纬中路-经中路", (0, 1200), "纬中路", "经中路", 
                            distance_data.get("纬中路-经中路", 500)),
            IntersectionInfo("纬中路-环东路", (1750, 1200), "纬中路", "环东路", 0),
        ]

        return {inter.name: inter for inter in intersections}

    def _load_intersection_distances(self):
        """从配置文件加载交叉口距离信息"""
        from config.attachments_config import get_intersection_distances
        distance_data = get_intersection_distances()
        print(f"从配置文件加载{len(distance_data)}个交叉口距离信息")
        return distance_data
###########################################################################################   
    def load_traffic_flows_from_task1(self):
        """从任务1获取交通流数据"""
        if not self.task1_analyzer:
            raise ValueError("需要任务1分析器实例")
        
        if not hasattr(self.task1_analyzer, 'time_segments'):
            raise ValueError("任务1未完成时段划分")
        
        # 获取各时段的交通流数据
        self.traffic_flows = {}
        
        for i, segment in enumerate(self.task1_analyzer.time_segments):
            segment_name = f"时段{i+1}({segment['start']:02d}-{segment['end']:02d})"
            
            # 从任务1获取该时段的车流量数据
            if hasattr(self.task1_analyzer, 'phase_flows'):
                phase_data = self.task1_analyzer.phase_flows.get(segment_name, {})
                total_flow = sum(phase_data.values())
            else:
                # 计算该时段总流量
                segment_data = self.task1_analyzer.data[
                    (self.task1_analyzer.data['小时'] >= segment['start']) & 
                    (self.task1_analyzer.data['小时'] < segment['end'])
                ]
                total_flow = len(segment_data)
            
            # 分配到各个交叉口 (简化假设：均匀分布)
            flow_per_intersection = total_flow // len(self.intersections)
            
            self.traffic_flows[segment_name] = {
                'total_flow': total_flow,
                'flow_per_intersection': flow_per_intersection,
                'time_duration': segment['end'] - segment['start']
            }
        
        print(f"已加载{len(self.traffic_flows)}个时段的交通流数据")
        return self.traffic_flows
    
    def calculate_flow_ratios(self, intersection_name: str, time_period: str) -> Dict[str, float]:
        """
        计算交叉口各方向流量比
        Args:
            intersection_name: 交叉口名称
            time_period: 时段名称
        Returns:
            各方向流量比字典
        """
        intersection = self.intersections[intersection_name]
        
        # 基于交叉口类型和主路确定流量比
        if "经中路" in intersection.road1:
            # 经中路为南北向主路
            ns_ratio = 0.6  # 南北向流量比重
            ew_ratio = 0.4  # 东西向流量比重
        else:
            # 纬中路为东西向主路
            ns_ratio = 0.4
            ew_ratio = 0.6
        
        return {
            'north_south': ns_ratio,
            'east_west': ew_ratio
        }
    
    def webster_optimal_cycle(self, total_critical_flow: float) -> int:
        """
        韦伯斯特最优周期长度计算
        Args:
            total_critical_flow: 总临界流量 (veh/h)
        Returns:
            最优周期长度 (秒)
        """
        lost_time = 8  # 假设总损失时间8秒
        
        if total_critical_flow <= 0:
            return 90  # 默认周期
        
        # 韦伯斯特公式: C = (1.5L + 5) / (1 - Y)
        # Y = 总临界流量比
        Y = total_critical_flow / self.saturation_flow
        Y = min(Y, 0.9)  # 限制最大流量比
        
        optimal_cycle = (1.5 * lost_time + 5) / (1 - Y)
        
        # 约束在合理范围内
        return int(np.clip(optimal_cycle, 60, 200))
    
    def calculate_green_times(self, cycle_time: int, flow_ratios: Dict[str, float]) -> Tuple[int, int]:
        """
        计算各相位绿灯时间
        Args:
            cycle_time: 周期时长
            flow_ratios: 流量比
        Returns:
            (南北向绿灯时间, 东西向绿灯时间)
        """
        total_lost_time = 8  # 黄灯+全红时间
        effective_green = cycle_time - total_lost_time
        
        ns_ratio = flow_ratios['north_south']
        ew_ratio = flow_ratios['east_west']
        
        # 按流量比分配绿灯时间
        ns_green = int(effective_green * ns_ratio / (ns_ratio + ew_ratio))
        ew_green = effective_green - ns_green
        
        # 确保最小绿灯时间
        min_green = 15
        if ns_green < min_green:
            ns_green = min_green
            ew_green = effective_green - min_green
        if ew_green < min_green:
            ew_green = min_green
            ns_green = effective_green - min_green
        
        return ns_green, ew_green
    
    def speed_delay_model(self, flow_rate: float, green_ratio: float, cycle_time: int) -> Dict[str, float]:
        """
        基于HCM的速度-延误模型
        Args:
            flow_rate: 流量率 (veh/h)
            green_ratio: 绿信比
            cycle_time: 周期时长
        Returns:
            包含速度、延误等指标的字典
        """
        # 服务流量率
        capacity = self.saturation_flow * green_ratio
        
        # 饱和度
        x = flow_rate / capacity if capacity > 0 else 1.0
        x = min(x, 0.95)  # 限制最大饱和度
        
        # 平均延误 (HCM公式)
        if x < 0.8:
            delay = (cycle_time * (1 - green_ratio)**2) / (2 * (1 - green_ratio * x))
        else:
            # 过饱和情况的延误估算
            delay = cycle_time * 0.5 + (x - 0.8) * 50
        
        delay = max(delay, 0)
        
        # 基于延误计算速度
        if delay < 20:
            speed = self.free_flow_speed * (1 - delay / 100)
        else:
            speed = self.free_flow_speed * 0.5 * np.exp(-delay / 50)
        
        speed = max(speed, 5)  # 最低速度5km/h
        
        return {
            'speed': speed,
            'delay': delay,
            'saturation': x,
            'capacity': capacity
        }
    
    def optimize_single_intersection(self, intersection_name: str, time_period: str) -> SignalTiming:
        """
        优化单个交叉口的信号配时
        Args:
            intersection_name: 交叉口名称  
            time_period: 时段名称
        Returns:
            优化后的信号配时方案
        """
        flow_data = self.traffic_flows[time_period]
        flow_ratios = self.calculate_flow_ratios(intersection_name, time_period)
        
        # 计算各方向流量
        total_flow = flow_data['flow_per_intersection']
        ns_flow = total_flow * flow_ratios['north_south']
        ew_flow = total_flow * flow_ratios['east_west']
        
        # 转换为小时流量
        time_duration = flow_data['time_duration']
        ns_hourly_flow = ns_flow / time_duration
        ew_hourly_flow = ew_flow / time_duration
        
        # 计算最优周期
        critical_flow = max(ns_hourly_flow, ew_hourly_flow)
        optimal_cycle = self.webster_optimal_cycle(critical_flow)
        
        # 计算绿灯时间
        ns_green, ew_green = self.calculate_green_times(optimal_cycle, flow_ratios)
        
        # 创建信号配时方案
        timing = SignalTiming(
            cycle_time=optimal_cycle,
            green_time_ns=ns_green,
            green_time_ew=ew_green,
            yellow_time=3,
            all_red_time=2
        )
        
        # 计算性能指标
        ns_green_ratio = ns_green / optimal_cycle
        ew_green_ratio = ew_green / optimal_cycle
        
        ns_performance = self.speed_delay_model(ns_hourly_flow, ns_green_ratio, optimal_cycle)
        ew_performance = self.speed_delay_model(ew_hourly_flow, ew_green_ratio, optimal_cycle)
        
        # 加权平均速度
        total_flow_weight = ns_hourly_flow + ew_hourly_flow
        if total_flow_weight > 0:
            avg_speed = (ns_performance['speed'] * ns_hourly_flow + 
                        ew_performance['speed'] * ew_hourly_flow) / total_flow_weight
        else:
            avg_speed = self.free_flow_speed
        
        return timing, {
            'avg_speed': avg_speed,
            'ns_performance': ns_performance,
            'ew_performance': ew_performance,
            'total_delay': ns_performance['delay'] + ew_performance['delay']
        }
    
    def coordinate_intersections(self, time_period: str) -> Dict[str, SignalTiming]:
        """
        协调控制多个交叉口
        Args:
            time_period: 时段名称
        Returns:
            各交叉口的协调配时方案
        """
        print(f"正在优化{time_period}的信号协调控制...")
        
        coordinated_timings = {}
        performance_metrics = {}
        
        # 先进行独立优化
        for intersection_name in self.intersections.keys():
            timing, performance = self.optimize_single_intersection(intersection_name, time_period)
            coordinated_timings[intersection_name] = timing
            performance_metrics[intersection_name] = performance
        
        # 同一条路的交叉口使用相同周期长度
        # 经中路交叉口协调
        jing_intersections = [name for name in self.intersections.keys() if "经中路" in name]
        if jing_intersections:
            # 取平均周期长度
            avg_cycle = np.mean([coordinated_timings[name].cycle_time for name in jing_intersections])
            common_cycle = int(avg_cycle)
            
            # 重新计算绿灯时间
            for intersection_name in jing_intersections:
                flow_ratios = self.calculate_flow_ratios(intersection_name, time_period)
                ns_green, ew_green = self.calculate_green_times(common_cycle, flow_ratios)
                
                coordinated_timings[intersection_name] = SignalTiming(
                    cycle_time=common_cycle,
                    green_time_ns=ns_green,
                    green_time_ew=ew_green,
                    yellow_time=3,
                    all_red_time=2
                )
        
        # 纬中路交叉口协调
        wei_intersections = [name for name in self.intersections.keys() if "纬中路" in name]
        if wei_intersections:
            avg_cycle = np.mean([coordinated_timings[name].cycle_time for name in wei_intersections])
            common_cycle = int(avg_cycle)
            
            for intersection_name in wei_intersections:
                flow_ratios = self.calculate_flow_ratios(intersection_name, time_period)
                ns_green, ew_green = self.calculate_green_times(common_cycle, flow_ratios)
                
                coordinated_timings[intersection_name] = SignalTiming(
                    cycle_time=common_cycle,
                    green_time_ns=ns_green,
                    green_time_ew=ew_green,
                    yellow_time=3,
                    all_red_time=2
                )
        
        return coordinated_timings, performance_metrics
    
    def optimize_all_periods(self) -> Dict[str, Dict[str, SignalTiming]]:
        """优化所有时段的信号配时"""
        if not self.traffic_flows:
            self.load_traffic_flows_from_task1()
        
        all_optimal_timings = {}
        all_performance = {}
        
        for time_period in self.traffic_flows.keys():
            timings, performance = self.coordinate_intersections(time_period)
            all_optimal_timings[time_period] = timings
            all_performance[time_period] = performance
        
        self.optimal_timings = all_optimal_timings
        self.optimization_results = all_performance
        
        return all_optimal_timings
    
    def calculate_arterial_speed(self, arterial_name: str, time_period: str) -> float:
        """
        计算干道平均行驶速度
        Args:
            arterial_name: 干道名称 ("经中路" 或 "纬中路")
            time_period: 时段名称
        Returns:
            干道平均速度 km/h
        """
        if time_period not in self.optimization_results:
            return 0
        
        arterial_intersections = [name for name in self.intersections.keys() 
                                if arterial_name in name]
        
        if not arterial_intersections:
            return 0
        
        total_speed_weighted = 0
        total_weight = 0
        
        for intersection_name in arterial_intersections:
            if intersection_name in self.optimization_results[time_period]:
                performance = self.optimization_results[time_period][intersection_name]
                speed = performance['avg_speed']
                
                # 使用流量作为权重
                flow_ratios = self.calculate_flow_ratios(intersection_name, time_period)
                if arterial_name == "经中路":
                    weight = flow_ratios['north_south']
                else:
                    weight = flow_ratios['east_west']
                
                total_speed_weighted += speed * weight
                total_weight += weight
        
        return total_speed_weighted / total_weight if total_weight > 0 else 0
    
    def visualize_optimization_results(self):
        """可视化优化结果"""
        if not self.optimal_timings:
            print("请先运行优化算法")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. 各时段周期长度对比
        time_periods = list(self.optimal_timings.keys())
        intersections = list(self.intersections.keys())
        
        # 选择几个典型交叉口展示
        key_intersections = ["经中路-纬中路", "经中路-环北路", "纬中路-环西路"]
        
        cycles_data = []
        for period in time_periods:
            period_cycles = []
            for intersection in key_intersections:
                if intersection in self.optimal_timings[period]:
                    cycle = self.optimal_timings[period][intersection].cycle_time
                    period_cycles.append(cycle)
                else:
                    period_cycles.append(90)  # 默认值
            cycles_data.append(period_cycles)
        
        cycles_array = np.array(cycles_data)
        x = np.arange(len(time_periods))
        width = 0.25
        
        for i, intersection in enumerate(key_intersections):
            axes[0,0].bar(x + i*width, cycles_array[:, i], width, 
                         label=intersection.split('-')[1])
        
        axes[0,0].set_title('各时段信号周期长度')
        axes[0,0].set_xlabel('时段')
        axes[0,0].set_ylabel('周期长度(秒)')
        axes[0,0].set_xticks(x + width)
        axes[0,0].set_xticklabels([p.split('(')[0] for p in time_periods], rotation=45)
        axes[0,0].legend()
        
        # 2. 干道平均速度对比
        jing_speeds = []
        wei_speeds = []
        
        for period in time_periods:
            jing_speed = self.calculate_arterial_speed("经中路", period)
            wei_speed = self.calculate_arterial_speed("纬中路", period)
            jing_speeds.append(jing_speed)
            wei_speeds.append(wei_speed)
        
        axes[0,1].plot(range(len(time_periods)), jing_speeds, 'o-', label='经中路', linewidth=2)
        axes[0,1].plot(range(len(time_periods)), wei_speeds, 's-', label='纬中路', linewidth=2)
        axes[0,1].set_title('各时段干道平均速度')
        axes[0,1].set_xlabel('时段')
        axes[0,1].set_ylabel('平均速度(km/h)')
        axes[0,1].set_xticks(range(len(time_periods)))
        axes[0,1].set_xticklabels([p.split('(')[0] for p in time_periods], rotation=45)
        axes[0,1].legend()
        axes[0,1].grid(True, alpha=0.3)
        
        # 3. 绿信比分析
        period_idx = 0  # 选择第一个时段展示
        if time_periods:
            sample_period = time_periods[period_idx]
            intersection_names = []
            ns_ratios = []
            ew_ratios = []
            
            for intersection in key_intersections:
                if intersection in self.optimal_timings[sample_period]:
                    timing = self.optimal_timings[sample_period][intersection]
                    ns_ratio = timing.green_time_ns / timing.cycle_time
                    ew_ratio = timing.green_time_ew / timing.cycle_time
                    
                    intersection_names.append(intersection.split('-')[1])
                    ns_ratios.append(ns_ratio)
                    ew_ratios.append(ew_ratio)
            
            x = np.arange(len(intersection_names))
            axes[1,0].bar(x - width/2, ns_ratios, width, label='南北向', alpha=0.8)
            axes[1,0].bar(x + width/2, ew_ratios, width, label='东西向', alpha=0.8)
            axes[1,0].set_title(f'{sample_period.split("(")[0]}绿信比分配')
            axes[1,0].set_xlabel('交叉口')
            axes[1,0].set_ylabel('绿信比')
            axes[1,0].set_xticks(x)
            axes[1,0].set_xticklabels(intersection_names)
            axes[1,0].legend()
        
        # 4. 优化效果总结
        total_avg_speeds = []
        period_labels = []
        
        for period in time_periods:
            jing_speed = self.calculate_arterial_speed("经中路", period)
            wei_speed = self.calculate_arterial_speed("纬中路", period)
            combined_speed = (jing_speed + wei_speed) / 2
            
            total_avg_speeds.append(combined_speed)
            period_labels.append(period.split('(')[0])
        
        colors = plt.cm.viridis(np.linspace(0, 1, len(total_avg_speeds)))
        bars = axes[1,1].bar(period_labels, total_avg_speeds, color=colors, alpha=0.8)
        axes[1,1].set_title('各时段综合平均速度')
        axes[1,1].set_xlabel('时段')
        axes[1,1].set_ylabel('综合平均速度(km/h)')
        
        # 添加数值标签
        for bar, speed in zip(bars, total_avg_speeds):
            axes[1,1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                          f'{speed:.1f}', ha='center', va='bottom')
        
        plt.setp(axes[1,1].get_xticklabels(), rotation=45)
        
        plt.tight_layout()
        plt.savefig('results/task2_signal_optimization.png', dpi=300, bbox_inches='tight')
        print("信号优化结果已保存到 results/task2_signal_optimization.png")
        plt.show()
    
    def generate_optimization_report(self) -> Dict:
        """生成优化报告"""
        if not self.optimal_timings:
            return {"error": "请先运行优化算法"}
        
        report = {
            'optimization_summary': {},
            'arterial_speeds': {},
            'timing_plans': self.optimal_timings,
            'performance_metrics': self.optimization_results
        }
        
        # 计算各时段干道速度
        for time_period in self.optimal_timings.keys():
            jing_speed = self.calculate_arterial_speed("经中路", time_period)
            wei_speed = self.calculate_arterial_speed("纬中路", time_period)
            
            report['arterial_speeds'][time_period] = {
                '经中路平均速度': round(jing_speed, 2),
                '纬中路平均速度': round(wei_speed, 2),
                '综合平均速度': round((jing_speed + wei_speed) / 2, 2)
            }
        
        # 优化总结
        total_intersections = len(self.intersections)
        total_periods = len(self.optimal_timings)
        
        all_speeds = []
        for period_data in report['arterial_speeds'].values():
            all_speeds.append(period_data['综合平均速度'])
        
        report['optimization_summary'] = {
            '优化交叉口数量': total_intersections,
            '优化时段数量': total_periods,
            '平均综合速度': round(np.mean(all_speeds), 2),
            '最高综合速度': round(max(all_speeds), 2),
            '最低综合速度': round(min(all_speeds), 2),
            '速度提升评估': '基于韦伯斯特优化算法，实现了时段化精细配时'
        }
        
        return report

# 使用示例
if __name__ == "__main__":
    # 这里需要传入任务1的分析器实例
    print("任务2需要与任务1结合使用")
    print("请从main.py运行完整的分析流程")
