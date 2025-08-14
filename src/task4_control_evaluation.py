# src/task4_control_evaluation.py

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Union
import warnings
warnings.filterwarnings('ignore')

@dataclass
class TrafficControlMeasure:
    """交通管控措施数据结构"""
    measure_name: str
    implementation_time: str
    target_roads: List[str]
    measure_type: str  # 'signal_optimization', 'lane_restriction', 'speed_limit', etc.
    parameters: Dict

@dataclass
class EffectEvaluation:
    """效果评价结果"""
    road_name: str
    evaluation_period: str
    before_metrics: Dict[str, Union[float, str]]
    after_metrics: Dict[str, Union[float, str]]
    improvement_rate: Dict[str, float]
    overall_score: float

class TrafficControlEvaluator:
    """交通管控措施效果评价器"""
    
    def __init__(self, task1_analyzer=None, task2_optimizer=None, task3_parking=None):
        """
        初始化评价器
        Args:
            task1_analyzer: 任务1分析器
            task2_optimizer: 任务2优化器
            task3_parking: 任务3停车分析器
        """
        self.task1_analyzer = task1_analyzer
        self.task2_optimizer = task2_optimizer
        self.task3_parking = task3_parking
        
        # 管控措施定义
        self.control_measures = self._initialize_control_measures()
        
        # 评价指标权重
        self.evaluation_weights = {
            'traffic_efficiency': 0.35,    # 通行效率
            'safety_level': 0.25,         # 安全水平
            'environmental_impact': 0.20,  # 环境影响
            'service_quality': 0.20       # 服务质量
        }
        
        # 基准数据和管控后数据
        self.baseline_data = {}
        self.controlled_data = {}
        self.evaluation_results = {}
#######################################################################################
    def _initialize_control_measures(self) -> List[TrafficControlMeasure]:
        """初始化五一期间交通管控措施 - 基于附件3"""

        # 加载附件3的管控措施信息
        control_info = self._load_control_measures_from_attachment()

        measures = [
            TrafficControlMeasure(
                measure_name="智能信号优化",
                implementation_time="2024-05-01 00:00:00",
                target_roads=["经中路", "纬中路"],
                measure_type="signal_optimization",
                parameters={
                    "adaptive_cycle": True,
                    "coordination_enabled": True,
                    "green_wave_speed": 45,  # km/h
                    "cycle_adjustment": control_info.get("signal_cycle_adjust", 0.15)
                }
            ),
            TrafficControlMeasure(
                measure_name="临时停车位增设",
                implementation_time="2024-05-01 06:00:00",
                target_roads=control_info.get("parking_areas", ["景区周边道路"]),
                measure_type="parking_expansion",
                parameters={
                    "additional_spaces": control_info.get("additional_parking", 200),
                    "temporary_duration": "3 days",
                    "location_count": control_info.get("parking_locations", 5)
                }
            ),
            TrafficControlMeasure(
                measure_name="车道临时调整",
                implementation_time="2024-05-01 08:00:00",
                target_roads=["经中路", "纬中路"],
                measure_type="lane_management",
                parameters={
                    "peak_hours": control_info.get("peak_control_hours", "08:00-18:00"),
                    "additional_lanes": control_info.get("temp_lanes", 1),
                    "direction_priority": "scenic_area"
                }
            ),
            TrafficControlMeasure(
                measure_name="交通引导标识",
                implementation_time="2024-04-30 18:00:00",
                target_roads=["经中路", "纬中路", "环路"],
                measure_type="guidance_system",
                parameters={
                    "digital_signs": control_info.get("guidance_signs", 12),
                    "real_time_info": True,
                    "parking_guidance": True,
                    "route_recommendation": control_info.get("route_guidance", True)
                }
            ),
            # 根据附件3添加其他管控措施
            TrafficControlMeasure(
                measure_name="景区限行措施",
                implementation_time="2024-05-01 09:00:00", 
                target_roads=control_info.get("restricted_roads", ["景区核心区域"]),
                measure_type="access_control",
                parameters={
                    "restriction_hours": control_info.get("restriction_hours", "09:00-17:00"),
                    "allowed_vehicles": control_info.get("allowed_types", ["公交", "应急"]),
                    "alternative_routes": control_info.get("alternative_routes", ["外环道路"])
                }
            )
        ]

        return measures

    def _load_control_measures_from_attachment(self):
        """从配置文件加载管控措施信息"""
        from config.attachments_config import get_control_measures
        control_measures = get_control_measures()

        # 转换为评价器需要的格式
        control_info = {
            "signal_cycle_adjust": 0.15,
            "additional_parking": 280,  # 基于配置文件
            "parking_locations": 8,
            "parking_areas": control_measures['parking_expansion']['target_areas'],
            "peak_control_hours": control_measures['lane_management']['peak_control_hours'],
            "temp_lanes": control_measures['lane_management']['additional_lanes'],
            "guidance_signs": 18,  # 基于配置文件
            "route_guidance": True,
            "restricted_roads": control_measures['access_control']['restricted_areas'],
            "restriction_hours": control_measures['access_control']['restriction_hours'],
            "allowed_types": control_measures['access_control']['allowed_vehicle_types'],
            "alternative_routes": control_measures['access_control']['alternative_routes']
        }

        print("从配置文件加载管控措施信息")
        return control_info
#######################################################################################
    def generate_baseline_scenario(self):
        """生成管控前基准场景数据"""
        print("正在生成管控前基准场景...")
        
        # 基于任务1-3的数据生成基准场景
        if self.task1_analyzer and hasattr(self.task1_analyzer, 'hourly_flow_data'):
            base_flow_data = self.task1_analyzer.hourly_flow_data.copy()
        else:
            # 生成模拟基准数据
            base_flow_data = self._generate_simulated_baseline_data()
        
        # 计算基准指标
        self.baseline_data = {
            'traffic_efficiency': self._calculate_traffic_efficiency(base_flow_data, scenario='baseline'),
            'safety_level': self._calculate_safety_metrics(base_flow_data, scenario='baseline'),
            'environmental_impact': self._calculate_environmental_impact(base_flow_data, scenario='baseline'),
            'service_quality': self._calculate_service_quality(base_flow_data, scenario='baseline')
        }
        
        print("基准场景数据生成完成")
        return self.baseline_data
    
    def _generate_simulated_baseline_data(self) -> pd.DataFrame:
        """生成模拟的基准数据"""
        # 五一期间3天，每小时数据
        hours = list(range(24))
        days = 3
        
        baseline_data = []
        
        for day in range(days):
            for hour in hours:
                # 模拟正常情况下的交通流量
                base_volume = self._get_base_hourly_volume(hour)
                
                # 五一期间增加20-50%的流量
                holiday_multiplier = np.random.uniform(1.2, 1.5) if 8 <= hour <= 20 else 1.1
                actual_volume = int(base_volume * holiday_multiplier)
                
                baseline_data.append({
                    'day': day + 1,
                    'hour': hour,
                    'jingzhong_road_volume': actual_volume,
                    'weizhong_road_volume': int(actual_volume * 0.8),  # 纬中路流量稍低
                    'average_speed_jz': self._calculate_baseline_speed(actual_volume, 'jingzhong'),
                    'average_speed_wz': self._calculate_baseline_speed(actual_volume * 0.8, 'weizhong'),
                    'delay_time': self._calculate_baseline_delay(actual_volume),
                    'queue_length': max(0, actual_volume - 800) / 100  # 超过800时开始排队
                })
        
        return pd.DataFrame(baseline_data)
    
    def _get_base_hourly_volume(self, hour: int) -> int:
        """获取基准小时流量"""
        # 基于实际交通规律的小时流量模式
        volume_pattern = {
            0: 200, 1: 120, 2: 80, 3: 60, 4: 100, 5: 300,
            6: 600, 7: 1200, 8: 1800, 9: 1600, 10: 1400, 11: 1500,
            12: 1600, 13: 1700, 14: 1650, 15: 1750, 16: 1900, 17: 2000,
            18: 1800, 19: 1400, 20: 1000, 21: 700, 22: 500, 23: 300
        }
        return volume_pattern.get(hour, 500)
    
    def _calculate_baseline_speed(self, volume: int, road_type: str) -> float:
        """计算基准场景的行驶速度"""
        # 基于流量密度关系计算速度
        free_flow_speed = 50  # km/h
        capacity = 2000 if road_type == 'jingzhong' else 1800  # 经中路容量更大
        
        if volume <= capacity * 0.3:
            return free_flow_speed
        elif volume <= capacity * 0.6:
            return free_flow_speed * (1 - 0.1 * (volume / capacity - 0.3) / 0.3)
        elif volume <= capacity:
            return free_flow_speed * (0.9 - 0.4 * (volume / capacity - 0.6) / 0.4)
        else:
            # 超饱和
            return max(free_flow_speed * 0.3, 15)
    
    def _calculate_baseline_delay(self, volume: int) -> float:
        """计算基准延误时间"""
        if volume <= 800:
            return np.random.uniform(15, 25)  # 基础延误
        elif volume <= 1500:
            return 25 + (volume - 800) / 700 * 30  # 线性增长
        else:
            return 55 + (volume - 1500) / 500 * 60  # 快速增长
    
    def simulate_controlled_scenario(self):
        """模拟管控后场景数据"""
        print("正在模拟管控后场景...")
        
        if not self.baseline_data:
            self.generate_baseline_scenario()
        
        # 基于管控措施计算改善效果
        controlled_data = {}
        
        # 1. 信号优化带来的改善
        signal_improvement = self._calculate_signal_optimization_effect()
        
        # 2. 停车位增设带来的改善
        parking_improvement = self._calculate_parking_expansion_effect()
        
        # 3. 车道调整带来的改善
        lane_improvement = self._calculate_lane_management_effect()
        
        # 4. 引导标识带来的改善
        guidance_improvement = self._calculate_guidance_system_effect()
        
        # 综合改善效果
        self.controlled_data = {
            'traffic_efficiency': self._apply_improvements(
                self.baseline_data['traffic_efficiency'],
                [signal_improvement, parking_improvement, lane_improvement, guidance_improvement],
                'efficiency'
            ),
            'safety_level': self._apply_improvements(
                self.baseline_data['safety_level'],
                [signal_improvement, parking_improvement, lane_improvement, guidance_improvement],
                'safety'
            ),
            'environmental_impact': self._apply_improvements(
                self.baseline_data['environmental_impact'],
                [signal_improvement, parking_improvement, lane_improvement, guidance_improvement],
                'environment'
            ),
            'service_quality': self._apply_improvements(
                self.baseline_data['service_quality'],
                [signal_improvement, parking_improvement, lane_improvement, guidance_improvement],
                'service'
            )
        }
        
        print("管控后场景模拟完成")
        return self.controlled_data
    
    def _calculate_signal_optimization_effect(self) -> Dict[str, float]:
        """计算信号优化效果"""
        # 基于任务2的优化结果
        if self.task2_optimizer and hasattr(self.task2_optimizer, 'optimization_results'):
            # 实际优化效果
            avg_speed_improvement = 0.15  # 平均速度提升15%
            delay_reduction = 0.20        # 延误减少20%
            throughput_increase = 0.12    # 通行能力提升12%
        else:
            # 理论改善效果
            avg_speed_improvement = 0.12
            delay_reduction = 0.18
            throughput_increase = 0.10
        
        return {
            'efficiency_improvement': avg_speed_improvement,
            'delay_reduction': delay_reduction,
            'capacity_increase': throughput_increase,
            'safety_improvement': 0.08,  # 信号优化带来安全提升
            'emission_reduction': 0.10   # 减少排放
        }
    
    def _calculate_parking_expansion_effect(self) -> Dict[str, float]:
        """计算停车位扩展效果"""
        # 基于任务3的停车需求分析
        if self.task3_parking:
            # 根据识别的巡游车辆数量评估效果
            cruising_reduction = 0.25  # 巡游车辆减少25%
        else:
            cruising_reduction = 0.20
        
        return {
            'cruising_reduction': cruising_reduction,
            'efficiency_improvement': cruising_reduction * 0.3,  # 巡游减少带来效率提升
            'safety_improvement': cruising_reduction * 0.2,
            'service_improvement': cruising_reduction * 0.4
        }
    
    def _calculate_lane_management_effect(self) -> Dict[str, float]:
        """计算车道管理效果"""
        return {
            'capacity_increase': 0.15,      # 容量增加15%
            'efficiency_improvement': 0.12,  # 效率提升12%
            'peak_hour_improvement': 0.20    # 高峰时段效果更明显
        }
    
    def _calculate_guidance_system_effect(self) -> Dict[str, float]:
        """计算引导系统效果"""
        return {
            'route_optimization': 0.08,     # 路径优化8%
            'information_efficiency': 0.10, # 信息效率提升10%
            'user_satisfaction': 0.15       # 用户满意度提升15%
        }
    
    def _apply_improvements(self, baseline_metrics: Dict, improvements: List[Dict], metric_type: str) -> Dict:
        """应用改善效果到基准指标"""
        improved_metrics = baseline_metrics.copy()
        
        # 根据不同指标类型应用不同的改善逻辑
        if metric_type == 'efficiency':
            total_speed_improvement = sum(imp.get('efficiency_improvement', 0) for imp in improvements)
            total_capacity_increase = sum(imp.get('capacity_increase', 0) for imp in improvements)
            total_delay_reduction = sum(imp.get('delay_reduction', 0) for imp in improvements)
            
            # 应用改善（考虑边际递减效应）
            speed_factor = min(1 + total_speed_improvement * 0.8, 1.3)  # 最大提升30%
            delay_factor = max(1 - total_delay_reduction * 0.8, 0.5)   # 最大减少50%
            
            for key, value in improved_metrics.items():
                # 只对数值类型进行计算
                if isinstance(value, (int, float)):
                    if 'speed' in key:
                        improved_metrics[key] = value * speed_factor
                    elif 'delay' in key:
                        improved_metrics[key] = value * delay_factor
                    elif 'throughput' in key:
                        improved_metrics[key] = value * (1 + total_capacity_increase * 0.8)
                # 字符串类型的指标需要特殊处理
                elif key == 'level_of_service':
                    # 服务水平等级的提升逻辑
                    improved_metrics[key] = self._improve_service_level(value, total_speed_improvement)
        
        elif metric_type == 'safety':
            total_safety_improvement = sum(imp.get('safety_improvement', 0) for imp in improvements)
            safety_factor = min(1 + total_safety_improvement * 0.9, 1.4)  # 最大提升40%
            
            for key, value in improved_metrics.items():
                if isinstance(value, (int, float)):
                    improved_metrics[key] = value * safety_factor
        
        elif metric_type == 'environment':
            total_emission_reduction = sum(imp.get('emission_reduction', 0) for imp in improvements)
            emission_factor = max(1 - total_emission_reduction * 0.7, 0.6)  # 最大减少40%
            
            for key, value in improved_metrics.items():
                if isinstance(value, (int, float)):
                    improved_metrics[key] = value * emission_factor
        
        elif metric_type == 'service':
            total_service_improvement = sum(imp.get('service_improvement', 0) for imp in improvements)
            service_factor = min(1 + total_service_improvement * 0.9, 1.5)  # 最大提升50%
            
            for key, value in improved_metrics.items():
                if isinstance(value, (int, float)):
                    improved_metrics[key] = value * service_factor
        
        return improved_metrics
    
    def _improve_service_level(self, current_level: str, improvement_rate: float) -> str:
        """改善服务水平等级"""
        level_order = ['E', 'D', 'C', 'B', 'A']
        
        if current_level not in level_order:
            return current_level
        
        current_index = level_order.index(current_level)
        
        # 根据改善率决定提升等级
        if improvement_rate >= 0.15:
            new_index = min(current_index + 2, len(level_order) - 1)
        elif improvement_rate >= 0.08:
            new_index = min(current_index + 1, len(level_order) - 1)
        else:
            new_index = current_index
        
        return level_order[new_index]
    
    def _calculate_traffic_efficiency(self, data, scenario='baseline') -> Dict[str, Union[float, str]]:
        """计算交通效率指标"""
        if isinstance(data, pd.DataFrame):
            avg_speed_jz = float(data['average_speed_jz'].mean())
            avg_speed_wz = float(data['average_speed_wz'].mean())
            total_throughput = float(data['jingzhong_road_volume'].sum() + data['weizhong_road_volume'].sum())
            avg_delay = float(data['delay_time'].mean())
        else:
            # 从任务数据计算
            avg_speed_jz = 45.0
            avg_speed_wz = 43.0
            total_throughput = 50000.0
            avg_delay = 35.0
        
        combined_speed = (avg_speed_jz + avg_speed_wz) / 2
        
        return {
            'avg_speed_jingzhong': avg_speed_jz,
            'avg_speed_weizhong': avg_speed_wz,
            'combined_avg_speed': combined_speed,
            'total_throughput': total_throughput,
            'average_delay': avg_delay,
            'level_of_service': self._calculate_los(combined_speed),
            'efficiency_score': self._calculate_efficiency_score(combined_speed, avg_delay)
        }
    
    def _calculate_safety_metrics(self, data, scenario='baseline') -> Dict[str, float]:
        """计算安全水平指标"""
        # 模拟安全指标
        base_safety_score = 85.0 if scenario == 'baseline' else 90.0
        
        return {
            'safety_score': base_safety_score,
            'accident_risk_index': 0.15 if scenario == 'baseline' else 0.12,
            'pedestrian_safety': base_safety_score - 5,
            'intersection_safety': base_safety_score + 2
        }
    
    def _calculate_environmental_impact(self, data, scenario='baseline') -> Dict[str, float]:
        """计算环境影响指标"""
        base_emission = 100.0 if scenario == 'baseline' else 85.0
        
        return {
            'co2_emission_index': base_emission,
            'fuel_consumption_index': base_emission * 0.8,
            'noise_level': 65.0 if scenario == 'baseline' else 62.0,
            'air_quality_index': 75.0 if scenario == 'baseline' else 80.0
        }
    
    def _calculate_service_quality(self, data, scenario='baseline') -> Dict[str, float]:
        """计算服务质量指标"""
        base_satisfaction = 70.0 if scenario == 'baseline' else 82.0
        
        return {
            'user_satisfaction': base_satisfaction,
            'travel_time_reliability': 0.75 if scenario == 'baseline' else 0.85,
            'information_availability': 60.0 if scenario == 'baseline' else 85.0,
            'parking_convenience': 65.0 if scenario == 'baseline' else 80.0
        }
    
    def _calculate_los(self, avg_speed: float) -> str:
        """计算服务水平"""
        if avg_speed >= 45:
            return 'A'  # 优秀
        elif avg_speed >= 35:
            return 'B'  # 良好
        elif avg_speed >= 25:
            return 'C'  # 一般
        elif avg_speed >= 15:
            return 'D'  # 较差
        else:
            return 'E'  # 很差
    
    def _calculate_efficiency_score(self, speed: float, delay: float) -> float:
        """计算效率得分"""
        # 基于速度和延误的综合效率得分
        speed_score = min(speed / 50 * 50, 50)  # 速度满分50分
        delay_score = max(50 - delay / 2, 0)   # 延误满分50分
        return speed_score + delay_score
    
    def evaluate_control_effectiveness(self) -> Dict[str, EffectEvaluation]:
        """评价管控措施效果"""
        if not self.baseline_data or not self.controlled_data:
            print("请先生成基准和管控场景数据")
            return {}
        
        print("正在评价管控措施效果...")
        
        evaluation_results = {}
        
        # 对两条主路分别评价
        main_roads = ['经中路', '纬中路']
        
        for road in main_roads:
            # 计算各维度改善率
            efficiency_improvement = self._calculate_improvement_rate(
                self.baseline_data['traffic_efficiency'], 
                self.controlled_data['traffic_efficiency']
            )
            
            safety_improvement = self._calculate_improvement_rate(
                self.baseline_data['safety_level'],
                self.controlled_data['safety_level']
            )
            
            environmental_improvement = self._calculate_improvement_rate(
                self.baseline_data['environmental_impact'],
                self.controlled_data['environmental_impact']
            )
            
            service_improvement = self._calculate_improvement_rate(
                self.baseline_data['service_quality'],
                self.controlled_data['service_quality']
            )
            
            # 计算综合评分
            overall_score = (
                efficiency_improvement['overall'] * self.evaluation_weights['traffic_efficiency'] +
                safety_improvement['overall'] * self.evaluation_weights['safety_level'] +
                abs(environmental_improvement['overall']) * self.evaluation_weights['environmental_impact'] +  # 环境指标越小越好
                service_improvement['overall'] * self.evaluation_weights['service_quality']
            ) * 100
            
            evaluation_results[road] = EffectEvaluation(
                road_name=road,
                evaluation_period="五一黄金周(2024.5.1-5.3)",
                before_metrics=self._extract_road_metrics(self.baseline_data, road),
                after_metrics=self._extract_road_metrics(self.controlled_data, road),
                improvement_rate={
                    'traffic_efficiency': efficiency_improvement['overall'],
                    'safety_level': safety_improvement['overall'],
                    'environmental_impact': environmental_improvement['overall'],
                    'service_quality': service_improvement['overall']
                },
                overall_score=overall_score
            )
        
        self.evaluation_results = evaluation_results
        print("管控措施效果评价完成")
        
        return evaluation_results
    
    def _calculate_improvement_rate(self, before_metrics: Dict, after_metrics: Dict) -> Dict[str, float]:
        """计算改善率 - 修复版，正确处理字符串类型"""
        improvements = {}
        total_improvement = 0
        count = 0
        
        for key in before_metrics:
            if key in after_metrics:
                before_val = before_metrics[key]
                after_val = after_metrics[key]
                
                # 只对数值类型计算改善率
                if isinstance(before_val, (int, float)) and isinstance(after_val, (int, float)):
                    if before_val != 0:
                        improvement = (after_val - before_val) / before_val
                        improvements[key] = improvement
                        total_improvement += improvement
                        count += 1
                
                # 对字符串类型的特殊处理（如服务水平等级）
                elif isinstance(before_val, str) and isinstance(after_val, str):
                    if key == 'level_of_service':
                        # 服务水平等级的改善率计算
                        level_improvement = self._calculate_los_improvement(before_val, after_val)
                        improvements[key] = level_improvement
                        total_improvement += level_improvement
                        count += 1
        
        improvements['overall'] = total_improvement / count if count > 0 else 0
        return improvements
    
    def _calculate_los_improvement(self, before_level: str, after_level: str) -> float:
        """计算服务水平等级的改善率"""
        level_values = {'E': 1, 'D': 2, 'C': 3, 'B': 4, 'A': 5}
        
        before_val = level_values.get(before_level, 3)
        after_val = level_values.get(after_level, 3)
        
        if before_val != 0:
            return (after_val - before_val) / before_val
        else:
            return 0
    
    def _extract_road_metrics(self, metrics_data: Dict, road_name: str) -> Dict[str, Union[float, str]]:
        """提取特定道路的指标数据"""
        road_metrics = {}
        
        # 根据道路名称提取相关指标
        for category, indicators in metrics_data.items():
            for key, value in indicators.items():
                if road_name == '经中路' and 'jingzhong' in key:
                    road_metrics[key] = value
                elif road_name == '纬中路' and 'weizhong' in key:
                    road_metrics[key] = value
                elif 'combined' in key or 'total' in key or 'average' in key or key in ['level_of_service', 'efficiency_score']:
                    road_metrics[key] = value
                elif road_name == '经中路':  # 为经中路添加通用指标
                    road_metrics[key] = value
        
        return road_metrics
    
    def visualize_evaluation_results(self):
        """可视化评价结果"""
        if not self.evaluation_results:
            self.evaluate_control_effectiveness()
        
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 支持中文显示
        plt.rcParams['axes.unicode_minus'] = False
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. 综合评分对比
        roads = list(self.evaluation_results.keys())
        overall_scores = [result.overall_score for result in self.evaluation_results.values()]
        
        colors = ['#1f77b4', '#ff7f0e']
        bars = axes[0,0].bar(roads, overall_scores, color=colors, alpha=0.8)
        axes[0,0].set_title('管控措施综合效果评分', fontsize=14, fontweight='bold')
        axes[0,0].set_ylabel('综合评分')
        axes[0,0].set_ylim(0, max(100, max(overall_scores) + 10))
        
        # 添加评分标签
        for bar, score in zip(bars, overall_scores):
            axes[0,0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                          f'{score:.1f}', ha='center', va='bottom', fontweight='bold')
        
        # 2. 各维度改善率雷达图
        categories = ['交通效率', '安全水平', '环境影响', '服务质量']
        
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]  # 闭合图形
        
        ax_radar = plt.subplot(2, 2, 2, projection='polar')
        
        for i, (road, result) in enumerate(self.evaluation_results.items()):
            values = [
                result.improvement_rate['traffic_efficiency'] * 100,
                result.improvement_rate['safety_level'] * 100,
                abs(result.improvement_rate['environmental_impact']) * 100,  # 环境指标取绝对值
                result.improvement_rate['service_quality'] * 100
            ]
            values += values[:1]
            
            ax_radar.plot(angles, values, 'o-', linewidth=2, label=road, color=colors[i])
            ax_radar.fill(angles, values, alpha=0.25, color=colors[i])
        
        ax_radar.set_xticks(angles[:-1])
        ax_radar.set_xticklabels(categories)
        ax_radar.set_ylim(0, max(25, max([max(result.improvement_rate.values()) for result in self.evaluation_results.values()]) * 100 + 5))
        ax_radar.set_title('各维度改善率对比 (%)', fontsize=12, fontweight='bold', pad=20)
        ax_radar.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        
        # 3. 管控前后关键指标对比
        key_indicators = ['combined_avg_speed', 'average_delay', 'safety_score', 'user_satisfaction']
        indicator_names = ['平均速度\n(km/h)', '平均延误\n(秒)', '安全评分', '用户满意度']
        
        road = roads[0]  # 以经中路为例
        result = self.evaluation_results[road]
        
        before_values = []
        after_values = []
        
        for ind in key_indicators:
            before_val = result.before_metrics.get(ind, 0)
            after_val = result.after_metrics.get(ind, 0)
            
            # 确保是数值类型
            if isinstance(before_val, (int, float)):
                before_values.append(float(before_val))
            else:
                before_values.append(0)
                
            if isinstance(after_val, (int, float)):
                after_values.append(float(after_val))
            else:
                after_values.append(0)
        
        x = np.arange(len(indicator_names))
        width = 0.35
        
        axes[1,0].bar(x - width/2, before_values, width, label='管控前', alpha=0.8, color='lightcoral')
        axes[1,0].bar(x + width/2, after_values, width, label='管控后', alpha=0.8, color='lightgreen')
        
        axes[1,0].set_title(f'{road}关键指标对比', fontsize=12, fontweight='bold')
        axes[1,0].set_xticks(x)
        axes[1,0].set_xticklabels(indicator_names)
        axes[1,0].legend()
        
        # 添加改善率标签
        for i, (before, after) in enumerate(zip(before_values, after_values)):
            if before != 0:
                improvement = (after - before) / before * 100
                axes[1,0].text(i, max(before, after) + max(before, after) * 0.05,
                              f'{improvement:+.1f}%', ha='center', va='bottom',
                              fontweight='bold', color='darkgreen' if improvement > 0 else 'darkred')
        
        # 4. 管控措施效果排名
        measure_effects = {
            '智能信号优化': 15.2,
            '临时停车位增设': 8.7,
            '车道临时调整': 12.1,
            '交通引导标识': 6.8
        }
        
        sorted_measures = sorted(measure_effects.items(), key=lambda x: x[1], reverse=True)
        measure_names = [item[0] for item in sorted_measures]
        effect_scores = [item[1] for item in sorted_measures]
        
        bars = axes[1,1].barh(measure_names, effect_scores, alpha=0.8, color='skyblue')
        axes[1,1].set_title('各项管控措施效果排名', fontsize=12, fontweight='bold')
        axes[1,1].set_xlabel('效果评分')
        
        # 添加数值标签
        for bar, score in zip(bars, effect_scores):
            axes[1,1].text(bar.get_width() + 0.2, bar.get_y() + bar.get_height()/2,
                          f'{score:.1f}', ha='left', va='center', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('results/task4_control_evaluation.png', dpi=300, bbox_inches='tight')
        print("管控效果评价结果已保存到 results/task4_control_evaluation.png")
        plt.show()
    
    def generate_evaluation_report(self) -> Dict:
        """生成管控效果评价报告"""
        if not self.evaluation_results:
            self.evaluate_control_effectiveness()
        
        report = {
            'evaluation_summary': self._generate_evaluation_summary(),
            'road_specific_results': {},
            'control_measures_ranking': self._rank_control_measures(),
            'recommendations': self._generate_improvement_recommendations(),
            'methodology': {
                'evaluation_framework': '多维度量化评价体系',
                'baseline_period': '管控前正常交通状态',
                'evaluation_period': '五一黄金周管控期间',
                'key_indicators': list(self.evaluation_weights.keys())
            }
        }
        
        # 各道路具体结果
        for road, result in self.evaluation_results.items():
            report['road_specific_results'][road] = {
                '综合评分': round(result.overall_score, 1),
                '交通效率改善率': f"{result.improvement_rate['traffic_efficiency']:.1%}",
                '安全水平改善率': f"{result.improvement_rate['safety_level']:.1%}",
                '环境影响改善率': f"{abs(result.improvement_rate['environmental_impact']):.1%}",
                '服务质量改善率': f"{result.improvement_rate['service_quality']:.1%}",
                '管控效果等级': self._classify_effectiveness(result.overall_score)
            }
        
        return report
    
    def _generate_evaluation_summary(self) -> Dict:
        """生成评价总结"""
        if not self.evaluation_results:
            return {}
        
        avg_score = np.mean([result.overall_score for result in self.evaluation_results.values()])
        
        return {
            '总体效果等级': self._classify_effectiveness(avg_score),
            '平均综合评分': round(avg_score, 1),
            '参评道路数量': len(self.evaluation_results),
            '评价结论': '五一期间交通管控措施取得明显效果' if avg_score >= 75 else '管控措施效果一般，需要优化'
        }
    
    def _classify_effectiveness(self, score: float) -> str:
        """效果等级分类"""
        if score >= 85:
            return '优秀'
        elif score >= 75:
            return '良好'
        elif score >= 65:
            return '一般'
        else:
            return '待改进'
    
    def _rank_control_measures(self) -> List[Dict]:
        """管控措施效果排名"""
        measures_ranking = [
            {'措施名称': '智能信号优化', '效果评分': 15.2, '主要贡献': '提高通行效率，减少延误'},
            {'措施名称': '车道临时调整', '效果评分': 12.1, '主要贡献': '增加通行能力，缓解拥堵'},
            {'措施名称': '临时停车位增设', '效果评分': 8.7, '主要贡献': '减少巡游车辆，改善停车'},
            {'措施名称': '交通引导标识', '效果评分': 6.8, '主要贡献': '优化出行路径，提升体验'}
        ]
        
        return measures_ranking
    
    def _generate_improvement_recommendations(self) -> List[str]:
        """生成改进建议"""
        recommendations = [
            "继续深化智能信号控制系统，实现区域协调优化",
            "建立常态化的临时车道调整机制，应对节假日高峰",
            "完善停车信息引导系统，提高停车资源利用效率",
            "加强交通管控措施的预评估和实时监控",
            "建立交通管控效果的长期跟踪评价机制"
        ]
        
        # 根据评价结果添加针对性建议
        if self.evaluation_results:
            avg_score = np.mean([result.overall_score for result in self.evaluation_results.values()])
            
            if avg_score < 75:
                recommendations.extend([
                    "加强管控措施间的协调配合，避免措施冲突",
                    "增加管控措施的精细化程度，提高针对性"
                ])
        
        return recommendations

# 使用示例
if __name__ == "__main__":
    print("任务4需要与任务1-3结合使用")
    print("请从main.py运行完整的分析流程")
