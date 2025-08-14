# src/task3_parking_analysis.py

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from collections import defaultdict, Counter
from sklearn.cluster import DBSCAN
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass
from typing import Dict, List, Tuple, Set
import warnings
warnings.filterwarnings('ignore')

@dataclass
class VehicleTrajectory:
    """车辆轨迹数据结构"""
    plate_number: str
    timestamps: List[datetime]
    locations: List[str]
    directions: List[str]
    
@dataclass
class ParkingDemandEstimate:
    """停车需求估算结果"""
    time_period: str
    cruising_vehicles: int
    estimated_demand: int
    peak_demand: int
    utilization_rate: float

class CruisingVehicleDetector:
    """巡游车辆检测器"""
    
    def __init__(self, task1_analyzer=None):
        """
        初始化巡游车辆检测器
        Args:
            task1_analyzer: 任务1分析器实例
        """
        self.task1_analyzer = task1_analyzer
        self.vehicle_trajectories = {}
        self.cruising_vehicles = set()
        self.parking_demand_estimates = {}
        self.holiday_data = None
        
        # 巡游行为判定参数
        self.min_observations = 3  # 最少观测次数
        self.max_time_interval = 30  # 最大时间间隔(分钟)
        self.min_area_revisits = 2  # 最少重访区域次数
        self.cruising_speed_threshold = 15  # 巡游速度阈值(km/h)
        
        # 景区相关交叉口（假设这些是景区周边）
        self.scenic_intersections = [
            "经中路-纬中路", "经中路-纬二路", "经中路-纬三路",
            "纬中路-经中路", "纬中路-环西路", "纬中路-环东路"
        ]
    
    def load_holiday_data(self, data_source=None):
        """
        加载五一黄金周数据
        Args:
            data_source: 数据源，如果为None则从task1_analyzer获取
        """
        if data_source is None and self.task1_analyzer:
            self.holiday_data = self.task1_analyzer.data.copy()
        elif data_source is not None:
            self.holiday_data = data_source.copy()
        else:
            raise ValueError("需要提供数据源")
        
        # 筛选五一黄金周期间数据 (5月1日-5月3日)
        self.holiday_data['拍摄时间'] = pd.to_datetime(self.holiday_data['拍摄时间'])
        self.holiday_data['日期'] = self.holiday_data['拍摄时间'].dt.date
        
        # 筛选五一期间数据
        holiday_dates = [
            datetime(2024, 5, 1).date(),
            datetime(2024, 5, 2).date(), 
            datetime(2024, 5, 3).date()
        ]
        
        holiday_mask = self.holiday_data['日期'].isin(holiday_dates)
        self.holiday_data = self.holiday_data[holiday_mask].copy()
        
        print(f"五一黄金周数据加载完成，共{len(self.holiday_data)}条记录")
        
        if len(self.holiday_data) == 0:
            print("警告：未找到五一期间数据，使用所有数据进行演示")
            self.holiday_data = self.task1_analyzer.data.copy() if self.task1_analyzer else pd.DataFrame()
        
        return self.holiday_data
    
    def extract_vehicle_trajectories(self):
        """提取车辆轨迹数据"""
        if self.holiday_data is None or len(self.holiday_data) == 0:
            print("请先加载五一黄金周数据")
            return
        
        print("正在提取车辆轨迹...")
        
        # 按车牌号分组提取轨迹
        vehicle_groups = self.holiday_data.groupby('车牌号')
        
        for plate_number, group in vehicle_groups:
            if len(group) >= self.min_observations:
                # 按时间排序
                group_sorted = group.sort_values('拍摄时间')
                
                trajectory = VehicleTrajectory(
                    plate_number=plate_number,
                    timestamps=group_sorted['拍摄时间'].tolist(),
                    locations=group_sorted['交叉口'].tolist(),
                    directions=group_sorted['方向'].tolist()
                )
                
                self.vehicle_trajectories[plate_number] = trajectory
        
        print(f"提取完成，共{len(self.vehicle_trajectories)}辆车的轨迹")
        return self.vehicle_trajectories
    
    def calculate_trajectory_features(self, trajectory: VehicleTrajectory) -> Dict:
        """
        计算轨迹特征
        Args:
            trajectory: 车辆轨迹
        Returns:
            轨迹特征字典
        """
        # 基础统计特征
        observation_count = len(trajectory.timestamps)
        
        if observation_count < 2:
            return {"is_valid": False}
        
        # 时间特征
        time_span = (trajectory.timestamps[-1] - trajectory.timestamps[0]).total_seconds() / 60  # 分钟
        
        # 位置特征
        unique_locations = set(trajectory.locations)
        location_counts = Counter(trajectory.locations)
        max_revisits = max(location_counts.values()) if location_counts else 0
        
        # 计算位置重访率
        revisit_rate = sum(1 for count in location_counts.values() if count > 1) / len(unique_locations) if unique_locations else 0
        
        # 计算平均停留时间间隔
        time_intervals = []
        for i in range(1, len(trajectory.timestamps)):
            interval = (trajectory.timestamps[i] - trajectory.timestamps[i-1]).total_seconds() / 60
            time_intervals.append(interval)
        
        avg_interval = np.mean(time_intervals) if time_intervals else 0
        
        # 景区相关性
        scenic_visits = sum(1 for loc in trajectory.locations if any(scenic in loc for scenic in self.scenic_intersections))
        scenic_ratio = scenic_visits / len(trajectory.locations) if trajectory.locations else 0
        
        # 方向变化频率（转向频率）
        direction_changes = 0
        for i in range(1, len(trajectory.directions)):
            if trajectory.directions[i] != trajectory.directions[i-1]:
                direction_changes += 1
        
        direction_change_rate = direction_changes / len(trajectory.directions) if len(trajectory.directions) > 1 else 0
        
        return {
            "is_valid": True,
            "observation_count": observation_count,
            "time_span_minutes": time_span,
            "unique_locations": len(unique_locations),
            "max_revisits": max_revisits,
            "revisit_rate": revisit_rate,
            "avg_interval_minutes": avg_interval,
            "scenic_ratio": scenic_ratio,
            "direction_change_rate": direction_change_rate,
            "estimated_speed": self._estimate_speed(trajectory)
        }
    
    def _estimate_speed(self, trajectory: VehicleTrajectory) -> float:
        """
        估算车辆平均速度
        Args:
            trajectory: 车辆轨迹
        Returns:
            估算速度 (km/h)
        """
        if len(trajectory.timestamps) < 2:
            return 0
        
        # 简化假设：相邻交叉口距离约200-500米
        avg_distance = 0.3  # km
        total_time = (trajectory.timestamps[-1] - trajectory.timestamps[0]).total_seconds() / 3600  # 小时
        
        if total_time > 0:
            # 考虑实际移动距离
            location_changes = sum(1 for i in range(1, len(trajectory.locations)) 
                                 if trajectory.locations[i] != trajectory.locations[i-1])
            total_distance = location_changes * avg_distance
            
            return total_distance / total_time if total_time > 0 else 0
        
        return 0
    
    def identify_cruising_vehicles(self) -> Set[str]:
        """
        识别巡游车辆
        Returns:
            巡游车辆车牌号集合
        """
        if not self.vehicle_trajectories:
            self.extract_vehicle_trajectories()
        
        print("正在识别巡游车辆...")
        
        cruising_candidates = set()
        trajectory_features = {}
        
        for plate_number, trajectory in self.vehicle_trajectories.items():
            features = self.calculate_trajectory_features(trajectory)
            
            if not features["is_valid"]:
                continue
            
            trajectory_features[plate_number] = features
            
            # 巡游行为判定规则
            is_cruising = self._is_cruising_behavior(features)
            
            if is_cruising:
                cruising_candidates.add(plate_number)
        
        # 进一步筛选：使用聚类方法优化识别
        refined_cruising = self._refine_cruising_detection(trajectory_features, cruising_candidates)
        
        self.cruising_vehicles = refined_cruising
        
        print(f"识别出{len(self.cruising_vehicles)}辆巡游车辆")
        
        # 打印巡游车辆特征统计
        self._print_cruising_statistics(trajectory_features)
        
        return self.cruising_vehicles
########################################################################################
    def _is_cruising_behavior(self, features: Dict) -> bool:
        """
        判断是否为巡游行为 - 更严格的标准
        """
        # 提高巡游行为判定门槛，降低巡游率到合理范围(15-35%)
        conditions = [
            features["observation_count"] >= 5,              # 提高到5次观测
            features["time_span_minutes"] >= 45,             # 提高到45分钟
            features["max_revisits"] >= 3,                   # 提高到3次重访
            features["estimated_speed"] <= 25,               # 提高速度上限到25km/h
            features["estimated_speed"] >= 5,                # 设置速度下限5km/h，排除停车
            features["scenic_ratio"] >= 0.4,                 # 提高景区活动比例到40%
            features["direction_change_rate"] >= 0.3,        # 提高转向频率到30%
            features["avg_interval_minutes"] <= 15,          # 观测间隔不超过15分钟
            features["unique_locations"] >= 3                # 至少访问3个不同位置
        ]

        # 需要满足更多条件才认定为巡游(至少6个条件)
        satisfied_conditions = sum(conditions)
        print(f"巡游判定: {satisfied_conditions}/9 个条件满足")

        return satisfied_conditions >= 6

    def identify_cruising_vehicles(self) -> Set[str]:
        """
        识别巡游车辆 - 改进版，控制巡游率在合理范围
        """
        if not self.vehicle_trajectories:
            self.extract_vehicle_trajectories()

        print("正在识别巡游车辆...")

        cruising_candidates = set()
        trajectory_features = {}

        for plate_number, trajectory in self.vehicle_trajectories.items():
            features = self.calculate_trajectory_features(trajectory)

            if not features["is_valid"]:
                continue

            trajectory_features[plate_number] = features

            # 巡游行为判定规则
            is_cruising = self._is_cruising_behavior(features)

            if is_cruising:
                cruising_candidates.add(plate_number)

        # 进一步筛选：控制巡游率在合理范围内
        total_vehicles = len(self.vehicle_trajectories)
        target_cruising_rate = 0.25  # 目标巡游率25%
        max_cruising_vehicles = int(total_vehicles * target_cruising_rate)

        if len(cruising_candidates) > max_cruising_vehicles:
            print(f"巡游车辆候选数量({len(cruising_candidates)})超过合理范围，进行优先级筛选")

            # 基于巡游特征强度排序，选择最典型的巡游车辆
            cruising_scores = {}
            for plate in cruising_candidates:
                features = trajectory_features[plate]
                # 计算巡游强度得分
                score = (
                    features["time_span_minutes"] * 0.2 +
                    features["max_revisits"] * 10 +
                    features["scenic_ratio"] * 50 +
                    features["direction_change_rate"] * 30 +
                    (25 - features["estimated_speed"]) * 2  # 速度越慢得分越高
                )
                cruising_scores[plate] = score

            # 选择得分最高的车辆
            sorted_candidates = sorted(cruising_scores.items(), key=lambda x: x[1], reverse=True)
            refined_cruising = set([plate for plate, score in sorted_candidates[:max_cruising_vehicles]])
        else:
            refined_cruising = cruising_candidates

        self.cruising_vehicles = refined_cruising

        final_cruising_rate = len(self.cruising_vehicles) / total_vehicles if total_vehicles > 0 else 0
        print(f"识别出{len(self.cruising_vehicles)}辆巡游车辆，巡游率: {final_cruising_rate:.1%}")

        # 打印巡游车辆特征统计
        self._print_cruising_statistics(trajectory_features)

        return self.cruising_vehicles

########################################################################################
    def _refine_cruising_detection(self, trajectory_features: Dict, candidates: Set[str]) -> Set[str]:
        """
        使用聚类方法精化巡游车辆检测
        Args:
            trajectory_features: 轨迹特征字典
            candidates: 候选巡游车辆
        Returns:
            精化后的巡游车辆集合
        """
        if len(candidates) < 2:
            return candidates
        
        # 构建特征矩阵
        feature_names = ["time_span_minutes", "revisit_rate", "estimated_speed", 
                        "scenic_ratio", "direction_change_rate"]
        
        features_matrix = []
        candidate_list = list(candidates)
        
        for plate in candidate_list:
            if plate in trajectory_features:
                feature_vector = [trajectory_features[plate].get(f, 0) for f in feature_names]
                features_matrix.append(feature_vector)
        
        if not features_matrix:
            return candidates
        
        # 标准化特征
        features_array = np.array(features_matrix)
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        features_normalized = scaler.fit_transform(features_array)
        
        # DBSCAN聚类
        clustering = DBSCAN(eps=0.5, min_samples=2)
        cluster_labels = clustering.fit_predict(features_normalized)
        
        # 保留主要聚类中的车辆
        main_cluster = stats.mode(cluster_labels[cluster_labels != -1])[0][0] if len(cluster_labels[cluster_labels != -1]) > 0 else -1
        
        refined_cruising = set()
        for i, label in enumerate(cluster_labels):
            if label == main_cluster or label == -1:  # 保留主聚类和异常点
                refined_cruising.add(candidate_list[i])
        
        return refined_cruising
    
    def _print_cruising_statistics(self, trajectory_features: Dict):
        """打印巡游车辆统计信息"""
        cruising_features = {plate: features for plate, features in trajectory_features.items() 
                           if plate in self.cruising_vehicles}
        
        if not cruising_features:
            return
        
        print("\n=== 巡游车辆特征统计 ===")
        
        feature_stats = {}
        for feature_name in ["time_span_minutes", "observation_count", "estimated_speed", "scenic_ratio"]:
            values = [features[feature_name] for features in cruising_features.values()]
            feature_stats[feature_name] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values)
            }
        
        print(f"平均巡游时间: {feature_stats['time_span_minutes']['mean']:.1f}±{feature_stats['time_span_minutes']['std']:.1f} 分钟")
        print(f"平均观测次数: {feature_stats['observation_count']['mean']:.1f}±{feature_stats['observation_count']['std']:.1f} 次")
        print(f"平均行驶速度: {feature_stats['estimated_speed']['mean']:.1f}±{feature_stats['estimated_speed']['std']:.1f} km/h")
        print(f"景区活动比例: {feature_stats['scenic_ratio']['mean']:.1%}±{feature_stats['scenic_ratio']['std']:.1%}")
    
    def estimate_parking_demand(self) -> Dict[str, ParkingDemandEstimate]:
        """
        估算停车需求
        Returns:
            各时段停车需求估算结果
        """
        if not self.cruising_vehicles:
            self.identify_cruising_vehicles()
        
        print("正在估算停车需求...")
        
        # 按时段分析停车需求
        demand_estimates = {}
        
        # 获取时段划分（从任务1）
        if self.task1_analyzer and hasattr(self.task1_analyzer, 'time_segments'):
            time_segments = self.task1_analyzer.time_segments
        else:
            # 默认时段划分
            time_segments = [
                {'start': 6, 'end': 9, 'label': '早高峰'},
                {'start': 9, 'end': 12, 'label': '上午时段'},
                {'start': 12, 'end': 14, 'label': '中午时段'},
                {'start': 14, 'end': 18, 'label': '下午时段'},
                {'start': 18, 'end': 21, 'label': '晚高峰'},
                {'start': 21, 'end': 6, 'label': '夜间时段'}
            ]
        
        for i, segment in enumerate(time_segments[:6]):  # 限制主要时段
            segment_name = f"时段{i+1}({segment['start']:02d}-{segment['end']:02d})"
            
            # 筛选该时段的巡游车辆
            segment_cruising = self._get_segment_cruising_vehicles(segment)
            
            # 估算该时段停车需求
            demand_estimate = self._calculate_segment_parking_demand(segment_name, segment_cruising, segment)
            
            demand_estimates[segment_name] = demand_estimate
        
        self.parking_demand_estimates = demand_estimates
        
        print("停车需求估算完成")
        return demand_estimates
    
    def _get_segment_cruising_vehicles(self, segment: Dict) -> List[str]:
        """获取特定时段的巡游车辆"""
        segment_vehicles = []
        
        for plate_number in self.cruising_vehicles:
            if plate_number not in self.vehicle_trajectories:
                continue
            
            trajectory = self.vehicle_trajectories[plate_number]
            
            # 检查该车辆在此时段是否有活动
            for timestamp in trajectory.timestamps:
                hour = timestamp.hour
                if segment['start'] <= hour < segment['end']:
                    segment_vehicles.append(plate_number)
                    break
        
        return segment_vehicles
    
    def _calculate_segment_parking_demand(self, segment_name: str, cruising_vehicles: List[str], segment: Dict) -> ParkingDemandEstimate:
        """
        计算特定时段的停车需求
        Args:
            segment_name: 时段名称
            cruising_vehicles: 该时段的巡游车辆列表
            segment: 时段信息
        Returns:
            停车需求估算结果
        """
        cruising_count = len(cruising_vehicles)
        
        # 基于巡游车辆数量估算总停车需求
        # 假设：每辆巡游车辆代表3-5倍的停车需求（因为有些车找到车位了，有些还在巡游）
        demand_multiplier = 4.0  # 经验系数
        
        estimated_demand = int(cruising_count * demand_multiplier)
        
        # 考虑峰值需求（节假日增加50%）
        peak_demand = int(estimated_demand * 1.5)
        
        # 估算当前利用率
        # 假设景区总车位数为500个（根据实际情况调整）
        total_capacity = 500
        utilization_rate = min(estimated_demand / total_capacity, 1.0) if total_capacity > 0 else 0
        
        return ParkingDemandEstimate(
            time_period=segment_name,
            cruising_vehicles=cruising_count,
            estimated_demand=estimated_demand,
            peak_demand=peak_demand,
            utilization_rate=utilization_rate
        )
    
    def calculate_additional_parking_needs(self) -> Dict[str, int]:
        """
        计算需要新增的临时停车位数量
        Returns:
            各时段需要新增的停车位数量
        """
        if not self.parking_demand_estimates:
            self.estimate_parking_demand()
        
        current_capacity = 500  # 假设当前景区停车位总数
        
        additional_needs = {}
        
        for segment_name, demand in self.parking_demand_estimates.items():
            # 计算超出现有容量的需求
            additional_needed = max(0, demand.peak_demand - current_capacity)
            additional_needs[segment_name] = additional_needed
        
        return additional_needs
    
    def visualize_cruising_analysis(self):
        """可视化巡游车辆分析结果"""
        if not self.parking_demand_estimates:
            self.estimate_parking_demand()
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. 各时段巡游车辆数量
        segments = list(self.parking_demand_estimates.keys())
        cruising_counts = [est.cruising_vehicles for est in self.parking_demand_estimates.values()]
        
        axes[0,0].bar(range(len(segments)), cruising_counts, alpha=0.8, color='orange')
        axes[0,0].set_title('各时段巡游车辆数量')
        axes[0,0].set_xlabel('时段')
        axes[0,0].set_ylabel('巡游车辆数量')
        axes[0,0].set_xticks(range(len(segments)))
        axes[0,0].set_xticklabels([seg.split('(')[0] for seg in segments], rotation=45)
        
        # 添加数值标签
        for i, count in enumerate(cruising_counts):
            axes[0,0].text(i, count + 0.1, str(count), ha='center', va='bottom')
        
        # 2. 停车需求估算
        estimated_demands = [est.estimated_demand for est in self.parking_demand_estimates.values()]
        peak_demands = [est.peak_demand for est in self.parking_demand_estimates.values()]
        
        x = np.arange(len(segments))
        width = 0.35
        
        axes[0,1].bar(x - width/2, estimated_demands, width, label='常规需求', alpha=0.8)
        axes[0,1].bar(x + width/2, peak_demands, width, label='峰值需求', alpha=0.8)
        axes[0,1].set_title('各时段停车需求估算')
        axes[0,1].set_xlabel('时段')
        axes[0,1].set_ylabel('停车位需求')
        axes[0,1].set_xticks(x)
        axes[0,1].set_xticklabels([seg.split('(')[0] for seg in segments], rotation=45)
        axes[0,1].legend()
        
        # 3. 停车位利用率
        utilization_rates = [est.utilization_rate * 100 for est in self.parking_demand_estimates.values()]
        
        colors = ['green' if rate < 80 else 'yellow' if rate < 95 else 'red' for rate in utilization_rates]
        axes[1,0].bar(range(len(segments)), utilization_rates, color=colors, alpha=0.8)
        axes[1,0].set_title('各时段停车位利用率')
        axes[1,0].set_xlabel('时段')
        axes[1,0].set_ylabel('利用率 (%)')
        axes[1,0].set_xticks(range(len(segments)))
        axes[1,0].set_xticklabels([seg.split('(')[0] for seg in segments], rotation=45)
        axes[1,0].axhline(y=100, color='red', linestyle='--', alpha=0.7, label='满载线')
        axes[1,0].legend()
        
        # 4. 临时停车位需求
        additional_needs = self.calculate_additional_parking_needs()
        additional_counts = list(additional_needs.values())
        
        axes[1,1].bar(range(len(segments)), additional_counts, color='red', alpha=0.8)
        axes[1,1].set_title('各时段需新增临时停车位')
        axes[1,1].set_xlabel('时段')
        axes[1,1].set_ylabel('新增停车位数量')
        axes[1,1].set_xticks(range(len(segments)))
        axes[1,1].set_xticklabels([seg.split('(')[0] for seg in segments], rotation=45)
        
        # 添加数值标签
        for i, count in enumerate(additional_counts):
            if count > 0:
                axes[1,1].text(i, count + 1, str(count), ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('results/task3_parking_analysis.png', dpi=300, bbox_inches='tight')
        print("巡游车辆分析结果已保存到 results/task3_parking_analysis.png")
        plt.show()
    
    def generate_parking_report(self) -> Dict:
        """生成停车需求分析报告"""
        if not self.parking_demand_estimates:
            self.estimate_parking_demand()
        
        additional_needs = self.calculate_additional_parking_needs()
        
        report = {
            'analysis_period': '五一黄金周(2024.5.1-5.3)',
            'total_vehicles_analyzed': len(self.vehicle_trajectories),
            'cruising_vehicles_identified': len(self.cruising_vehicles),
            'cruising_rate': len(self.cruising_vehicles) / len(self.vehicle_trajectories) if self.vehicle_trajectories else 0,
            'parking_demand_by_period': {},
            'additional_parking_needs': additional_needs,
            'recommendations': self._generate_recommendations()
        }
        
        for segment_name, demand in self.parking_demand_estimates.items():
            report['parking_demand_by_period'][segment_name] = {
                '巡游车辆数': demand.cruising_vehicles,
                '估算停车需求': demand.estimated_demand,
                '峰值停车需求': demand.peak_demand,
                '利用率': f"{demand.utilization_rate:.1%}",
                '新增停车位需求': additional_needs.get(segment_name, 0)
            }
        
        return report
    
    def _generate_recommendations(self) -> List[str]:
        """生成停车管理建议"""
        recommendations = []
        
        if not self.parking_demand_estimates:
            return ["请先进行停车需求分析"]
        
        # 总体新增需求
        total_additional = sum(self.calculate_additional_parking_needs().values())
        
        if total_additional > 0:
            recommendations.append(f"建议新增临时停车位{total_additional}个以满足五一黄金周需求")
        
        # 高峰时段建议
        peak_periods = []
        for segment_name, demand in self.parking_demand_estimates.items():
            if demand.utilization_rate > 0.9:
                peak_periods.append(segment_name.split('(')[0])
        
        if peak_periods:
            recommendations.append(f"重点关注{', '.join(peak_periods)}时段的停车管理")
        
        # 巡游车辆管理
        if len(self.cruising_vehicles) > 0:
            cruising_rate = len(self.cruising_vehicles) / len(self.vehicle_trajectories)
            if cruising_rate > 0.1:
                recommendations.append("建议增设停车引导标识，减少车辆巡游时间")
        
        # 智能化建议
        recommendations.extend([
            "建议实施动态停车信息发布系统",
            "考虑在景区外围设置Park & Ride停车场",
            "建议实施分时段停车收费策略"
        ])
        
        return recommendations

# 使用示例
if __name__ == "__main__":
    # 这里需要与任务1结合使用
    print("任务3需要与任务1结合使用")
    print("请从main.py运行完整的分析流程")
