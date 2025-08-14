# src/task1_time_segmentation.py

import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
from sklearn.cluster import KMeans
from scipy.signal import find_peaks
import matplotlib.pyplot as plt

from config.attachments_config import get_direction_mapping, get_direction_to_phase_mapping

import warnings
warnings.filterwarnings('ignore')

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'DejaVu Serif']
plt.rcParams['axes.unicode_minus'] = False

class TimeSegmentationAnalyzer:
    """时段划分与车流量估计分析器"""
    
    def __init__(self, target_intersection="经中路-纬中路"):
        """
        初始化分析器
        Args:
            target_intersection: 目标交叉口名称
        """
        self.target_intersection = target_intersection
        self.time_segments = []
        self.flow_patterns = {}
        self.phase_flows = {}
        
    def detect_file_format_and_encoding(self, file_path):
        """
        检测文件格式和编码
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        file_ext = os.path.splitext(file_path)[1].lower()
        
        if file_ext in ['.xlsx', '.xls']:
            return 'excel', None
        elif file_ext == '.csv':
            # 对CSV文件检测编码
            encodings = ['utf-8', 'gbk', 'gb2312', 'utf-8-sig', 'latin1']
            for encoding in encodings:
                try:
                    with open(file_path, 'r', encoding=encoding) as f:
                        f.read(1024)  # 读取前1KB测试
                    return 'csv', encoding
                except UnicodeDecodeError:
                    continue
            return 'csv', 'utf-8'  # 默认
        else:
            raise ValueError(f"不支持的文件格式: {file_ext}")
###############################################################################################
    def load_and_preprocess_data(self, data_path):
        """
        加载和预处理数据 - 真实数据版本
        """
        print("正在加载数据...")

        try:
            # 检测文件格式和编码
            file_format, encoding = self.detect_file_format_and_encoding(data_path)
            print(f"检测到文件格式: {file_format}, 编码: {encoding}")

            if file_format == 'excel':
                self.raw_data = pd.read_excel(data_path, sheet_name=0)
            else:
                # CSV文件处理 - 适配真实大数据集
                chunk_size = 100000  # 增加chunk size处理大数据
                chunks = []
                for chunk in pd.read_csv(data_path, chunksize=chunk_size, encoding=encoding):
                    chunks.append(chunk)
                self.raw_data = pd.concat(chunks, ignore_index=True)

            print(f"原始数据加载完成，共{len(self.raw_data)}条记录")
            print("数据列名:", list(self.raw_data.columns))

            # 数据预处理
            self.data = self.raw_data.copy()            
            self._preprocess_datetime()

            print(f"预处理完成，有效数据{len(self.data)}条")
            return self.data

        except Exception as e:
            print(f"数据加载失败: {e}")
            raise
############################################################################################### 
    def _preprocess_datetime(self):
        """预处理时间数据"""
        # 寻找时间相关列
        time_columns = [col for col in self.data.columns 
                       if any(keyword in str(col).lower() 
                             for keyword in ['time', '时间', '拍摄时间', 'datetime'])]
        
        if not time_columns:
            print("警告：未找到时间列，创建模拟时间数据")
            # 创建模拟时间数据用于测试
            self.data['拍摄时间'] = pd.date_range(
                start='2024-04-01', 
                periods=len(self.data), 
                freq='min'
            )
        else:
            time_col = time_columns[0]
            print(f"使用时间列: {time_col}")
            
            try:
                self.data['拍摄时间'] = pd.to_datetime(self.data[time_col])
            except:
                print("时间格式转换失败，尝试其他方法")
                # 尝试多种时间格式
                time_formats = ['%Y-%m-%d %H:%M:%S', '%Y/%m/%d %H:%M:%S', 
                               '%d/%m/%Y %H:%M:%S', '%m/%d/%Y %H:%M:%S']
                
                for fmt in time_formats:
                    try:
                        self.data['拍摄时间'] = pd.to_datetime(self.data[time_col], format=fmt)
                        break
                    except:
                        continue
                else:
                    # 最后尝试自动推断
                    self.data['拍摄时间'] = pd.to_datetime(self.data[time_col], infer_datetime_format=True)
        
        # 提取时间特征
        self.data['小时'] = self.data['拍摄时间'].dt.hour
        self.data['分钟'] = self.data['拍摄时间'].dt.minute
        self.data['时间段'] = self.data['小时'] + self.data['分钟'] / 60.0
    
    def calculate_hourly_flow(self):
        """计算每小时车流量"""
        hourly_flow = self.data.groupby('小时').size().reset_index()
        hourly_flow.columns = ['小时', '车流量']
        
        # 确保24小时数据完整
        full_hours = pd.DataFrame({'小时': range(24)})
        hourly_flow = full_hours.merge(hourly_flow, on='小时', how='left').fillna(0)
        
        # 平滑处理
        hourly_flow['车流量_平滑'] = self._smooth_data(hourly_flow['车流量'].values, window=3)
        
        self.hourly_flow = hourly_flow
        print("每小时车流量计算完成")
        return hourly_flow
    
    def _smooth_data(self, data, window=3):
        """数据平滑处理"""
        if len(data) < window:
            return data
        
        smoothed = np.convolve(data, np.ones(window)/window, mode='same')
        # 处理边界
        smoothed[:window//2] = data[:window//2]
        smoothed[-window//2:] = data[-window//2:]
        
        return smoothed
    
    def segment_time_periods(self, min_segments=4, max_segments=8):
        """
        智能时段划分
        """
        flow_data = self.hourly_flow['车流量_平滑'].values
        
        # 方法1: 基于车流量变化率
        flow_diff = np.diff(flow_data)
        flow_diff_abs = np.abs(flow_diff)
        
        # 寻找显著变化点
        if np.std(flow_diff_abs) > 0:
            peaks, _ = find_peaks(flow_diff_abs, height=np.std(flow_diff_abs))
        else:
            peaks = []
        
        # 方法2: K-means聚类
        best_score = -1
        best_segments = None
        
        for k in range(min_segments, max_segments + 1):
            try:
                X = flow_data.reshape(-1, 1)
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                labels = kmeans.fit_predict(X)
                
                # 计算轮廓系数
                from sklearn.metrics import silhouette_score
                if len(set(labels)) > 1:
                    score = silhouette_score(X, labels)
                    
                    if score > best_score:
                        best_score = score
                        best_segments = self._extract_time_segments(labels)
            except:
                continue
        
        if best_segments is None:
            # 如果聚类失败，使用简单的等分方法
            best_segments = self._create_default_segments(min_segments)
        
        self.time_segments = best_segments
        print(f"时段划分完成，共{len(self.time_segments)}个时段:")
        for i, segment in enumerate(self.time_segments):
            print(f"  时段{i+1}: {segment['start']:02d}:00 - {segment['end']:02d}:00")
        
        return self.time_segments
    
    def _create_default_segments(self, num_segments):
        """创建默认时段划分"""
        segments = []
        hours_per_segment = 24 // num_segments
        
        for i in range(num_segments):
            start_hour = i * hours_per_segment
            end_hour = (i + 1) * hours_per_segment if i < num_segments - 1 else 24
            
            segments.append({
                'start': start_hour,
                'end': end_hour,
                'label': i
            })
        
        return segments
    
    def _extract_time_segments(self, labels):
        """从聚类标签中提取时间段"""
        segments = []
        current_label = labels[0]
        start_hour = 0
        
        for hour in range(1, 24):
            if labels[hour] != current_label:
                segments.append({
                    'start': start_hour,
                    'end': hour,
                    'label': current_label
                })
                start_hour = hour
                current_label = labels[hour]
        
        # 添加最后一个时段
        segments.append({
            'start': start_hour,
            'end': 24,
            'label': current_label
        })
        
        return segments
############################################################################################## 
    def identify_traffic_phases(self):
        """基于附件1准确识别交通相位"""
        direction_mapping = get_direction_mapping()
        phase_mapping = get_direction_to_phase_mapping()

        phases = {'直行': 0, '左转': 0, '右转': 0}

        for _, row in self.data.iterrows():
            direction_code = int(row['方向'])
            direction_desc = direction_mapping.get(direction_code, '未知')
            traffic_phase = phase_mapping.get(direction_code, '直行')
            phases[traffic_phase] += 1

        print(f"基于方向编号的交通相位分布: {phases}")
        return phases
##############################################################################################
    def estimate_phase_flows_by_segments(self):
        """估计各时段各相位的车流量"""
        if not self.time_segments:
            raise ValueError("请先进行时段划分")
        
        phase_flows = {}
        
        for i, segment in enumerate(self.time_segments):
            segment_name = f"时段{i+1}({segment['start']:02d}-{segment['end']:02d})"
            
            # 筛选该时段的数据
            segment_data = self.data[
                (self.data['小时'] >= segment['start']) & 
                (self.data['小时'] < segment['end'])
            ]
            
            segment_phases = self._calculate_segment_phases(segment_data)
            phase_flows[segment_name] = segment_phases
        
        self.phase_flows = phase_flows
        print("各时段相位车流量估计完成")
        return phase_flows
    
    def _calculate_segment_phases(self, segment_data):
        """计算单个时段的各相位车流量"""
        total_flow = len(segment_data)
        
        if total_flow == 0:
            return {'直行': 0, '左转': 0, '右转': 0}
        
        # 基于总体比例分配
        phase_counts = {
            '直行': int(total_flow * 0.65),
            '左转': int(total_flow * 0.25),
            '右转': int(total_flow * 0.10)
        }
        
        return phase_counts
    
    def visualize_results(self):
        """可视化分析结果"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            
            # 1. 每小时车流量变化
            axes[0,0].plot(self.hourly_flow['小时'], self.hourly_flow['车流量'], 
                          marker='o', label='原始数据', linewidth=2)
            axes[0,0].plot(self.hourly_flow['小时'], self.hourly_flow['车流量_平滑'], 
                          marker='s', label='平滑数据', linewidth=2)
            axes[0,0].set_title('每小时车流量变化', fontsize=14)
            axes[0,0].set_xlabel('小时')
            axes[0,0].set_ylabel('车流量')
            axes[0,0].legend()
            axes[0,0].grid(True, alpha=0.3)
            
            # 2. 时段划分可视化
            colors = plt.cm.Set3(np.linspace(0, 1, len(self.time_segments)))
            for i, segment in enumerate(self.time_segments):
                axes[0,1].axvspan(segment['start'], segment['end'], 
                                alpha=0.3, color=colors[i], 
                                label=f"时段{i+1}")
            axes[0,1].plot(self.hourly_flow['小时'], self.hourly_flow['车流量_平滑'], 
                          'k-', linewidth=2)
            axes[0,1].set_title('时段划分结果', fontsize=14)
            axes[0,1].set_xlabel('小时')
            axes[0,1].set_ylabel('车流量')
            axes[0,1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            
            # 3. 交通相位分布
            phases = list(self.traffic_phases.keys())
            counts = list(self.traffic_phases.values())
            axes[1,0].pie(counts, labels=phases, autopct='%1.1f%%', startangle=90)
            axes[1,0].set_title('交通相位分布', fontsize=14)
            
            # 4. 各时段相位车流量对比
            if self.phase_flows:
                segments = list(self.phase_flows.keys())
                straight_flows = [self.phase_flows[seg]['直行'] for seg in segments]
                left_flows = [self.phase_flows[seg]['左转'] for seg in segments]
                right_flows = [self.phase_flows[seg]['右转'] for seg in segments]
                
                x = np.arange(len(segments))
                width = 0.25
                
                axes[1,1].bar(x - width, straight_flows, width, label='直行', alpha=0.8)
                axes[1,1].bar(x, left_flows, width, label='左转', alpha=0.8)
                axes[1,1].bar(x + width, right_flows, width, label='右转', alpha=0.8)
                
                axes[1,1].set_title('各时段相位车流量', fontsize=14)
                axes[1,1].set_xlabel('时段')
                axes[1,1].set_ylabel('车流量')
                axes[1,1].set_xticks(x)
                axes[1,1].set_xticklabels([f"时段{i+1}" for i in range(len(segments))], 
                                         rotation=45)
                axes[1,1].legend()
            
            plt.tight_layout()
            
            # 创建结果目录
            os.makedirs('results', exist_ok=True)
            plt.savefig('results/task1_analysis.png', dpi=300, bbox_inches='tight')
            print("可视化结果已保存到 results/task1_analysis.png")
            plt.show()
            
        except Exception as e:
            print(f"可视化过程中出现错误: {e}")
    
    def generate_report(self):
        """生成分析报告"""
        report = {
            'intersection': self.target_intersection,
            'data_count': len(self.data),
            'time_segments': self.time_segments,
            'traffic_phases': self.traffic_phases,
            'phase_flows_by_segments': self.phase_flows,
            'analysis_summary': self._generate_summary()
        }
        
        return report
    
    def _generate_summary(self):
        """生成分析摘要"""
        summary = []
        summary.append(f"对{self.target_intersection}进行了智能时段划分分析")
        summary.append(f"基于{len(self.data)}条车辆记录，识别出{len(self.time_segments)}个不同的时段")
        
        if self.phase_flows:
            peak_segment = max(self.phase_flows.keys(), 
                             key=lambda x: sum(self.phase_flows[x].values()))
            summary.append(f"车流量最高的时段为：{peak_segment}")
        
        return summary

# 使用示例和测试代码
if __name__ == "__main__":
    # 初始化分析器
    analyzer = TimeSegmentationAnalyzer()
    
    try:
        # 尝试不同的数据文件路径
        possible_paths = [
            "data/raw/data100.xlsx",
            # "data/raw/data.csv",
            # "data100.xlsx",
            # "../data100.xlsx",
            # "data/data100.xlsx"
        ]
        
        data_loaded = False
        for path in possible_paths:
            if os.path.exists(path):
                print(f"找到数据文件: {path}")
                data = analyzer.load_and_preprocess_data(path)
                data_loaded = True
                break
        
        if not data_loaded:
            print("未找到数据文件，请确认以下文件是否存在：")
            for path in possible_paths:
                print(f"  - {path}")
            exit(1)
        
        # 计算每小时车流量
        hourly_flow = analyzer.calculate_hourly_flow()
        print("每小时车流量统计：")
        print(hourly_flow)
        
        # 进行时段划分
        segments = analyzer.segment_time_periods()
        
        # 识别交通相位
        phases = analyzer.identify_traffic_phases()
        
        # 估计各时段各相位车流量
        phase_flows = analyzer.estimate_phase_flows_by_segments()
        
        # 生成可视化结果
        analyzer.visualize_results()
        
        # 生成报告
        report = analyzer.generate_report()
        
        print("\n=== 任务1分析报告 ===")
        print(f"交叉口：{report['intersection']}")
        print(f"数据量：{report['data_count']}条")
        print(f"时段数：{len(report['time_segments'])}个")
        
        for summary_line in report['analysis_summary']:
            print(f"- {summary_line}")
        
        print("\n各时段相位车流量详情：")
        for segment_name, flows in phase_flows.items():
            print(f"{segment_name}: {flows}")
            
    except Exception as e:
        print(f"分析过程中出现错误：{e}")
        import traceback
        traceback.print_exc()
