#!/usr/bin/env python3
"""
Anomaly Transformer MCP Server
提供时序异常检测功能的 MCP 工具
"""

import asyncio
import json
import os
import sys
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model.AnomalyTransformer import AnomalyTransformer
from utils.metric_alerts import alarm_times, corroborated_score


def my_kl_loss(p, q):
    """计算KL散度损失"""
    res = p * (torch.log(p + 0.0001) - torch.log(q + 0.0001))
    return torch.mean(torch.sum(res, dim=-1), dim=1)


class AnomalyDetector:
    """异常检测器类，封装模型加载和推理逻辑"""

    def __init__(self):
        self.model = None
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.win_size = 100
        self.input_c = 38
        self.scaler = StandardScaler()
        self.threshold = None
        self.model_loaded = False

    def load_model(
        self,
        checkpoint_path: str,
        win_size: int = 100,
        input_c: int = 38,
        output_c: int = 38,
    ) -> dict:
        """
        加载预训练模型

        Args:
            checkpoint_path: 模型检查点路径
            win_size: 窗口大小
            input_c: 输入通道数
            output_c: 输出通道数

        Returns:
            加载状态信息
        """
        try:
            self.win_size = win_size
            self.input_c = input_c

            self.model = AnomalyTransformer(
                win_size=win_size, enc_in=input_c, c_out=output_c, e_layers=3
            )

            # 加载检查点
            if os.path.exists(checkpoint_path):
                state_dict = torch.load(checkpoint_path, map_location=self.device)
                self.model.load_state_dict(state_dict)
                self.model.to(self.device)
                self.model.eval()
                self.model_loaded = True
                return {
                    "success": True,
                    "message": f"模型加载成功: {checkpoint_path}",
                    "device": str(self.device),
                    "win_size": win_size,
                    "input_c": input_c,
                }
            else:
                return {"success": False, "error": f"检查点文件不存在: {checkpoint_path}"}

        except Exception as e:
            return {"success": False, "error": str(e)}

    def detect_anomaly(
        self, data: np.ndarray, threshold: float = None, anomaly_ratio: float = 4.0
    ) -> dict:
        """
        对输入数据进行异常检测

        Args:
            data: 输入时序数据，形状为 (samples, features) 或 (batch, win_size, features)
            threshold: 异常阈值，如果为None则使用anomaly_ratio计算
            anomaly_ratio: 异常比例百分比（用于计算阈值）

        Returns:
            检测结果字典
        """
        if not self.model_loaded:
            return {"success": False, "error": "模型未加载，请先调用 load_model"}

        try:
            # 数据预处理
            if len(data.shape) == 2:
                # 如果是 (samples, features)，需要划分窗口
                data = self._create_windows(data)

            # 标准化
            original_shape = data.shape
            data_flat = data.reshape(-1, data.shape[-1])
            self.scaler.fit(data_flat)
            data_normalized = self.scaler.transform(data_flat)
            data_normalized = data_normalized.reshape(original_shape)

            # 转为tensor
            input_tensor = torch.FloatTensor(data_normalized).to(self.device)

            # 推理
            with torch.no_grad():
                output, series, prior, _ = self.model(input_tensor)

            # 计算异常分数
            criterion = nn.MSELoss(reduction="none")
            temperature = 50

            loss = torch.mean(criterion(input_tensor, output), dim=-1)

            series_loss = 0.0
            prior_loss = 0.0
            for u in range(len(prior)):
                prior_normalized = prior[u] / torch.unsqueeze(
                    torch.sum(prior[u], dim=-1), dim=-1
                ).repeat(1, 1, 1, self.win_size)

                if u == 0:
                    series_loss = (
                        my_kl_loss(series[u], prior_normalized.detach()) * temperature
                    )
                    prior_loss = (
                        my_kl_loss(prior_normalized, series[u].detach()) * temperature
                    )
                else:
                    series_loss += (
                        my_kl_loss(series[u], prior_normalized.detach()) * temperature
                    )
                    prior_loss += (
                        my_kl_loss(prior_normalized, series[u].detach()) * temperature
                    )

            # 计算度量
            metric = torch.softmax((-series_loss - prior_loss), dim=-1)
            anomaly_scores = (metric * loss).detach().cpu().numpy()
            anomaly_scores = anomaly_scores.reshape(-1)

            # 计算阈值
            if threshold is None:
                threshold = np.percentile(anomaly_scores, 100 - anomaly_ratio)

            # 生成预测
            predictions = (anomaly_scores > threshold).astype(int)

            return {
                "success": True,
                "anomaly_scores": anomaly_scores.tolist(),
                "predictions": predictions.tolist(),
                "threshold": float(threshold),
                "anomaly_count": int(np.sum(predictions)),
                "total_points": len(predictions),
                "anomaly_ratio": float(np.mean(predictions) * 100),
            }

        except Exception as e:
            return {"success": False, "error": str(e)}

    def _create_windows(self, data: np.ndarray) -> np.ndarray:
        """将连续数据划分为窗口"""
        n_samples = data.shape[0]
        n_windows = (n_samples - self.win_size) // self.win_size + 1

        if n_windows <= 0:
            # 如果数据不足一个窗口，进行填充
            padded = np.zeros((self.win_size, data.shape[1]))
            padded[: min(n_samples, self.win_size)] = data[
                : min(n_samples, self.win_size)
            ]
            return padded.reshape(1, self.win_size, -1)

        windows = []
        for i in range(n_windows):
            start = i * self.win_size
            end = start + self.win_size
            windows.append(data[start:end])

        return np.array(windows)

    def get_model_info(self) -> dict:
        """获取模型信息"""
        if not self.model_loaded:
            return {
                "model_loaded": False,
                "message": "模型未加载",
            }

        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )

        return {
            "model_loaded": True,
            "device": str(self.device),
            "win_size": self.win_size,
            "input_channels": self.input_c,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "model_architecture": "AnomalyTransformer",
        }


# 创建全局检测器实例
detector = AnomalyDetector()

# 创建MCP服务器
server = Server("anomaly-transformer")


@server.list_tools()
async def list_tools() -> list[Tool]:
    """列出所有可用的工具"""
    return [
        Tool(
            name="load_model",
            description="加载 Anomaly Transformer 预训练模型。需要提供模型检查点路径和模型配置参数。",
            inputSchema={
                "type": "object",
                "properties": {
                    "checkpoint_path": {
                        "type": "string",
                        "description": "模型检查点文件路径 (.pth 文件)",
                    },
                    "win_size": {
                        "type": "integer",
                        "description": "滑动窗口大小，默认为 100",
                        "default": 100,
                    },
                    "input_c": {
                        "type": "integer",
                        "description": "输入特征通道数，默认为 38",
                        "default": 38,
                    },
                    "output_c": {
                        "type": "integer",
                        "description": "输出特征通道数，默认为 38",
                        "default": 38,
                    },
                },
                "required": ["checkpoint_path"],
            },
        ),
        Tool(
            name="detect_anomaly",
            description="使用 Anomaly Transformer 对时序数据进行异常检测。返回异常分数和预测结果。",
            inputSchema={
                "type": "object",
                "properties": {
                    "data": {
                        "type": "array",
                        "description": "输入时序数据，二维数组格式 [[feature1, feature2, ...], ...]",
                        "items": {
                            "type": "array",
                            "items": {"type": "number"},
                        },
                    },
                    "threshold": {
                        "type": "number",
                        "description": "异常判定阈值，如果不提供则自动计算",
                    },
                    "anomaly_ratio": {
                        "type": "number",
                        "description": "预期异常比例百分比，用于自动计算阈值，默认为 4.0",
                        "default": 4.0,
                    },
                },
                "required": ["data"],
            },
        ),
        Tool(
            name="detect_anomaly_from_file",
            description="从 CSV 或 NPY 文件读取数据并进行异常检测。",
            inputSchema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "数据文件路径 (.csv 或 .npy 格式)",
                    },
                    "threshold": {
                        "type": "number",
                        "description": "异常判定阈值，如果不提供则自动计算",
                    },
                    "anomaly_ratio": {
                        "type": "number",
                        "description": "预期异常比例百分比，默认为 4.0",
                        "default": 4.0,
                    },
                },
                "required": ["file_path"],
            },
        ),
        Tool(
            name="detect_metric_alarms",
            description="对齐指标异常分数和预测残差分数，融合后按连续确认与冷却间隔输出告警时间。",
            inputSchema={
                "type": "object",
                "properties": {
                    "times": {"type": "array", "items": {"type": "integer"},
                              "description": "递增的 Unix 秒时间戳"},
                    "metric_scores": {"type": "array", "items": {"type": "number"}},
                    "residual_scores": {"type": "array", "items": {"type": "number"}},
                    "threshold": {"type": "number"},
                    "baseline_buckets": {"type": "integer", "minimum": 0, "default": 0},
                    "confirmation_buckets": {"type": "integer", "minimum": 1, "default": 1},
                    "cooldown_seconds": {"type": "integer", "minimum": 0, "default": 300},
                    "residual_weight": {"type": "number", "minimum": 0, "maximum": 1, "default": .5},
                },
                "required": ["times", "metric_scores", "residual_scores", "threshold"],
            },
        ),
        Tool(
            name="get_model_info",
            description="获取当前加载的模型信息，包括参数数量、设备、窗口大小等。",
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
    """处理工具调用"""

    if name == "load_model":
        result = detector.load_model(
            checkpoint_path=arguments["checkpoint_path"],
            win_size=arguments.get("win_size", 100),
            input_c=arguments.get("input_c", 38),
            output_c=arguments.get("output_c", 38),
        )
        return [TextContent(type="text", text=json.dumps(result, ensure_ascii=False, indent=2))]

    elif name == "detect_anomaly":
        data = np.array(arguments["data"], dtype=np.float32)
        result = detector.detect_anomaly(
            data=data,
            threshold=arguments.get("threshold"),
            anomaly_ratio=arguments.get("anomaly_ratio", 4.0),
        )
        return [TextContent(type="text", text=json.dumps(result, ensure_ascii=False, indent=2))]

    elif name == "detect_anomaly_from_file":
        file_path = arguments["file_path"]
        
        try:
            # 根据文件扩展名读取数据
            if file_path.endswith(".csv"):
                import pandas as pd
                df = pd.read_csv(file_path)
                data = df.values.astype(np.float32)
            elif file_path.endswith(".npy"):
                data = np.load(file_path).astype(np.float32)
            else:
                return [TextContent(
                    type="text",
                    text=json.dumps({"success": False, "error": "不支持的文件格式，请使用 .csv 或 .npy"}, ensure_ascii=False)
                )]

            result = detector.detect_anomaly(
                data=data,
                threshold=arguments.get("threshold"),
                anomaly_ratio=arguments.get("anomaly_ratio", 4.0),
            )
            return [TextContent(type="text", text=json.dumps(result, ensure_ascii=False, indent=2))]

        except Exception as e:
            return [TextContent(
                type="text",
                text=json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)
            )]

    elif name == "detect_metric_alarms":
        try:
            scores = corroborated_score(
                arguments["metric_scores"], arguments["residual_scores"],
                weight=arguments.get("residual_weight", .5),
            )
            timestamps = alarm_times(
                arguments["times"], scores, start=arguments.get("baseline_buckets", 0),
                threshold=arguments["threshold"], cooldown_seconds=arguments.get("cooldown_seconds", 300),
                confirmation_buckets=arguments.get("confirmation_buckets", 1),
            )
            result = {"success": True, "alarm_timestamps": timestamps, "alarm_count": len(timestamps)}
        except (KeyError, TypeError, ValueError) as exc:
            result = {"success": False, "error": str(exc)}
        return [TextContent(type="text", text=json.dumps(result, ensure_ascii=False, indent=2))]

    elif name == "get_model_info":
        result = detector.get_model_info()
        return [TextContent(type="text", text=json.dumps(result, ensure_ascii=False, indent=2))]

    else:
        return [TextContent(
            type="text",
            text=json.dumps({"error": f"未知工具: {name}"}, ensure_ascii=False)
        )]


async def main():
    """运行 MCP 服务器"""
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


if __name__ == "__main__":
    asyncio.run(main())

