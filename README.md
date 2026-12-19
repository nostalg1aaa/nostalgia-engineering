# Nostalgia’s Engineering

**控制与系统辨识 · 数学建模 · 手势交互**  
五个工程练习，涵盖动力学仿真、预测误差分析、逆问题、交通优化和交互设计。

| 项目 | 核心问题 | 验证结果 |
| --- | --- | --- |
| [单关节机械臂](arm/) · C99 | 负载比标称值重 50%，重力补偿还有用吗？ | 1.5 kg 仿真中，末秒平均绝对误差由 7.92° 降至 3.17° |
| [系统辨识与模型评估](sysid/) · Python | 三质量块系统上如何选择预测模型？ | 复核 96 个系统的历史误差，GRU 总体误差低于 Transformer，经验贝叶斯表现更好 |
| [交通网络分配](traffic/) · Python | 个人选最快路线能让全网最优吗？ | 双路线算例中，系统最优比用户均衡减少 6.25% 总通行时间 |
| [楼梯磨损反演](wear/) · Python | 能从磨损图推断人流方向和楼梯年龄吗？ | 280 组合成楼梯中，方向三分类正确 248 组。仅凭累计磨损无法唯一确定年龄 |
| [手势缩放与指向](gestures/) · JavaScript | 怎么避免短暂误识别触发连续缩放？ | 8 项模拟输入测试覆盖持续时间、反向切换、断帧和复位等行为 |

## 负载改变后，机械臂停在哪里？

目标角度在 0.5 秒时从 0° 跳到 30°。对比两种控制器时，比例增益、微分增益和电机力矩上限都保持不变。绿色曲线加入按 1 kg 计算的重力补偿。

![两种负载下的阶跃响应，1 kg 时补偿后到达 30 度，1.5 kg 时约为 26.8 度](arm/response.svg)

右图能看到补偿的局限。负载增加后，剩余的重力矩仍需比例项提供，机械臂最终停在目标角度下方。[看控制器代码](arm/main.c) · [看模型和四组指标](arm/README.md)

## 快速复现

以下命令从仓库根目录执行。各项目可分别运行。Python 示例使用已激活的虚拟环境。

| 环境 | 命令 |
| --- | --- |
| GCC、Python 3 | `python arm/verify.py` |
| Python 3.11–3.14 | 先运行 `python -m pip install -r wear/requirements.txt`，再运行 `python wear/benchmark.py` |
| NumPy | `python sysid/compare.py` 复核存档误差，`python sysid/test_compare.py` 检查配对统计 |
| NumPy、SciPy（同楼梯项目） | `python traffic/demo.py` 和 `python traffic/test_traffic.py` |
| Node.js 20+ | `node --test gestures/test.mjs` |
| 浏览器、Python 3 | `python -m http.server 8000 --bind 127.0.0.1 --directory gestures`，打开 [本地演示](http://127.0.0.1:8000/) |

## 关于这些项目

这是个人学习和建模练习的整理版。开发、测试和文档整理使用了 AI 辅助。机械臂、楼梯和交通项目可以重新运行仿真或求解。系统辨识项目提供历史预测误差的统计复核。手势项目使用合成关键点演示。结果限于各目录说明的实验条件。
