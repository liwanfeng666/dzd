
2. Milvus 支持哪些常见的过滤语法？

• 基础比较：==, !=, >, >=, <, <=（如 age > 20）
• 范围与集合：in, not in, and, or, not（如 city in ["Beijing", "Shanghai"]）
• 字符串模糊匹配：like（如 image_path like "/2026/05/%"）
• JSON / 数组过滤：原生支持 JSON 动态字段（如 meta["weather"] == "sunny"）和数组检索（ARRAY_CONTAINS）。

# Milvus安装：
# 1. 删除正在重启报错的开发版容器
docker rm -f milvus-standalone

# 2. 清空刚才失败生成的残留数据目录（避免脏数据冲突）
Remove-Item -Recurse -Force D:\milvus_data
mkdir -Force D:\milvus_data

# 3. 使用官方稳定版镜像重新启动
docker run -d --name milvus-standalone `
  -p 19530:19530 -p 9091:9091 `
  -v D:\milvus_data:/var/lib/milvus `
  -e ETCD_USE_EMBED=true `
  -e ETCD_DATA_DIR=/var/lib/milvus/etcd `
  -e COMMON_STORAGETYPE=local `
  milvusdb/milvus:v2.5.4 `
  milvus run standalone



1. 官方可视化控制台：Attu（最推荐）

Attu 是 Milvus 官方开源的图形化管理工具，功能最全（支持创建/删除 Collection、导入导出数据、可视化向量检索、查看系统状态等）。
在 Windows 的 PowerShell 中直接用 Docker 启动 Attu 即可（假设你的 Milvus 正在本机运行）：
powershell
docker run -d --name attu `
  -p 8000:3000 `
  -e MILVUS_URL=host.docker.internal:19530 `
  zilliz/attu:latest
Use code with caution.
• 访问地址：启动后在浏览器打开 http://localhost:8000
• 登录连接：页面上的 Milvus Address 会自动填入 host.docker.internal:19530（如果没开启账号密码认证，用户名和密码留空，直接点击 Connect 即可进入）。

2. Milvus 内置监控面板：WebUI

如果你使用的是 Milvus v2.5.0 及以上版本，程序内部已经自带了一个轻量级的 WebUI，无需额外启动容器就能查看组件健康状态、配置信息和慢查询：
• 访问地址：浏览器直接打开 http://localhost:9091/webui/
• 主要用途：侧重于运维监控和状态排查，不支持增删改查向量数据。
如果你想继续配置控制台，可以告诉我：
• 启动 Attu 后是否遇到 连接失败或无法访问 的情况
• 你是否需要为 Milvus 开启 账号密码（认证） 来保护控制台访问
我可以帮你进一步调整配置。

环境准备：
# 安装 GPU 版本（推荐）：建议安装支持 CUDA 12.6 的 PyTorch GPU 版本。
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

torchvision	图像处理需要
torchaudio	音频处理需要

不同 CUDA 版本对应的仓库
版本	仓库地址后缀	你的环境
CPU	/whl/cpu	支持
CUDA 11.8	/whl/cu118	支持
CUDA 12.1	/whl/cu121	支持
CUDA 12.4	/whl/cu124	支持
CUDA 12.6	/whl/cu126	推荐
CUDA 12.8	/whl/cu128	建议升级驱动
CUDA 13.0	/whl/cu130	需要升级驱动
# 验证 GPU 是否可用：
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.version.cuda); print(torch.cuda.get_device_name(0))"

# Python 可以使用 pip freeze 将当前环境中已安装的依赖包及版本导出到 requirements.txt
pip freeze > requirements.txt