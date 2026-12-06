# 检索流程：中文描述 → Chinese-CLIP 文本向量 → Milvus 候选图片
#          → Grounding DINO 根据英文提示定位目标 → 保存画框图片。
# 运行前需启动 Milvus，并使用 ingest_milvus.py 完成图片及向量入库。
import time
import cv2
import numpy as np
import torch
from PIL import Image
from pymilvus import MilvusClient
from transformers import (
    ChineseCLIPProcessor, ChineseCLIPModel,
    AutoProcessor, AutoModelForZeroShotObjectDetection
)

# 有可用 NVIDIA GPU 时使用 CUDA，否则将模型和输入放到 CPU。
device = "cuda" if torch.cuda.is_available() else "cpu"

# --- 1. 模块加载时初始化；同一进程内多次搜索复用模型 ---
# Chinese-CLIP 负责整图语义检索，必须与入库时使用同一模型。
# from_pretrained 首次加载时下载模型，之后复用本地缓存。
clip_id = "OFA-Sys/chinese-clip-vit-base-patch16"
clip_processor = ChineseCLIPProcessor.from_pretrained(clip_id)
# to(device) 指定计算设备；eval() 将模型切换为推理模式。
clip_model = ChineseCLIPModel.from_pretrained(clip_id).to(device).eval()

# Grounding DINO 负责在候选图片中定位英文提示所描述的目标。
dino_id = "IDEA-Research/grounding-dino-tiny"
dino_processor = AutoProcessor.from_pretrained(dino_id)
dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(dino_id).to(device).eval()

# 此处连接已有数据库，不创建集合；集合名称需与入库脚本一致。
milvus_client = MilvusClient(uri="http://localhost:19530")
COLLECTION_NAME = "photo_gallery"


# 参数说明：
# cn_query：中文检索描述，用于寻找语义相关的整张图片。
# en_box_prompt：英文检测提示，用于框选图片中的目标，如 "woman."。
# top_k：最多召回的候选图片数；检测后实际返回数量可能更少。
# min_clip_score：Milvus 余弦相似度的下界，不是目标检测置信度。
# filter_expr：Milvus 属性过滤表达式；空字符串表示不额外过滤属性。
# 返回值：检测到目标的图片列表，包含原图路径、输出路径、框数量及坐标。
def search_and_box_milvus(
        cn_query: str,
        en_box_prompt: str,
        top_k: int = 10,
        min_clip_score: float = 0.25,
        filter_expr: str = ""
):
    # 统计本次调用耗时，不包含模块顶部的模型初始化时间。
    t0 = time.time()

    # Step 1：中文搜索词转为向量；实际耗时取决于设备和输入。
    # 将单条文本组成批次，返回 PyTorch 张量并移到模型所在设备。
    text_inputs = clip_processor(text=[cn_query], return_tensors="pt").to(device)
    # no_grad() 关闭梯度计算；仅在使用 CUDA 时启用自动混合精度。
    with torch.no_grad(), torch.amp.autocast(device_type=device, enabled=device == "cuda"):
        # Transformers 4.57.6 的 get_text_features() 误用了为 None 的 pooler_output。
        # 与 ChineseCLIPModel.forward 一致，取首个 [CLS] token 后使用已训练的投影层。
        text_outputs = clip_model.text_model(**text_inputs, return_dict=True)
        text_feat = clip_model.text_projection(text_outputs.last_hidden_state[:, 0, :])
        # 沿特征维度做 L2 归一化，与入库脚本中的图像向量处理保持一致。
        text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
        # 转回 CPU，取批次中第一条向量，再转为 Milvus 接受的 Python 列表。
        query_vec = text_feat.cpu().numpy()[0].tolist()

    # Step 2：从 Milvus 召回符合属性条件和相似度要求的图片。
    search_params = {
        "metric_type": "COSINE",
        "params": {"radius": min_clip_score}  # COSINE 范围检索的相似度下界
    }

    search_res = milvus_client.search(
        collection_name=COLLECTION_NAME,
        data=[query_vec],  # 外层列表表示本次只有一条查询向量
        limit=top_k,
        filter=filter_expr,  # 如 camera_id == "cam_01"，语法以 Milvus 表达式为准
        search_params=search_params,
        output_fields=["image_path"]  # 随命中结果取回原图路径，用于后续读取
    )[0]  # search 按查询向量分组返回；[0] 取本次唯一查询的结果

    # 路径来自入库记录，必须能从当前进程访问；相对路径依赖当前工作目录。
    candidate_paths = [hit["entity"]["image_path"] for hit in search_res]
    if not candidate_paths:
        print("未找到满足相似度及格线的图片")
        return []

    # Step 3：对候选图片批量执行目标检测；候选数量越多，内存/显存需求越大。
    pil_images = [Image.open(p).convert("RGB") for p in candidate_paths]
    dino_inputs = dino_processor(
        images=pil_images,
        text=[en_box_prompt] * len(pil_images),  # 每张图片使用相同的检测提示
        return_tensors="pt",
        padding=True  # 将输入补齐到适合批次处理的尺寸/长度
    ).to(device)

    with torch.no_grad(), torch.amp.autocast(device_type=device, enabled=device == "cuda"):
        dino_outputs = dino_model(**dino_inputs)

    # 将模型输出转换为检测框，并按检测分数和文本匹配分数筛选。
    # 阈值影响保留的框和文本标签，不能保证颜色等属性一定识别正确。
    results = dino_processor.post_process_grounded_object_detection(
        dino_outputs,
        dino_inputs.input_ids,
        threshold=0.35,  # 当前 Transformers 接口使用 threshold 表示检测框分数阈值
        text_threshold=0.35,  # 用于筛选与检测结果匹配的文本 token
        target_sizes=[img.size[::-1] for img in pil_images]  # PIL 的 (宽, 高) 转为 (高, 宽)
    )

    # Step 4：仅保存检测到目标的图片；语义检索命中不代表一定能检测出目标。
    final_hits = []
    # 三组数据按同一候选顺序对应；idx 是候选序号，输出文件编号可能不连续。
    for idx, (path, hit, res) in enumerate(zip(candidate_paths, search_res, results)):
        # 框已映射到原图像素坐标，每个框为 [x1, y1, x2, y2]。
        boxes = res["boxes"].cpu().numpy()
        scores = res["scores"].cpu().numpy()

        if len(boxes) > 0:
            # 复用检测时已成功读取的 RGB 图片，避免再次读取及 Windows 中文路径问题。
            # 转为 OpenCV 绘图需要的 BGR 数组，保证绘制坐标与检测输入一致。
            img_cv = cv2.cvtColor(np.array(pil_images[idx]), cv2.COLOR_RGB2BGR)
            for box, score in zip(boxes, scores):
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(img_cv, (x1, y1), (x2, y2), (0, 0, 255), 3)  # 红框，线宽 3
                # 标签显示英文提示和检测分数；[:-1] 假定提示以句号结尾，去掉末尾字符。
                cv2.putText(img_cv, f"{en_box_prompt[:-1]}: {score:.2f}", (x1, max(y1 - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

            # 保存到当前工作目录；相同查询和序号再次运行时会覆盖同名文件。
            out_file = f"milvus_hit_{cn_query}_{idx}.jpg"
            # Pillow 支持中文文件名；保存失败会抛出异常，不会把失败结果加入 final_hits。
            Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)).save(
                out_file, format="JPEG", quality=95
            )
            final_hits.append({
                "source": path,  # 原始图片路径
                "saved": out_file,  # 绘制检测框后的图片路径
                "box_count": len(boxes),  # 当前图片保留的检测框数量
                "boxes": boxes.tolist()  # 转为普通列表，便于后续序列化
            })

    total_ms = (time.time() - t0) * 1000
    print(f"🚀 搜索词【{cn_query}】完成 | 命中 {len(final_hits)} 张图 | 总耗时: {total_ms:.1f} ms")
    return final_hits


# 直接运行本文件时执行下面的两次示例搜索；被其他模块导入时不执行示例。
if __name__ == "__main__":
    # 场景 A：检索“女人”，再尝试检测所有女人，不限定服装颜色。
    # 实际框数由图片内容、模型输出和阈值决定；仅搜索 cam_01 的入库图片。
    search_and_box_milvus(
        cn_query="女人",
        en_box_prompt="woman.",
        top_k=10,
        filter_expr='camera_id == "cam_01"'
    )

    # 场景 B：检索并尝试定位穿黑衣服的女人；颜色约束由模型理解，可能出现误检。
    search_and_box_milvus(
        cn_query="穿黑衣服的女人",
        en_box_prompt="a woman in black clothes.",
        top_k=10,
        filter_expr='camera_id == "cam_01"'
    )
