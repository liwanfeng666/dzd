import io
import os
import zipfile
from collections import defaultdict
from functools import lru_cache
from typing import Optional

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image, ImageDraw, ImageFont
from pymilvus import AnnSearchRequest, DataType, MilvusClient, WeightedRanker
from transformers import ChineseCLIPModel, ChineseCLIPProcessor
from ultralytics import YOLO
from pathlib import Path

app = FastAPI(title="Milvus 多模态目标检测与以图搜图服务")

# ================= 1. 初始化模型与 Milvus =================
client = MilvusClient(uri="http://localhost:19530")
# COLLECTION_NAME = "multimodal_object_search"
COLLECTION_NAME = "chinese_multimodal_search_v2"
# detector = YOLO("yolov8n.pt")
# clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
# clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")


# 固定相对于 app.py 的位置，不受启动目录影响
model_dir = Path(__file__).resolve().parent / "models"
model_dir.mkdir(parents=True, exist_ok=True)

detector = YOLO(str(model_dir / "yolov8n.pt"))

clip_cache = str(model_dir / "huggingface")
# 使用 Large 版本的 Chinese-CLIP，对颜色、衣着、动作等细粒度特征识别更准（输出维度 768）
MODEL_NAME = "OFA-Sys/chinese-clip-vit-large-patch14"
clip_model = ChineseCLIPModel.from_pretrained(
    MODEL_NAME,
    cache_dir=clip_cache,
)
clip_processor = ChineseCLIPProcessor.from_pretrained(
    MODEL_NAME,
    use_fast=False,
    cache_dir=clip_cache,
)

# ================= 2. 创建支持多向量字段的集合 =================
def init_collection():
    if client.has_collection(COLLECTION_NAME):
        return

    schema = client.create_schema(auto_id=True, enable_dynamic_field=True)
    schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True)
    schema.add_field(field_name="image_vector", datatype=DataType.FLOAT_VECTOR, dim=768)
    schema.add_field(field_name="text_vector", datatype=DataType.FLOAT_VECTOR, dim=768)
    schema.add_field(field_name="image_path", datatype=DataType.VARCHAR, max_length=512)
    schema.add_field(field_name="label", datatype=DataType.VARCHAR, max_length=128)

    index_params = client.prepare_index_params()
    index_params.add_index(field_name="image_vector", index_type="AUTOINDEX", metric_type="COSINE")
    index_params.add_index(field_name="text_vector", index_type="AUTOINDEX", metric_type="COSINE")

    client.create_collection(
        collection_name=COLLECTION_NAME,
        schema=schema,
        index_params=index_params
    )

init_collection()

# ================= 3. 中文特征提取函数 =================
def get_image_embedding(pil_img: Image.Image) -> list:
    inputs = clip_processor(images=pil_img, return_tensors="pt")
    with torch.no_grad():
        features = clip_model.get_image_features(**inputs).pooler_output
    features = features / features.norm(dim=-1, keepdim=True)
    return features.squeeze().tolist()

def get_text_embedding(text: str) -> list:
    inputs = clip_processor(text=[text], return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        features = clip_model.get_text_features(**inputs).pooler_output
    features = features / features.norm(dim=-1, keepdim=True)
    return features.squeeze().tolist()

# 辅助函数：支持在图片上绘制中文标签（解决 cv2.putText 中文乱码）
@lru_cache(maxsize=1)
def get_chinese_font():
    windows_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    candidates = [
        os.environ.get("CHINESE_FONT_PATH"),
        Path(__file__).resolve().parent / "fonts" / "NotoSansCJK-Regular.ttc",
        windows_fonts / "msyh.ttc",
        windows_fonts / "simhei.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    ]
    for font_path in candidates:
        if font_path and Path(font_path).is_file():
            try:
                return ImageFont.truetype(str(font_path), 22)
            except OSError:
                continue
    raise HTTPException(
        status_code=500,
        detail="未找到可用中文字体，请设置 CHINESE_FONT_PATH 为中文字体文件的完整路径。",
    )


def draw_chinese_boxes(cv2_img, hits):
    rgb_img = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb_img)
    draw = ImageDraw.Draw(pil_img)

    font = get_chinese_font()
    for item in hits:
        x1, y1, x2, y2 = item["bbox"]
        text = f"{item['display_label']} ({item['score']:.2f})"
        draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=3)
        draw.text((x1, max(y1 - 26, 5)), text, fill=(0, 255, 0), font=font)

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

# ================= 4. 接口一：图片入库（支持多目标拆分 + 双向量写入） =================
@app.post("/index")
async def index_image_api(
    file: UploadFile = File(...),
    description: str = Form(default="")  # 可选：整图或场景的补充文本描述
):
    os.makedirs("uploaded_scenes", exist_ok=True)
    save_path = os.path.join("uploaded_scenes", file.filename)

    content = await file.read()
    with open(save_path, "wb") as f:
        f.write(content)

    pil_img = Image.open(io.BytesIO(content)).convert("RGB")
    results = detector(save_path)[0]

    records = []
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        # 过滤掉面积过小的噪点框（宽高小于 30 像素的局部通常看不清衣着细节）
        if (x2 - x1) < 30 or (y2 - y1) < 30:
            continue

        label = results.names[int(box.cls[0])]
        # 裁剪目标区域提取图像向量
        cropped_img = pil_img.crop((x1, y1, x2, y2))
        img_vec = get_image_embedding(cropped_img)

        # 结合检测类别与补充描述生成文本向量
        text_prompt = f"{label} {description}".strip()
        txt_vec = get_text_embedding(text_prompt)

        records.append({
            "image_vector": img_vec,
            "text_vector": txt_vec,
            "image_path": save_path,
            "label": label,
            "bbox": [x1, y1, x2, y2]  # 存入动态字段
        })

    if not records:
        return JSONResponse({"status": "warning", "message": "未检测到有效尺寸的目标物体"})

    client.insert(collection_name=COLLECTION_NAME, data=records)
    return {"status": "success", "indexed_objects": len(records), "image_path": save_path}


# ================= 5. 接口二：多模态混合检索 + 全部达标图片打包下载 =================
# • 纯文字搜图的优势：在模式 3 中，即使入库图片时你没有填写任何 description，由于 CLIP 模型将图片和文字映射到了同一个向量空间，+
# 用文本向量 query_txt_vec 直接去搜 image_vector 字段，依然能精准框出画面里的对应物体
# （比如入库时图里有狗但没写备注，搜索 "a cute dog" 也能直接框出来）。
# • Swagger UI 测试注意：在 http://localhost:8000/docs 测试“仅文字搜索”时，
# 需要取消勾选 file 参数右侧的 Send empty value 复选框，避免浏览器发送空文件流。
@app.post("/search")
async def search_and_draw_api(
    file: Optional[UploadFile] = File(default=None),  # 改为可选
    query_text: Optional[str] = Form(default=None),   # 改为可选
    # 相似度阈值：跨模态(文搜图)余弦相似度通常在 0.25~0.38 之间；同模态(图搜图)通常在 0.70~0.90 之间
    score_threshold: Optional[float] = Form(default=None),
    image_weight: float = Form(default=0.7),
    text_weight: float = Form(default=0.3),
    top_k: int = Form(default=15)
):
    has_image = file is not None and file.filename != ""
    has_text = query_text is not None and query_text.strip() != ""

    # 校验：图片和文字至少需要提供一项
    if not has_image and not has_text:
        return JSONResponse(
            status_code=400,
            content={"message": "请至少提供查询图片 (file) 或查询文本 (query_text) 中的一项"}
        )

    # 自动根据检索模式设置合理的默认余弦相似度阈值
    if score_threshold is None:
        if has_image and not has_text:
            score_threshold = 0.75   # 纯图搜图：同模态向量相似度高
        elif has_text and not has_image:
            score_threshold = 0.28   # 纯文搜图：跨模态向量余弦相似度普遍在 0.28~0.38 之间
        else:
            score_threshold = 0.50   # 图文混合加权分数

    # 提取可用特征向量
    query_img_vec = get_image_embedding(Image.open(io.BytesIO(await file.read())).convert("RGB")) if has_image else None
    query_txt_vec = get_text_embedding(query_text.strip()) if has_text else None

    # 模式 1：图文同传 -> 混合检索
    if has_image and has_text:
        req_img = AnnSearchRequest(data=[query_img_vec],
                                   anns_field="image_vector",
                                   param={"metric_type": "COSINE"},
                                   limit=top_k)
        req_txt = AnnSearchRequest(data=[query_txt_vec],
                                   anns_field="image_vector",
                                   param={"metric_type": "COSINE"},
                                   limit=top_k)
        search_res = client.hybrid_search(
            collection_name=COLLECTION_NAME,
            reqs=[req_img, req_txt],
            ranker=WeightedRanker(image_weight, text_weight),
            limit=top_k,
            output_fields=["image_path", "bbox", "label"]
        )

    # 模式 2：仅传图片 -> 纯视觉相似度检索
    elif has_image:
        search_res = client.search(
            collection_name=COLLECTION_NAME,
            data=[query_img_vec],
            anns_field="image_vector",
            limit=top_k,
            output_fields=["image_path", "bbox", "label"]
        )

    # 模式 3：仅传文字 -> 直接用文本向量对比视觉特征 (image_vector)，精准捕捉颜色/衣着等细节
    else:
        search_res = client.search(
            collection_name=COLLECTION_NAME,
            data=[query_txt_vec],
            anns_field="image_vector",
            limit=top_k,
            output_fields=["image_path", "bbox", "label"]
        )

    # Milvus
    # 支持哪些常见的过滤语法？
    #
    # • 基础比较： ==, !=, >, >=, <, <= （如
    # age > 20）
    # • 范围与集合： in, not in, and, or, not（如
    # city in ["Beijing", "Shanghai"]）
    # • 字符串模糊匹配：like（如
    # image_path
    # like
    # "/2026/05/%"）
    # • JSON / 数组过滤：原生支持
    # JSON
    # 动态字段（如
    # meta["weather"] == "sunny"）和数组检索（ARRAY_CONTAINS）。
    # 模式 3：仅提供文字 -> 跨模态文搜图（同时匹配图像视觉特征与文本标签特征）
    # else:
    #     req_cross_modal = AnnSearchRequest(
    #         data=[query_txt_vec],
    #         anns_field="image_vector",  # CLIP 文本向量可直接检索图像向量空间
    #         param={"metric_type": "COSINE"},
    #         # 像写 SQL 一样写过滤条件：只搜 1 号或 2 号摄像头、特定时间段内、且包含“室外”标签的图片
    #         # filter='camera_id in ["cam_01", "cam_02"] and timestamp >= 1746000000 and ARRAY_CONTAINS(tags, "outdoor")',
    #         limit=top_k
    #     )
    # ================= 核心：执行相似度阈值过滤 =================
    grouped_hits = defaultdict(list)
    highest_score = 0.0

    if search_res and search_res[0]:
        for hit in search_res[0]:
            score = hit["distance"]
            if score > highest_score:
                highest_score = score
            # 严格过滤掉低于阈值的假阳性结果
            if score >= score_threshold:
                entity = hit["entity"]
                display_label = query_text.strip() if has_text else entity["label"]
                grouped_hits[entity["image_path"]].append({
                    "bbox": entity["bbox"],
                    "display_label": display_label,
                    "score": score
                })

    if not grouped_hits:
        return JSONResponse(
            status_code=404,
            content={
                "message": f"未找到符合条件的目标（当前最高相似度 {highest_score:.3f} 低于阈值 {score_threshold}）"
            }
        )

    # 每张达标图片输出一次，并绘制该图的全部命中框；支持中文文件路径。
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as results_zip:
        for index, (image_path, hits) in enumerate(grouped_hits.items(), start=1):
            try:
                with Image.open(image_path) as source:
                    img = cv2.cvtColor(np.array(source.convert("RGB")), cv2.COLOR_RGB2BGR)
            except (OSError, ValueError) as exc:
                raise HTTPException(status_code=500, detail=f"无法读取结果图片：{image_path}") from exc
            result_img = draw_chinese_boxes(img, hits)
            success, encoded_img = cv2.imencode(".jpg", result_img)
            if not success:
                raise HTTPException(status_code=500, detail=f"结果图片编码失败：{image_path}")
            results_zip.writestr(f"{index:03d}_{Path(image_path).stem}.jpg", encoded_img.tobytes())
    archive.seek(0)
    return StreamingResponse(
        archive,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="search_results.zip"'},
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
