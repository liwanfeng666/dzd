import io
import os
from collections import defaultdict
from typing import Optional

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image
from pymilvus import AnnSearchRequest, DataType, MilvusClient, WeightedRanker
from transformers import CLIPModel, CLIPProcessor
from ultralytics import YOLO
from pathlib import Path

app = FastAPI(title="Milvus 多模态目标检测与以图搜图服务")

# ================= 1. 初始化模型与 Milvus =================
client = MilvusClient(uri="http://localhost:19530")
COLLECTION_NAME = "multimodal_object_search"

# detector = YOLO("yolov8n.pt")
# clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
# clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")


# 固定相对于 app.py 的位置，不受启动目录影响
model_dir = Path(__file__).resolve().parent / "models"
model_dir.mkdir(parents=True, exist_ok=True)

detector = YOLO(str(model_dir / "yolov8n.pt"))

clip_cache = str(model_dir / "huggingface")
clip_model = CLIPModel.from_pretrained(
    "openai/clip-vit-base-patch32",
    cache_dir=clip_cache,
)
clip_processor = CLIPProcessor.from_pretrained(
    "openai/clip-vit-base-patch32",
use_fast=False,
    cache_dir=clip_cache,
)

# ================= 2. 创建支持多向量字段的集合 =================
def init_collection():
    if client.has_collection(COLLECTION_NAME):
        return

    schema = client.create_schema(auto_id=True, enable_dynamic_field=True)
    schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True)
    schema.add_field(field_name="image_vector", datatype=DataType.FLOAT_VECTOR, dim=512)
    schema.add_field(field_name="text_vector", datatype=DataType.FLOAT_VECTOR, dim=512)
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


# ================= 3. 特征提取辅助函数 =================
def get_image_embedding(pil_img: Image.Image) -> list:
    inputs = clip_processor(images=pil_img, return_tensors="pt")
    with torch.no_grad():
        features = clip_model.get_image_features(**inputs)
    features = features / features.norm(dim=-1, keepdim=True)
    return features.squeeze().tolist()


def get_text_embedding(text: str) -> list:
    inputs = clip_processor(text=[text], return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        features = clip_model.get_text_features(**inputs)
    features = features / features.norm(dim=-1, keepdim=True)
    return features.squeeze().tolist()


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
        label = results.names[int(box.cls[0])]
        print(label)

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
        return JSONResponse({"status": "warning", "message": "未检测到任何目标物体"})

    client.insert(collection_name=COLLECTION_NAME, data=records)
    return {"status": "success", "indexed_objects": len(records), "image_path": save_path}


# ================= 5. 接口二：多模态混合检索 + 同图多框绘制并返回图片流 =================
# • 纯文字搜图的优势：在模式 3 中，即使入库图片时你没有填写任何 description，由于 CLIP 模型将图片和文字映射到了同一个向量空间，+
# 用文本向量 query_txt_vec 直接去搜 image_vector 字段，依然能精准框出画面里的对应物体
# （比如入库时图里有狗但没写备注，搜索 "a cute dog" 也能直接框出来）。
# • Swagger UI 测试注意：在 http://localhost:8000/docs 测试“仅文字搜索”时，
# 需要取消勾选 file 参数右侧的 Send empty value 复选框，避免浏览器发送空文件流。
# 你希望下一步进一步完善哪一部分？
# • 相似度阈值过滤：避免搜不到时强行框出不相关的物体
# • 原生中文模型替换：适配 Chinese-CLIP 以直接支持中文关键词搜索
# • 返回结构改造：除了
@app.post("/search")
async def search_and_draw_api(
    file: Optional[UploadFile] = File(default=None),  # 改为可选
    query_text: Optional[str] = Form(default=None),   # 改为可选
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

    # 提取可用特征向量
    query_img_vec = None
    query_txt_vec = None

    if has_image:
        content = await file.read()
        query_pil = Image.open(io.BytesIO(content)).convert("RGB")
        query_img_vec = get_image_embedding(query_pil)

    if has_text:
        query_txt_vec = get_text_embedding(query_text.strip())

    # ================= 路由分发：三种检索模式 =================
    # 模式 1：仅传文字 → 执行跨模态文搜图（利用 CLIP 图文对齐特性，用文本向量直接去匹配 image_vector 和 text_vector）
    if has_image and has_text:
        req_img = AnnSearchRequest(
            data=[query_img_vec],
            anns_field="image_vector",
            param={"metric_type": "COSINE"},
            limit=top_k
        )
        req_txt = AnnSearchRequest(
            data=[query_txt_vec],
            anns_field="text_vector",
            param={"metric_type": "COSINE"},
            limit=top_k
        )
        search_res = client.hybrid_search(
            collection_name=COLLECTION_NAME,
            reqs=[req_img, req_txt],
            ranker=WeightedRanker(image_weight, text_weight),
            limit=top_k,
            output_fields=["image_path", "bbox", "label"]
        )

    # 模式2. 仅传图片 → 执行纯以图搜图（用图像向量匹配 image_vector）。
    elif has_image:
        search_res = client.search(
            collection_name=COLLECTION_NAME,
            data=[query_img_vec],
            anns_field="image_vector",
            limit=top_k,
            output_fields=["image_path", "bbox", "label"]
        )
    elif has_text:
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
    else:
        req_cross_modal = AnnSearchRequest(
            data=[query_txt_vec],
            anns_field="image_vector",  # CLIP 文本向量可直接检索图像向量空间
            param={"metric_type": "COSINE"},
            # 像写 SQL 一样写过滤条件：只搜 1 号或 2 号摄像头、特定时间段内、且包含“室外”标签的图片
            # filter='camera_id in ["cam_01", "cam_02"] and timestamp >= 1746000000 and ARRAY_CONTAINS(tags, "outdoor")',
            limit=top_k
        )

        # req_txt_match = AnnSearchRequest(
        #     data=[query_txt_vec],
        #     anns_field="text_vector",   # 同时匹配入库时生成的文本描述向量
        #     param={"metric_type": "COSINE"},
        #     limit=top_k
        # )
        search_res = client.hybrid_search(
            collection_name=COLLECTION_NAME,
            reqs=[req_cross_modal],
            ranker=WeightedRanker(0.6, 0.4),
            limit=top_k,
            output_fields=["image_path", "bbox", "label"]
        )

    # ================= 结果聚合与画框输出 =================
    if not search_res or not search_res[0]:
        return JSONResponse(status_code=404, content={"message": "未检索到匹配目标"})

    grouped_hits = defaultdict(list)
    for hit in search_res[0]:
        entity = hit["entity"]
        grouped_hits[entity["image_path"]].append({
            "bbox": entity["bbox"],
            "label": entity["label"],
            "score": hit["distance"]
        })

    best_img_path = next(iter(grouped_hits))
    hits_in_best_img = grouped_hits[best_img_path]

    img = cv2.imread(best_img_path)
    for item in hits_in_best_img:
        x1, y1, x2, y2 = item["bbox"]
        label = item["label"]
        score = item["score"]

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(
            img,
            f"{label} ({score:.2f})",
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    _, encoded_img = cv2.imencode(".jpg", img)
    return StreamingResponse(io.BytesIO(encoded_img.tobytes()), media_type="image/jpeg")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
