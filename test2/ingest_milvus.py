import os
import time
import torch
from PIL import Image
from pymilvus import MilvusClient
from transformers import ChineseCLIPProcessor, ChineseCLIPModel

device = "cuda" if torch.cuda.is_available() else "cpu"
print(device)
clip_id = "OFA-Sys/chinese-clip-vit-base-patch16"
processor = ChineseCLIPProcessor.from_pretrained(clip_id)
model = ChineseCLIPModel.from_pretrained(clip_id).to(device).eval()

# 连接 Milvus（连接服务端用 uri="http://localhost:19530"，
# 本地免部署测试可改为 uri="./milvus_gallery.db"）
client = MilvusClient(uri="http://localhost:19530")
COLLECTION_NAME = "photo_gallery"

# 初始化集合（auto_id=True 自动生成主键，开启动态字段支持任意元数据过滤）
if not client.has_collection(COLLECTION_NAME):
    client.create_collection(
        collection_name=COLLECTION_NAME,
        dimension=512,
        metric_type="COSINE",  # 余弦相似度，数值越大越相似（范围 -1 到 1）
        auto_id=True,
        enable_dynamic_field=True
    )

def batch_ingest(image_folder: str, batch_size: int = 64):
    image_paths = [
        os.path.join(root, f)
        for root, _, files in os.walk(image_folder)
        for f in files if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
    ]

    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i : i + batch_size]
        images, valid_paths = [], []
        for p in batch_paths:
            try:
                images.append(Image.open(p).convert("RGB"))
                valid_paths.append(p)
            except Exception:
                continue

        if not images:
            continue

        inputs = processor(images=images, return_tensors="pt").to(device)
        with torch.no_grad(), torch.amp.autocast("cuda"):
            img_features = model.get_image_features(**inputs)
            img_features = img_features / img_features.norm(dim=-1, keepdim=True)
            vectors = img_features.cpu().numpy().tolist()

        # 组装 Milvus 插入数据（vector + 自定义标量过滤字段）
        data = [
            {
                "vector": vec,
                "image_path": path,
                "camera_id": "cam_01",            # 示例属性字段，可用于后续过滤
                "timestamp": int(time.time())     # 示例时间戳字段
            }
            for vec, path in zip(vectors, valid_paths)
        ]
        client.insert(collection_name=COLLECTION_NAME, data=data)
        print(f"已入库 {min(i + batch_size, len(image_paths))} / {len(image_paths)} 张图片")

if __name__ == "__main__":
    batch_ingest("../uploaded_scenes")
