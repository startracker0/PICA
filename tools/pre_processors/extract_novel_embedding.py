import torch
import clip
import os

# Novel类别定义
categories_unseen = [
    {'id': 5, 'name': 'airplane'}, {'id': 6, 'name': 'bus'}, {'id': 17, 'name': 'cat'},
    {'id': 18, 'name': 'dog'}, {'id': 21, 'name': 'cow'}, {'id': 22, 'name': 'elephant'},
    {'id': 28, 'name': 'umbrella'}, {'id': 32, 'name': 'tie'}, {'id': 36, 'name': 'snowboard'},
    {'id': 41, 'name': 'skateboard'}, {'id': 47, 'name': 'cup'}, {'id': 49, 'name': 'knife'},
    {'id': 61, 'name': 'cake'}, {'id': 63, 'name': 'couch'}, {'id': 76, 'name': 'keyboard'},
    {'id': 81, 'name': 'sink'}, {'id': 87, 'name': 'scissors'},
]

# 提取类别名与文本提示
novel_category_names = [cat["name"] for cat in categories_unseen]
novel_prompts = [f"a image of {name}" for name in novel_category_names]

print(f"Processing {len(novel_category_names)} categories...")

# 设备检查
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# 加载CLIP模型
model, preprocess = clip.load("ViT-B/32", device=device)

# 获取文本特征
text_inputs = clip.tokenize(novel_prompts).to(device)
with torch.no_grad():
    prompt_feats = model.encode_text(text_inputs)
    prompt_feats = prompt_feats / prompt_feats.norm(dim=-1, keepdim=True)  # 归一化

print(f"Generated features shape: {prompt_feats.shape}")

# 创建embedding字典 (用于OVDNovelRoIHead)
embedding_dict = {}
for i, category_name in enumerate(novel_category_names):
    embedding_dict[category_name] = prompt_feats[i].cpu()

# 保存为 .pth 文件
save_data = {
    "category_names": novel_category_names,
    "prompts": novel_prompts,
    "embeddings": prompt_feats.cpu(),  # (17, 512)
    "embedding_dict": embedding_dict   # {category_name: embedding}
}

save_path = "novel_prompt_feats.pth"
torch.save(save_data, save_path)

print(f"Saved prompt features to {save_path}")
print(f"Categories: {novel_category_names}")
print("Done!")