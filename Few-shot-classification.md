# 🧪 Few-Shot Image Classification with a Frozen ResNet Backbone


---

## 📌 What Is Few-Shot Classification?

Few-shot classification refers to the ability of a model to correctly classify images **given only a few examples per class**—often as few as 1–5 images.

Instead of training a deep classifier from scratch, we:

- Use a **frozen pretrained model** (e.g., ResNet50) as a feature extractor  
- Compute **embedding vectors** (aka “features”) for a few support examples  
- Classify test images by comparing their features to the support embeddings  

This method is often called a **prototypical classifier**.  
