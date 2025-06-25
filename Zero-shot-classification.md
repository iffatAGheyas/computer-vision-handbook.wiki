# 🧠 Zero-Shot Image Classification with CLIP

*Module 8: Deep Learning in Computer Vision*

---

## 📌 What Is Zero-Shot Classification?

Zero-shot classification refers to the ability of a model to **classify new categories** it has _never_ seen during training—simply by providing **text descriptions** of those classes.

> 💡 **Example:** Without seeing a single labeled image of a “dog,” the model can still classify an image correctly just by being told to match it with “a photo of a dog.”

This is made possible by models like **CLIP** (Contrastive Language–Image Pretraining) from OpenAI, which learns to associate images and text in a **shared embedding space**.

---

## 🤖 How CLIP Works

- CLIP is trained on **400 million image–text pairs** from the internet.  
- It learns to match **images** to **natural language** phrases.  
- At inference, we give it:  
  - An **image**  
  - A list of **text prompts** (e.g., “a photo of a dog”, “a photo of a person”)  
- CLIP then chooses the text prompt that best matches the image—**no further training** needed!  

## 🧪 Project: Dog vs Person — Zero-Shot Classification

We built a simple zero-shot classifier using CLIP to distinguish between **Dog** and **Person**, without providing a single training image.

- ✅ **Text prompts:** `"a photo of a dog"`, `"a photo of a person"`  
- ✅ **Test directory layout:**

```bash
testset/
├── Dog/
└── Person/
```
## 💻 Full Code

Below is the full code used for this project — it:

- Loads CLIP from HuggingFace 🤗  
- Encodes image and text  
- Runs classification on all test images  
- Saves output predictions in a PDF report 
 
```python
# ─────────────────────────────────────────────────────────────────────────────
# Zero-Shot Classification with CLIP (robust HF Hub settings)
# ─────────────────────────────────────────────────────────────────────────────

# 1) INSTALL DEPENDENCIES (only need to run once)
!pip install torch torchvision transformers pillow matplotlib --quiet

# 2) TUNE HF-HUB ENV VARS TO AVOID TIMEOUTS / SYMLINK MESSAGES
import os
os.environ["HF_HUB_DOWNLOAD_RETRIES"]    = "10"   # try up to 10 times
os.environ["HF_HUB_REQUEST_TIMEOUT"]     = "60"   # 60s per request
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# 3) IMPORT EVERYTHING
import os
import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# ── CONFIG ───────────────────────────────────────────────────────────────────
TEST_DIR    = "testset"               # contains subfolders "Dog" and "Person"
CLASS_FOLDERS = ["Dog", "Person"]
CLASS_LABELS  = ["dog", "person"]     # text prompts for zero-shot
PDF_OUT     = "results_zeroshot.pdf"  # output multi-page PDF
# ─────────────────────────────────────────────────────────────────────────────

# 4) SETUP DEVICE, MODEL & TOKENIZER
device    = "cuda" if torch.cuda.is_available() else "cpu"
model     = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# 5) PRECOMPUTE TEXT FEATURES
text_inputs = processor(
    text=[f"a photo of a {lbl}" for lbl in CLASS_LABELS],
    return_tensors="pt",
    padding=True
).to(device)
with torch.no_grad():
    text_feats = model.get_text_features(**text_inputs)
    text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)

# 6) RUN ZERO-SHOT ON EVERY TEST IMAGE AND WRITE PDF
with PdfPages(PDF_OUT) as pdf:
    for actual in CLASS_FOLDERS:
        folder = os.path.join(TEST_DIR, actual)
        for fn in sorted(os.listdir(folder)):
            if not fn.lower().endswith((".jpg","jpeg","png")):
                continue

            # load & preprocess image
            img_path = os.path.join(folder, fn)
            img_pil  = Image.open(img_path).convert("RGB")
            inputs   = processor(images=img_pil, return_tensors="pt").to(device)

            # encode & normalize image
            with torch.no_grad():
                img_feats = model.get_image_features(**inputs)
                img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)

            # similarity & prediction
            logits   = (img_feats @ text_feats.T)  # (1,2)
            probs    = logits.softmax(dim=-1)[0]
            pred_idx = int(probs.argmax())
            predicted = CLASS_LABELS[pred_idx]

            # plot & save a page
            fig, ax = plt.subplots(figsize=(6,6))
            ax.imshow(img_pil)
            ax.axis("off")
            ax.set_title(f"Actual: {actual}    Predicted: {predicted}", fontsize=14)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

print(f"✅ Done — wrote zero-shot results to {PDF_OUT}")
```

## 📸 Annotated Predictions

Each test image was labeled with:

- **Actual class** (based on the folder name)  
- **Predicted class** by CLIP  
- Saved in: `results_zeroshot.pdf`  

![image](https://github.com/user-attachments/assets/dc436597-41ea-48a9-88f9-16d5b49f038f)
![image](https://github.com/user-attachments/assets/039a3d5d-09c0-4035-901a-6da4824e0def)
![image](https://github.com/user-attachments/assets/a35da647-8dd0-445e-96fb-71ff7647d513)
![image](https://github.com/user-attachments/assets/c91aaef2-0820-4855-9e58-ba5d2c1b58f8)
![image](https://github.com/user-attachments/assets/8a0d93f6-a2cd-44f3-a550-caf79d6b4403)
![image](https://github.com/user-attachments/assets/163d53b9-7430-4978-92c8-50cfc375679f)
![image](https://github.com/user-attachments/assets/08b81692-40de-40d3-b919-b7689e6b66ba)
![image](https://github.com/user-attachments/assets/4d95436d-ef28-46d9-ba44-ac15b8021d0c)
![image](https://github.com/user-attachments/assets/ec7e3186-fdb6-470c-ab9c-8bf58ff1489f)
![image](https://github.com/user-attachments/assets/c7fbb6fe-0598-499e-a0ce-a3ef12547770)

✅ **Summary Table**

| Feature         | Description                                    |
|-----------------|------------------------------------------------|
| **Model**         | CLIP (ViT-B/32) via HuggingFace                |
| **Task**          | Zero-shot classification (no training images used) |
| **Prompt Style**  | `"a photo of a [class]"`                       |
| **Classes**       | Dog, Person                                    |
| **Output**        | PDF report of all predictions                  |

---

## 🧠 Key Takeaways

- CLIP generalizes from **language to vision**  
- You don’t need to retrain the model — just supply **text labels**  
- This allows building powerful **classifiers from natural language**, useful in:  
  - Low-data environments  
  - Fast prototyping  
  - Multi-modal systems  
