import io
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms as T

CLASS_NAMES = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]

st.set_page_config(page_title="CIFAR-10 Classifier", layout="centered")
st.title("📸 CIFAR-10 Image Classifier (ResNet18)")

def build_resnet18(variant: str) -> nn.Module:
    m = models.resnet18(weights=None)
    if variant == "cifar-32":
        m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        m.maxpool = nn.Identity()
    m.fc = nn.Linear(m.fc.in_features, 10)
    return m

@st.cache_resource(show_spinner=False)
def load_model(ckpt_path: str, device: torch.device, variant: str) -> nn.Module:
    m = build_resnet18(variant)
    sd = torch.load(ckpt_path, map_location=device)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    sd = {k.replace("module.", "").replace("model.", ""): v for k, v in sd.items()}
    m.load_state_dict(sd)
    m.eval().to(device)
    return m

def build_transform(img_size: int, variant: str) -> T.Compose:
    if variant == "standard":
        mean = [0.485, 0.456, 0.406]
        std  = [0.229, 0.224, 0.225]
        steps = [T.Resize(img_size), T.CenterCrop(img_size)]
    else:
        mean = [0.4914, 0.4822, 0.4465]
        std  = [0.2470, 0.2435, 0.2616]
        steps = [T.Resize(img_size + 4), T.CenterCrop(img_size)]
    return T.Compose([*steps, T.ToTensor(), T.Normalize(mean, std)])

@torch.inference_mode()
def predict(model, images, device, img_size, variant, topk: int = 5):
    tfm = build_transform(img_size, variant)
    batch = torch.stack([tfm(im.convert("RGB")) for im in images]).to(device)
    probs = torch.softmax(model(batch), dim=1).cpu().numpy()
    return [[(CLASS_NAMES[i], float(p[i])) for i in np.argsort(-p)[:topk]] for p in probs]

with st.sidebar:
    st.header("⚙️ Settings")
    ckpt_path = st.text_input("Checkpoint path", value="models/best.pth")
    variant = st.selectbox("ResNet18 variant", ["standard", "cifar-32"], index=0)
    if variant == "standard":
        img_size = st.number_input("Image size", min_value=32, max_value=512, value=224, step=32)
    else:
        img_size = st.number_input("Image size", min_value=32, max_value=64, value=32, step=1)
    device_auto = "cuda" if torch.cuda.is_available() else "cpu"
    device_choice = st.selectbox("Device", ["auto", "cpu", "cuda"], index=0)
    device = torch.device(device_auto if device_choice == "auto" else device_choice)
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")
    load_btn = st.button("🔄 Load / Reload model")

if load_btn:
    with st.spinner(f"Loading model from {ckpt_path} ({variant}) on {device}…"):
        try:
            st.session_state.model = load_model(ckpt_path, device, variant)
            st.session_state.device = device
            st.session_state.variant = variant
            st.success("✅ Model loaded.")
        except Exception as e:
            st.error(f"❌ Could not load model: {e}")

if "model" not in st.session_state:
    st.info("Click **Load / Reload model** in the sidebar, then upload images.")
else:
    uploaded = st.file_uploader("📁 Upload image(s)", type=["png", "jpg", "jpeg"], accept_multiple_files=True)
    if uploaded:
        images = []
        cols = st.columns(min(3, len(uploaded)))
        for i, f in enumerate(uploaded):
            img = Image.open(io.BytesIO(f.read()))
            images.append(img)
            with cols[i % len(cols)]:
                st.image(img, caption=f.name, use_container_width=True)

        if st.button("🔮 Predict"):
            with st.spinner("Running inference…"):
                preds = predict(
                    st.session_state.model,
                    images,
                    st.session_state.device,
                    img_size,
                    st.session_state.variant,
                    topk=5,
                )
            for img, pred in zip(images, preds):
                st.subheader("Result")
                st.image(img, use_container_width=True)
                st.write({label: round(prob, 4) for label, prob in pred})
    else:
        st.info("⬆️ Upload one or more images to get predictions.")