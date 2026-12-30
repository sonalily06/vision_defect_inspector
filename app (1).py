import cv2, numpy as np, streamlit as st, torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

@st.cache_resource
def load_model():
    m = models.resnet18(); m.fc = nn.Linear(512, 2)
    m.load_state_dict(torch.load("model.pth", map_location="cpu"))
    return m.eval()

tf = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

st.title("Visual Defect Inspector")
limit = st.slider("Rejection threshold", 0.05, 0.95, 0.5)
file = st.file_uploader("Upload a part photo", type=["jpg","jpeg","png"])
if file:
    m = load_model()
    img = Image.open(file).convert("RGB")
    f = tf(img).unsqueeze(0)
    for layer in [m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4]:
        f = layer(f)
    out = m.fc(torch.flatten(m.avgpool(f), 1))
    p = torch.softmax(out, 1)[0,0].item()
    g = torch.autograd.grad(out[0,0], f)[0]
    cam = torch.relu((g.mean((2,3), keepdim=True) * f).sum(1))[0].detach().numpy()
    cam = np.uint8(255 * cam / (cam.max() + 1e-8))
    rgb = np.array(img)
    heat = cv2.applyColorMap(cv2.resize(cam, img.size), cv2.COLORMAP_JET)
    mix = cv2.addWeighted(rgb, 0.6, cv2.cvtColor(heat, cv2.COLOR_BGR2RGB), 0.4, 0)
    a, b = st.columns(2)
    a.image(rgb, caption="Input")
    b.image(mix, caption="Grad-CAM: areas supporting 'defect'")
    (st.error if p >= limit else st.success)(f"{'FAIL' if p >= limit else 'PASS'}: defect probability {p:.1%}")
