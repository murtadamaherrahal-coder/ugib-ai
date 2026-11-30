import os, datetime, gdown, streamlit as st
import torch, timm, cv2, numpy as np
import segmentation_models_pytorch as smp
from torchvision import transforms
from PIL import Image
from fpdf import FPDF

st.set_page_config(page_title="UGIB Medical AI", page_icon="🩺", layout="wide")
st.title("UGIB Clinical Decision Support System (CDSS)")

@st.cache_resource
def load_models():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not os.path.exists("unet_drive.pth"):
        gdown.download(id="12SC-NK1SrCSrhj6G3Gne-apQJpfQy-1i", output="unet_drive.pth", quiet=False)
    m1 = timm.create_model('efficientnet_b0', pretrained=False, num_classes=1).to(dev)
    m1.load_state_dict(torch.load('best_gi_bleed_CLEAN.pth', map_location=dev))
    m1.eval()
    m2 = smp.UnetPlusPlus(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1).to(dev)
    m2.load_state_dict(torch.load('unet_drive.pth', map_location=dev))
    m2.eval()
    m3 = timm.create_model('efficientnet_b0', pretrained=False, num_classes=1).to(dev)
    m3.load_state_dict(torch.load('best_gi_cause_model.pth', map_location=dev))
    m3.eval()
    return dev, m1, m2, m3

def create_pdf(pt_id, age, sex, gbs, rockall, si, triage_en, cause_en, img_arr=None):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "UGIB Clinical Decision Support Report", ln=True, align="C")
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 8, f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')} | ID: {pt_id} | Age: {age} | Sex: {sex}", ln=True)
    pdf.cell(0, 8, f"GBS: {gbs}/23 | Rockall: {rockall}/7 | Shock Index: {si:.2f}", ln=True)
    pdf.multi_cell(0, 7, f"Triage: {triage_en}\nAssessment: {cause_en}")
    if img_arr is not None:
        Image.fromarray(img_arr).save("temp_res.jpg")
        pdf.ln(4)
        pdf.image("temp_res.jpg", x=55, w=100)
    return bytes(pdf.output())

dev, m_bleed, m_seg, m_cause = load_models()
norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
tf_256 = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor(), norm])

with st.sidebar:
    st.header("AI Models Status")
    st.success("Bleeding Detector: Active")
    st.success("U-Net++ Localizer: Active")
    st.success("Etiology Fusion: Active")
    preset = st.selectbox("Clinical Presets:", ["Custom", "Variceal Shock", "Stable Ulcer", "Low Risk"])

vals = (9.5, 35.0, 95, 112, True, False, True, False, 110, 1.6)
if preset == "Variceal Shock":
    vals = (7.8, 48.0, 84, 128, True, True, True, False, 65, 2.1)
elif preset == "Stable Ulcer":
    vals = (10.8, 26.0, 118, 92, True, False, False, True, 240, 1.0)
elif preset == "Low Risk":
    vals = (13.8, 14.0, 125, 78, False, False, False, False, 260, 1.0)

col1, col2 = st.columns(2)
with col1:
    st.subheader("1. Clinical & Lab Data")
    pt_id = st.text_input("Patient ID", value="PT-001")
    age = st.number_input("Age", value=55, min_value=1, max_value=120)
    sex = st.radio("Sex", ["Male", "Female"], horizontal=True)
    hb = st.number_input("Hemoglobin Hb", value=vals[0], step=0.1)
    bun = st.number_input("BUN", value=vals[1], step=1.0)
    sbp = st.number_input("Systolic BP", value=vals[2], step=1)
    hr = st.number_input("Heart Rate", value=vals[3], step=1)
    plt_cnt = st.number_input("Platelets", value=vals[8], step=5)
    inr = st.number_input("INR", value=vals[9], step=0.1)
    melena = st.checkbox("Melena", value=vals[4])
    syncope = st.checkbox("Syncope", value=vals[5])
    liver = st.checkbox("Liver Cirrhosis / Ascites", value=vals[6])
    nsaids = st.checkbox("NSAIDs Use", value=vals[7])
    comorb = st.checkbox("Major Comorbidities", value=False)

with col2:
    st.subheader("2. Endoscopy Image Analysis")
    up_file = st.file_uploader("Upload Endoscopy Image", type=["jpg", "jpeg", "png"])
    run_btn = st.button("Run Clinical & AI Diagnosis", type="primary", use_container_width=True)

if run_btn:
    si = hr / max(1, sbp)
    gbs = (2 if 18.2<=bun<22.4 else 3 if 22.4<=bun<28 else 4 if 28<=bun<70 else 6 if bun>=70 else 0)
    gbs += (1 if (sex=="Male" and 12<=hb<13) or (sex=="Female" and 10<=hb<12) else 3 if (sex=="Male" and 10<=hb<12) else 6 if hb<10 else 0)
    gbs += (1 if 100<=sbp<110 else 2 if 90<=sbp<100 else 3 if sbp<90 else 0) + (1 if hr>=100 else 0) + (1 if melena else 0) + (2 if syncope else 0) + (2 if liver else 0)
    rockall = (1 if 60<=age<80 else 2 if age>=80 else 0) + (2 if sbp<100 else 1 if hr>=100 else 0) + (3 if liver else 2 if comorb else 0)
    c_var = float(np.clip((0.45 if liver else 0) + (0.25 if plt_cnt<150 else 0) + (0.20 if inr>1.3 else 0), 0.05, 0.95))

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("GBS Score", f"{gbs} / 23")
    m2.metric("Rockall Score", f"{rockall} / 7")
    m3.metric("Shock Index", f"{si:.2f}")

    if gbs <= 1 and sbp >= 110 and hr < 100:
        triage_en = "Low Risk: Outpatient management per ESGE."
        st.success(triage_en)
    elif sbp < 90 or si >= 1.0:
        triage_en = "Critical Shock: Immediate resuscitation & urgent endoscopy <12h."
        st.error(triage_en)
    else:
        triage_en = "Moderate-High Risk: Inpatient admission & early endoscopy <24h."
        st.warning(triage_en)

    st.info(f"Pre-Endoscopy Variceal Probability: {c_var*100:.0f}%")
    blended, cause_en = None, "No endoscopy image provided."

    if up_file is not None:
        pil_im = Image.open(up_file).convert("RGB")
        endo_img = np.array(pil_im)
        w, h = pil_im.size
        inp_clean = tf_256(pil_im.crop((int(w*0.12), int(h*0.08), int(w*0.92), int(h*0.90)))).unsqueeze(0).to(dev)
        inp_full = tf_256(pil_im).unsqueeze(0).to(dev)
        with torch.no_grad():
            p_bleed = (1.0 - torch.sigmoid(m_bleed(inp_clean)).item()) * 100
            raw_256 = cv2.resize(endo_img, (256, 256))
            t_seg = torch.tensor(raw_256.transpose(2,0,1), dtype=torch.float32).unsqueeze(0).to(dev)/255.0
            mask = (torch.sigmoid(m_seg(t_seg)).squeeze().cpu().numpy() > 0.5).astype(np.uint8)
            p_var_img = torch.sigmoid(m_cause(inp_full)).item()
        final_var = (0.5 * c_var + 0.5 * p_var_img) * 100
        area = (mask.sum() / 65536.0) * 100
        overlay = raw_256.copy()
        overlay[mask == 1] = (0, 255, 180)
        blended = cv2.addWeighted(raw_256, 0.65, overlay, 0.35, 0)

        ca, cb = st.columns(2)
        ca.image(raw_256, caption="Original Image", use_container_width=True)
        cb.image(blended, caption=f"AI Bleeding Focus ({area:.1f}%)", use_container_width=True)

        if p_bleed < 50:
            cause_en = f"No active bleeding ({p_bleed:.1f}%)."
            st.success(cause_en)
        else:
            cause_en = f"Confirmed UGIB ({p_bleed:.1f}%) | Area: {area:.1f}% | Etiology: {'Variceal (EVL)' if final_var>=50 else 'Non-Variceal (PPI + Hemostasis)'} ({final_var:.1f}%)."
            st.error(cause_en)

    pdf_bytes = create_pdf(pt_id, age, sex, gbs, rockall, si, triage_en, cause_en, blended)
    st.download_button("Download Medical Report (PDF)", data=pdf_bytes, file_name=f"Report_{pt_id}.pdf", mime="application/pdf", use_container_width=True)
