import os, datetime, gdown, streamlit as st
import torch, timm, cv2, numpy as np
import segmentation_models_pytorch as smp
from torchvision import transforms
from PIL import Image
from fpdf import FPDF
from streamlit_image_comparison import image_comparison

st.set_page_config(page_title="UGIB AI Pro", page_icon="🩺", layout="wide")
st.markdown("<style>.stApp{background:linear-gradient(135deg,#090d16 0%,#111927 100%);color:#f8fafc;}.hero-title{background:linear-gradient(90deg,#00f5d4,#00bbf9);-webkit-background-clip:text;-webkit-text-fill-color:transparent;font-size:2.1rem;font-weight:700;}</style>", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not os.path.exists("unet_drive.pth"):
        gdown.download(id="12SC-NK1SrCSrhj6G3Gne-apQJpfQy-1i", output="unet_drive.pth", quiet=False)
    m1 = timm.create_model('efficientnet_b0', pretrained=False, num_classes=1).to(dev)
    m1.load_state_dict(torch.load('best_gi_bleed_CLEAN.pth', map_location=dev)); m1.eval()
    m2 = smp.UnetPlusPlus(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1).to(dev)
    m2.load_state_dict(torch.load('unet_drive.pth', map_location=dev)); m2.eval()
    m3 = timm.create_model('efficientnet_b0', pretrained=False, num_classes=1).to(dev)
    m3.load_state_dict(torch.load('best_gi_cause_model.pth', map_location=dev)); m3.eval()
    return dev, m1, m2, m3

def create_pdf(pt_id, age, sex, gbs, rockall, si, triage_en, cause_en, img_arr=None):
    pdf = FPDF(); pdf.add_page(); pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "UGIB Clinical Decision Support Report", ln=True, align="C")
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 8, f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')} | ID: {pt_id} | Age: {age} | Sex: {sex}", ln=True)
    pdf.cell(0, 8, f"GBS: {gbs}/23 | Rockall: {rockall}/7 | Shock Index: {si:.2f}", ln=True)
    pdf.multi_cell(0, 7, f"Triage: {triage_en}\nAssessment: {cause_en}")
    if img_arr is not None:
        Image.fromarray(img_arr).save("temp_res.jpg"); pdf.ln(4); pdf.image("temp_res.jpg", x=55, w=100)
    return bytes(pdf.output())

dev, m_bleed, m_seg, m_cause = load_models()
norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
tf_256 = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor(), norm])
with st.sidebar:
    st.markdown("### AI System Status")
    st.success("Bleeding Detector: Active")
    st.success("U-Net++ Localizer: Active")
    st.success("Etiology Fusion: Active")
    st.divider()
    preset = st.selectbox("Clinical Case Presets:", ["Custom Input", "Case 1: Variceal Shock", "Case 2: Stable Ulcer", "Case 3: Low Risk"])

d_vals = {"hb": 9.5, "bun": 35.0, "sbp": 95, "hr": 112, "mel": True, "syn": False, "liv": True, "nsaid": False, "plt": 110, "inr": 1.6}
if preset == "Case 1: Variceal Shock": d_vals = {"hb": 7.8, "bun": 48.0, "sbp": 84, "hr": 128, "mel": True, "syn": True, "liv": True, "nsaid": False, "plt": 65, "inr": 2.1}
elif preset == "Case 2: Stable Ulcer": d_vals = {"hb": 10.8, "bun": 26.0, "sbp": 118, "hr": 92, "mel": True, "syn": False, "liv": False, "nsaid": True, "plt": 240, "inr": 1.0}
elif preset == "Case 3: Low Risk": d_vals = {"hb": 13.8, "bun": 14.0, "sbp": 125, "hr": 78, "mel": False, "syn": False, "liv": False, "nsaid": False, "plt": 260, "inr": 1.0}

st.markdown('<p class="hero-title">UGIB Clinical Decision Support System (CDSS)</p>', unsafe_allow_html=True)
tab1, tab2 = st.tabs(["1. Emergency Triage & Labs", "2. Endoscopy AI & Final Report"])

with tab1:
    c1, c2, c3 = st.columns(3)
    pt_id = c1.text_input("Patient ID", value="PT-2026-01")
    age = c2.number_input("Age (Years)", value=55, min_value=1, max_value=120)
    sex = c3.radio("Sex", ["Male", "Female"], horizontal=True)
    c4, c5, c6, c7 = st.columns(4)
    hb = c4.number_input("Hemoglobin Hb (g/dL)", value=d_vals["hb"], step=0.1)
    bun = c5.number_input("BUN (mg/dL)", value=d_vals["bun"], step=1.0)
    sbp = c6.number_input("Systolic BP (mmHg)", value=d_vals["sbp"], step=1)
    hr = c7.number_input("Heart Rate (bpm)", value=d_vals["hr"], step=1)
    c8, c9, c10 = st.columns(3)
    plt_cnt = c8.number_input("Platelets (x10^3)", value=d_vals["plt"], step=5)
    inr = c9.number_input("INR", value=d_vals["inr"], step=0.1)
    comorb = c10.checkbox("Major Comorbidities (Heart/Renal)", value=False)
    k1, k2, k3, k4 = st.columns(4)
    melena = k1.checkbox("Melena", value=d_vals["mel"])
    syncope = k2.checkbox("Syncope", value=d_vals["syn"])
    liver = k3.checkbox("Liver Cirrhosis / Ascites", value=d_vals["liv"])
    nsaids = k4.checkbox("NSAIDs / Aspirin Use", value=d_vals["nsaid"])
    with tab2:
        up_file = st.file_uploader("Upload Upper GI Endoscopy Image", type=["jpg", "jpeg", "png"])
        run_btn = st.button("Run Comprehensive Clinical & AI Analysis", type="primary", use_container_width=True)

if run_btn:
    si = hr / max(1, sbp)
    gbs = (2 if 18.2<=bun<22.4 else 3 if 22.4<=bun<28 else 4 if 28<=bun<70 else 6 if bun>=70 else 0) + (1 if (sex=="Male" and 12<=hb<13) or (sex=="Female" and 10<=hb<12) else 3 if (sex=="Male" and 10<=hb<12) else 6 if hb<10 else 0) + (1 if 100<=sbp<110 else 2 if 90<=sbp<100 else 3 if sbp<90 else 0) + (1 if hr>=100 else 0) + (1 if melena else 0) + (2 if syncope else 0) + (2 if liver else 0)
    rockall = (1 if 60<=age<80 else 2 if age>=80 else 0) + (2 if sbp<100 else 1 if hr>=100 else 0) + (3 if liver else 2 if comorb else 0)
    c_var = float(np.clip((0.45 if liver else 0) + (0.25 if plt_cnt<150 else 0) + (0.20 if inr>1.3 else 0), 0.05, 0.95))
    g1, g2, g3 = st.columns(3)
    g1.metric("Glasgow-Blatchford (GBS)", f"{gbs} / 23", delta="High Risk" if gbs>=2 else "Low Risk", delta_color="inverse")
    g1.progress(min(1.0, gbs / 23.0))
    g2.metric("Clinical Rockall Score", f"{rockall} / 7", delta="Elevated" if rockall>=3 else "Low", delta_color="inverse")
    g2.progress(min(1.0, rockall / 7.0))
    g3.metric("Shock Index (HR/SBP)", f"{si:.2f}", delta="Shock Alert" if si>=0.9 else "Stable", delta_color="inverse")
    g3.progress(min(1.0, si / 2.0))
    if gbs <= 1 and sbp >= 110 and hr < 100:
        triage_en = "Low Risk: Outpatient management per ESGE."
        st.success(triage_en)
    elif sbp < 90 or si >= 1.0:
        triage_en = "Critical Shock: Immediate resuscitation & urgent endoscopy <12h."
        st.error(triage_en)
    else:
        triage_en = "Moderate-High Risk: Inpatient admission & early endoscopy <24h."
        st.warning(triage_en)
    st.info(f"Pre-Endoscopy Variceal Probability: {c_var*100:.0f}%." + (" (Start Octreotide & prophylactic antibiotics immediately)." if c_var>=0.5 else ""))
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
        overlay = raw_256.copy(); overlay[mask == 1] = (0, 255, 180)
        blended = cv2.addWeighted(raw_256, 0.65, overlay, 0.35, 0)
        image_comparison(img1=raw_256, img2=blended, label1="Original Endoscopy", label2=f"AI Segmentation ({area:.1f}%)", width=500)
        if p_bleed < 50:
            cause_en = f"No active bleeding detected ({p_bleed:.1f}%)."
            st.success(cause_en)
        else:
            cause_en = f"Confirmed UGIB ({p_bleed:.1f}%) | Area: {area:.1f}% | Etiology: {'Variceal (EVL)' if final_var>=50 else 'Non-Variceal (Dual Hemostasis + PPI)'} ({final_var:.1f}%)."
            st.error(cause_en)
    pdf_bytes = create_pdf(pt_id, age, sex, gbs, rockall, si, triage_en, cause_en, blended)
    st.download_button("Download Official Medical Report (PDF)", data=pdf_bytes, file_name=f"UGIB_Report_{pt_id}.pdf", mime="application/pdf", use_container_width=True")
