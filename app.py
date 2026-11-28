Import os, datetime, gdown, streamlit as st
Import torch, timm, cv2, numpy as np
Import segmentation_models_pytorch as smp
Import plotly.graph_objects as go
From torchvision import transforms
From PIL import Image
From fpdf import FPDF
From streamlit_image_comparison import image_comparison

St.set_page_config(page_title="UGIB AI Pro", page_icon="🩺", layout="wide")
St.markdown("<style>@import url('https://googleapis.com');html,body,[class*='css']{font-family:'Cairo',sans-serif;direction:rtl;text-align:right;}.stApp{background:linear-gradient(135deg,#090d16 0%,#111927 100%);color:#f8fafc;}.glass-card{background:rgba(255,255,255,0.04);border-radius:16px;padding:20px;border:1px solid rgba(0,245,212,0.25);margin-bottom:16px;}.hero-title{background:linear-gradient(90deg,#00f5d4,#00bbf9);-webkit-background-clip:text;-webkit-text-fill-color:transparent;font-size:2.1rem;font-weight:700;}</style>", unsafe_allow_html=True)

@st.cache_resource
Def load_models():
    Dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    If not os.path.exists("unet_drive.pth"):
        gdown.download(id="12SC-NK1SrCSrhj6G3Gne-apQJpfQy-1i", output="unet_drive.pth", quiet=False)
", output="unet_drive.pth", quiet=False)
    M1 = timm.create_model('efficientnet_b0', pretrained=False, num_classes=1).to(dev)
    M1.load_state_dict(torch.load('best_gi_bleed_CLEAN.pth', map_location=dev)); m1.eval()
    M2 = smp.UnetPlusPlus(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1).to(dev)
    M2.load_state_dict(torch.load('unet_drive.pth', map_location=dev)); m2.eval()
    M3 = timm.create_model('efficientnet_b0', pretrained=False, num_classes=1).to(dev)
    M3.load_state_dict(torch.load('best_gi_cause_model.pth', map_location=dev)); m3.eval()
    Return dev, m1, m2, m3

Def make_gauge(val, max_v, title, col):
    Fig = go.Figure(go.Indicator(mode="gauge+number", value=val, title={'text': title, 'font': {'size': 15, 'color': '#e2e8f0'}}, number={'font': {'color': '#00f5d4', 'size': 26}}, gauge={'axis': {'range': [0, max_v]}, 'bar': {'color': col}, 'bgcolor': 'rgba(255,255,255,0.05)'}))
    Fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', font={'color': 'white'}, height=200, margin=dict(l=20,r=20,t=40,b=10))
    Return fig

Def create_pdf(pt_id, age, sex, gbs, rockall, si, triage_en, cause_en, img_arr=None):
    Pdf = FPDF(); pdf.add_page(); pdf.set_font("Helvetica", "B", 16)
    Pdf.cell(0, 10, "UGIB Clinical Decision Support Report", ln=True, align="C")
    Pdf.set_font("Helvetica", "", 11)
    Pdf.cell(0, 8, f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')} | ID: {pt_id} | Age: {age} | Sex: {'M' if sex=='ذكر' else 'F'}", ln=True)
    Pdf.cell(0, 8, f"GBS: {gbs}/23 | Rockall: {rockall}/7 | Shock Index: {si:.2f}", ln=True)
    Pdf.multi_cell(0, 7, f"Triage: {triage_en}\nAssessment: {cause_en}")
    If img_arr is not None:
        Image.fromarray(img_arr).save("temp_res.jpg"); pdf.ln(4); pdf.image("temp_res.jpg", x=55, w=100)
    Return bytes(pdf.output())

Dev, m_bleed, m_seg, m_cause = load_models()
Norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
Tf_256 = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor(), norm])

With st.sidebar:
    St.markdown("### 🏥 حالة منظومة الذكاء الاصطناعي")
    St.success("● كاشف النزف (EfficientNet): نشط")
    St.success("● محدد البؤرة (U-Net++): نشط")
    St.success("● محرك السبب المدمج: نشط")
    St.divider()
    Preset = st.selectbox("⚡ حالات سريرية جاهزة للمحاكاة:", ["إدخال يدوي حر", "حالة 1: دوالي مريء حرجة (صدمة)", "حالة 2: قرحة هضمية (مستقرة)", "حالة 3: خطورة منخفضة"])

D_vals = {"hb": 9.5, "bun": 35.0, "sbp": 95, "hr": 112, "mel": True, "syn": False, "liv": True, "nsaid": False, "plt": 110, "inr": 1.6}
If preset == "حالة 1: دوالي مريء حرجة (صدمة)": d_vals = {"hb": 7.8, "bun": 48.0, "sbp": 84, "hr": 128, "mel": True, "syn": True, "liv": True, "nsaid": False, "plt": 65, "inr": 2.1}
Elif preset == "حالة 2: قرحة هضمية (مستقرة)": d_vals = {"hb": 10.8, "bun": 26.0, "sbp": 118, "hr": 92, "mel": True, "syn": False, "liv": False, "nsaid": True, "plt": 240, "inr": 1.0}
Elif preset == "حالة 3: خطورة منخفضة": d_vals = {"hb": 13.8, "bun": 14.0, "sbp": 125, "hr": 78, "mel": False, "syn": False, "liv": False, "nsaid": False, "plt": 260, "inr": 1.0}

St.markdown('<p class="hero-title">🩺 منظومة الذكاء الاصطناعي للنزف الهضمي العلوي (UGIB CDSS)</p>', unsafe_allow_html=True)
Tab1, tab2 = st.tabs(["📋 الفرز الإسعافي والبيانات السريرية", "🔬 مختبر التنظير البصري والتقرير النهائي"])

With tab1:
    St.markdown('<div class="glass-card">', unsafe_allow_html=True)
    C1, c2, c3 = st.columns(3)
    Pt_id = c1.text_input("رقم ملف المريض", value="PT-2026-01")
    Age = c2.number_input("العمر (سنة)", value=55, min_value=1, max_value=120)
    Sex = c3.radio("الجنس", ["ذكر", "أنثى"], horizontal=True)
    C4, c5, c6, c7 = st.columns(4)
    Hb = c4.number_input("الهيموغلوبين Hb", value=d_vals["hb"], step=0.1)
    Bun = c5.number_input("اليوريا BUN", value=d_vals["bun"], step=1.0)
    Sbp = c6.number_input("الضغط الانقباضي SBP", value=d_vals["sbp"], step=1)
    Hr = c7.number_input("النبض HR", value=d_vals["hr"], step=1)
    C8, c9, c10 = st.columns(3)
    Plt_cnt = c8.number_input("الصفيحات Platelets", value=d_vals["plt"], step=5)
    Inr = c9.number_input("زمن البروثرومبين INR", value=d_vals["inr"], step=0.1)
    Comorb = c10.checkbox("أمراض مرافقة كبرى (قلب/كلية)", value=False)
    K1, k2, k3, k4 = st.columns(4)
    Melena = k1.checkbox("تغوط زفتي Melena", value=d_vals["mel"])
    Syncope = k2.checkbox("إغماء Syncope", value=d_vals["syn"])
    Liver = k3.checkbox("تشمع كبد / حبن", value=d_vals["liv"])
    Nsaids = k4.checkbox("مسكنات NSAIDs", value=d_vals["nsaid"])
    St.markdown('</div>', unsafe_allow_html=True)

With tab2:
    Up_file = st.file_uploader("📸 ارفع صورة التنظير الهضمي العلوي", type=["jpg", "jpeg", "png"])
    Run_btn = st.button("🚀 تشغيل التحليل السريري والبصري الشامل", type="primary", use_container_width=True)

If run_btn:
    Si = hr / max(1, sbp)
    Gbs = (2 if 18.2<=bun<22.4 else 3 if 22.4<=bun<28 else 4 if 28<=bun<70 else 6 if bun>=70 else 0) + (1 if (sex=="ذكر" and 12<=hb<13) or (sex=="أنثى" and 10<=hb<12) else 3 if (sex=="ذكر" and 10<=hb<12) else 6 if hb<10 else 0) + (1 if 100<=sbp<110 else 2 if 90<=sbp<100 else 3 if sbp<90 else 0) + (1 if hr>=100 else 0) + (1 if melena else 0) + (2 if syncope else 0) + (2 if liver else 0)
    Rockall = (1 if 60<=age<80 else 2 if age>=80 else 0) + (2 if sbp<100 else 1 if hr>=100 else 0) + (3 if liver else 2 if comorb else 0)
    C_var = float(np.clip((0.45 if liver else 0) + (0.25 if plt_cnt<150 else 0) + (0.20 if inr>1.3 else 0) – (0.20 if nsaids else 0), 0.05, 0.95))
    G1, g2, g3 = st.columns(3)
    G1.plotly_chart(make_gauge(gbs, 23, "مقياس GBS للخطورة", "#ef4444" if gbs>=6 else "#f59e0b" if gbs>=2 else "#10b981"), use_container_width=True)
    G2.plotly_chart(make_gauge(rockall, 7, "مقياس Rockall السريري", "#ef4444" if rockall>=4 else "#3b82f6"), use_container_width=True)
    G3.plotly_chart(make_gauge(round(si, 2), 2.0, "مؤشر الصدمة (Shock Index)", "#ef4444" if si>=0.9 else "#10b981"), use_container_width=True)
    If gbs <= 1 and sbp >= 110 and hr < 100:
        Triage_ar, triage_en = "خطورة منخفضة: متابعة خارجية حسب توصيات ESGE.", "Low Risk: Outpatient management per ESGE."
        St.success(triage_ar)
    Elif sbp < 90 or si >= 1.0:
        Triage_ar, triage_en = "خطورة حرجة / صدمة: إنعاش فوري وتنظير عاجل خلال 12 ساعة.", "Critical/Shock: Immediate resuscitation & urgent endoscopy <12h."
        St.error(triage_ar)
    Else:
        Triage_ar, triage_en = "خطورة متوسطة-عالية: قبول بالمشفى وتنظير باكر خلال 24 ساعة.", "Moderate-High Risk: Inpatient admission & early endoscopy <24h."
        St.warning(triage_ar)
    St.info(f"التقدير السريري قبل التنظير: احتمال منشأ دوالي = {c_var*100:.0f}%." + (" (ابدأ Octreotide ومضاد حيوي وقائي فوراً)." If c_var>=0.5 else ""))
    Blended, cause_en = None, "No endoscopy image provided."
    If up_file is not None:
        Pil_im = Image.open(up_file).convert("RGB")
        Endo_img = np.array(pil_im)
        W, h = pil_im.size
        Inp_clean = tf_256(pil_im.crop((int(w*0.12), int(h*0.08), int(w*0.92), int(h*0.90)))).unsqueeze(0).to(dev)
        Inp_full = tf_256(pil_im).unsqueeze(0).to(dev)
        With torch.no_grad():
            P_bleed = (1.0 – torch.sigmoid(m_bleed(inp_clean)).item()) * 100
            Raw_256 = cv2.resize(endo_img, (256, 256))
            T_seg = torch.tensor(raw_256.transpose(2,0,1), dtype=torch.float32).unsqueeze(0).to(dev)/255.0
            Mask = (torch.sigmoid(m_seg(t_seg)).squeeze().cpu().numpy() > 0.5).astype(np.uint8)
            P_var_img = torch.sigmoid(m_cause(inp_full)).item()
        Final_var = (0.5 * c_var + 0.5 * p_var_img) * 100
        Area = (mask.sum() / 65536.0) * 100
        Overlay = raw_256.copy(); overlay[mask == 1] = (0, 255, 180)
        Blended = cv2.addWeighted(raw_256, 0.65, overlay, 0.35, 0)
        Image_comparison(img1=raw_256, img2=blended, label1="الصورة الأصلية", label2=f"تحديد الذكاء الاصطناعي ({area:.1f}%)", width=500)
        If p_bleed < 50:
            Cause_en = f"No active bleeding ({p_bleed:.1f}%)."
            St.success(f"نتيجة التنظير: لا يوجد نزف فعال واضح (الثقة: {p_bleed:.1f}%).")
        Else:
            Cause_ar = "نزف دوالي المريء (EVL)" if final_var>=50 else "نزف غير دوالي (إرقاء مزدوج + PPI)"
            Cause_en = f"Confirmed UGIB ({p_bleed:.1f}%), Area: {area:.1f}%, Etiology: {'Variceal' if final_var>=50 else 'Non-Variceal'} ({final_var:.1f}%)."
            St.error(f"تأكيد نزف علوي ({p_bleed:.1f}%) | التشخيص المدمج: {cause_ar} (احتمال الدوالي: {final_var:.1f}%).")
    Pdf_bytes = create_pdf(pt_id, age, sex, gbs, rockall, si, triage_en, cause_en, blended)
    St.download_button("📄 تحميل التقرير الطبي الرسمي (PDF)", data=pdf_bytes, file_name=f"UGIB_Report_{pt_id}.pdf", mime="application/pdf", use_container_width=True)
