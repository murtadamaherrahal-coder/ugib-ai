import os, datetime, gdown, streamlit as st
import torch, timm, cv2, numpy as np
import segmentation_models_pytorch as smp
import plotly.graph_objects as go
from torchvision import transforms
from PIL import Image
from fpdf import FPDF
from streamlit_image_comparison import image_comparison

st.set_page_config(page_title="UGIB AI Pro", page_icon="🩺", layout="wide")

st.markdown("""
<style>
@import url('https://googleapis.com');
html, body, [class*="css"] { font-family: 'Cairo', sans-serif; direction: rtl; text-align: right; }
.stApp { background: linear-gradient(135deg, #090d16 0%, #111927 100%); color: #f8fafc; }
.glass-card {
    background: rgba(255, 255, 255, 0.04); border-radius: 16px; padding: 20px;
    border: 1px solid rgba(0, 245, 212, 0.25); box-shadow: 0 8px 32px rgba(0, 0, 0, 0.35);
    backdrop-filter: blur(10px); margin-bottom: 16px;
}
.hero-title {
    background: linear-gradient(90deg, #00f5d4, #00bbf9); -webkit-background-clip: text;
    -webkit-text-fill-color: transparent; font-size: 2.2rem; font-weight: 700; margin-bottom: 0;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not os.path.exists("unet_drive.pth"):
        gdown.download(id="12SC-NKlSrCSrhj6G3Gne-apQJpfQy-1i", output="unet_drive.pth", quiet=False)
    m1 = timm.create_model('efficientnet_b0', pretrained=False, num_classes=1).to(dev)
    m1.load_state_dict(torch.load('best_gi_bleed_CLEAN.pth', map_location=dev)); m1.eval()
    m2 = smp.UnetPlusPlus(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1).to(dev)
    m2.load_state_dict(torch.load('unet_drive.pth', map_location=dev)); m2.eval()
    m3 = timm.create_model('efficientnet_b0', pretrained=False, num_classes=1).to(dev)
    m3.load_state_dict(torch.load('best_gi_cause_model.pth', map_location=dev)); m3.eval()
    return dev, m1, m2, m3

dev, m_bleed, m_seg, m_cause = load_models()
norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
tf_256 = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor(), norm])
def make_gauge(val, max_v, title, bar_col):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=val, title={'text': title, 'font': {'size': 16, 'color': '#e2e8f0'}},
        number={'font': {'color': '#00f5d4', 'size': 28}},
        gauge={'axis': {'range': [0, max_v], 'tickcolor': '#94a3b8'}, 'bar': {'color': bar_col},
               'bgcolor': 'rgba(255,255,255,0.05)', 'borderwidth': 1, 'bordercolor': '#334155'}
    ))
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', font={'color': 'white'}, height=210, margin=dict(l=20,r=20,t=40,b=10))
    return fig

def create_pdf(pt_id, age, sex, gbs, rockall, si, triage_en, cause_en, img_arr=None):
    pdf = FPDF(); pdf.add_page(); pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "UGIB Clinical Decision Support Report", ln=True, align="C")
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 8, f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')} | ID: {pt_id} | Age: {age} | Sex: {'M' if sex=='ذكر' else 'F'}", ln=True)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, f"GBS: {gbs}/23 | Rockall: {rockall}/7 | Shock Index: {si:.2f}", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 7, f"Triage: {triage_en}\nAssessment: {cause_en}")
    if img_arr is not None:
        Image.fromarray(img_arr).save("temp_res.jpg"); pdf.ln(4); pdf.image("temp_res.jpg", x=55, w=100)
    return bytes(pdf.output())

with st.sidebar:
    st.markdown("### 🏥 حالة منظومة الذكاء الاصطناعي")
    st.success("● كاشف النزف (EfficientNet): نشط")
    st.success("● محدد البؤرة (U-Net++): نشط")
    st.success("● محرك السبب المدمج: نشط")
    st.divider()
    preset = st.selectbox("⚡️ حالات سريرية جاهزة للمحاكاة:", ["إدخال يدوي حر", "حالة 1: دوالي مريء حرجة (صدمة)", "حالة 2: قرحة هضمية (مستقرة)", "حالة 3: خطورة منخفضة"])

d_vals = {"hb": 9.5, "bun": 35.0, "sbp": 95, "hr": 112, "mel": True, "syn": False, "liv": True, "nsaid": False, "plt": 110, "inr": 1.6}
if preset == "حالة 1: دوالي مريء حرجة (صدمة)":
    d_vals = {"hb": 7.8, "bun": 48.0, "sbp": 84, "hr": 128, "mel": True, "syn": True, "liv": True, "nsaid": False, "plt": 65, "inr": 2.1}
elif preset == "حالة 2: قرحة هضمية (مستقرة)":
    d_vals = {"hb": 10.8, "bun": 26.0, "sbp": 118, "hr": 92, "mel": True, "syn": False, "liv": False, "nsaid": True, "plt": 240, "inr": 1.0}
elif preset == "حالة 3: خطورة منخفضة":
    d_vals = {"hb": 13.8, "bun": 14.0, "sbp": 125, "hr": 78, "mel": False, "syn": False, "liv": False, "nsaid": False, "plt": 260, "inr": 1.0}
   st.markdown('<p class="hero-title">🩺 منظومة الذكاء الاصطناعي للنزف الهضمي العلوي (UGIB CDSS)</p>', unsafe_allow_html=True)
st.caption("نظام دعم القرار السريري المتكامل وفق توصيات ESGE / ACG مع الرؤية الحاسوبية متعددة المراحل")

tab1, tab2 = st.tabs(["📋 الفرز الإسعافي والبيانات السريرية", "🔬 مختبر التنظير البصري والتقرير النهائي"])

with tab1:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    pt_id = c1.text_input("رقم ملف المريض", value="PT-2026-01")
    age = c2.number_input("العمر (سنة)", value=55, min_value=1, max_value=120)
    sex = c3.radio("الجنس", ["ذكر", "أنثى"], horizontal=True)
    
    c4, c5, c6, c7 = st.columns(4)
    hb = c4.number_input("الهيموغلوبين Hb", value=d_vals["hb"], step=0.1)
    bun = c5.number_input("اليوريا BUN", value=d_vals["bun"], step=1.0)
    sbp = c6.number_input("الضغط الانقباضي SBP", value=d_vals["sbp"], step=1)
    hr = c7.number_input("النبض HR", value=d_vals["hr"], step=1)

    c8, c9, c10 = st.columns(3)
    plt_cnt = c8.number_input("الصفيحات Platelets", value=d_vals["plt"], step=5)
    inr = c9.number_input("زمن البروثرومبين INR", value=d_vals["inr"], step=0.1)
    comorb = c10.checkbox("أمراض مرافقة كبرى (قلب/كلية)", value=False)

    k1, k2, k3, k4 = st.columns(4)
    melena = k1.checkbox("تغوط زفتي Melena", value=d_vals["mel"])
    syncope = k2.checkbox("إغماء Syncope", value=d_vals["syn"])
    liver = k3.checkbox("تشمع كبد / حبن", value=d_vals["liv"])
    nsaids = k4.checkbox("مسكنات NSAIDs", value=d_vals["nsaid"])
    st.markdown('</div>', unsafe_allow_html=True)

with tab2:
    up_file = st.file_uploader("📸 ارفع صورة التنظير الهضمي العلوي لتفعيل الرؤية الحاسوبية", type=["jpg", "jpeg", "png"])
    run_btn = st.button("🚀 تشغيل التحليل السريري والبصري الشامل", type="primary", use_container_width=True)

if run_btn:
    si = hr / max(1, sbp)
    gbs = (2 if 18.2<=bun<22.4 else 3 if 22.4<=bun<28 else 4 if 28<=bun<70 else 6 if bun>=70 else 0)
    gbs += (1 if (sex=="ذكر" and 12<=hb<13) or (sex=="أنثى" and 10<=hb<12) else 3 if (sex=="ذكر" and 10<=hb<12) else 6 if hb<10 else 0)
    gbs += (1 if 100<=sbp<110 else 2 if 90<=sbp<100 else 3 if sbp<90 else 0) + (1 if hr>=100 else 0) + (1 if melena else 0) + (2 if syncope else 0) + (2 if liver else 0)
    rockall = (1 if 60<=age<80 else 2 if age>=80 else 0) + (2 if sbp<100 else 1 if hr>=100 else 0) + (3 if liver else 2 if comorb else 0)
    c_var = float(np.clip((0.45 if liver else 0) + (0.25 if plt_cnt<150 else 0) + (0.20 if inr>1.3 else 0) - (0.20 if nsaids else 0), 0.05, 0.95))

    st.markdown("### 📊 لوحة المؤشرات السريرية الحية")
    g1, g2, g3 = st.columns(3)
    g1.plotly_chart(make_gauge(gbs, 23, "مقياس GBS للخطورة", "#ef4444" if gbs>=6 else "#f59e0b" if gbs>=2 else "#10b981"), use_container_width=True)
    g2.plotly_chart(make_gauge(rockall, 7, "مقياس Rockall السريري", "#ef4444" if rockall>=4 else "#3b82f6"), use_container_width=True)
    g3.plotly_chart(make_gauge(round(si, 2), 2.0, "مؤشر الصدمة (Shock Index)", "#ef4444" if si>=0.9 else "#10b981"), use_container_width=True)

    if gbs <= 1 and sbp >= 110 and hr < 100:
        triage_ar, triage_en = "خطورة منخفضة: متابعة خارجية حسب توصيات ESGE.", "Low Risk: Outpatient management per ESGE."
        st.success(triage_ar)
    elif sbp < 90 or si >= 1.0:
        triage_ar, triage_en = "خطورة حرجة / صدمة: إنعاش فوري وتنظير عاجل خلال 12 ساعة.", "Critical/Shock: Immediate resuscitation & urgent endoscopy <12h."
        st.error(triage_ar)
    else:
        triage_ar, triage_en = "خطورة متوسطة-عالية: قبول بالمشفى وتنظير باكر خلال 24 ساعة.", "Moderate-High Risk: Inpatient admission & early endoscopy <24h."
        st.warning(triage_ar)

    st.info(f"التقدير السريري قبل التنظير: احتمال منشأ دوالي = {c_var*100:.0f}%." + (" (ابدأ Octreotide ومضاد حيوي وقائي فوراً)." if c_var>=0.5 else "")) 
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

        st.markdown("### 🔍 المقارن التفاعلي لبؤرة النزف (اسحب الخط للمقارنة)")
        image_comparison(img1=raw_256, img2=blended, label1="الصورة الأصلية", label2=f"تحديد الذكاء الاصطناعي ({area:.1f}%)", width=500)

        if p_bleed < 50:
            cause_en = f"No active bleeding ({p_bleed:.1f}%)."
            st.success(f"نتيجة التنظير: لا يوجد نزف فعال واضح (الثقة: {p_bleed:.1f}%).")
        else:
            cause_ar = "نزف دوالي المريء (EVL)" if final_var>=50 else "نزف غير دوالي (إرقاء مزدوج + PPI)"
            cause_en = f"Confirmed UGIB ({p_bleed:.1f}%), Area: {area:.1f}%, Etiology: {'Variceal' if final_var>=50 else 'Non-Variceal'} ({final_var:.1f}%)."
            st.error(f"تأكيد نزف علوي ({p_bleed:.1f}%) | التشخيص المدمج: {cause_ar} (احتمال الدوالي: {final_var:.1f}%).")

    pdf_bytes = create_pdf(pt_id, age, sex, gbs, rockall, si, triage_en, cause_en, blended)
    st.download_button("📄 تحميل التقرير الطبي الرسمي (PDF)", data=pdf_bytes, file_name=f"UGIB_Report_{pt_id}.pdf", mime="application/pdf", use_container_width=True)
