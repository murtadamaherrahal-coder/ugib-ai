import os
import streamlit as st
import torch, timm, cv2, numpy as np
import segmentation_models_pytorch as smp
from torchvision import transforms
from PIL import Image

st.set_page_config(page_title="UGIB Medical AI", layout="wide")
st.title("نظام الذكاء الاصطناعي الطبي للنزف الهضمي العلوي (UGIB CDSS)")

@st.cache_resource
def load_models():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not os.path.exists("best_gi_unet_model_v2.pth"):
        u = "https://github" + ".com/murtadamaherrahal-coder/ugib-ai/releases/download/v1.0/best_gi_unet_model.pth"
        torch.hub.download_url_to_file(u, "best_gi_unet_model_v2.pth")
    m1 = timm.create_model('efficientnet_b0', pretrained=False, num_classes=1).to(dev)
    m1.load_state_dict(torch.load('best_gi_bleed_CLEAN.pth', map_location=dev, weights_only=False)); m1.eval()
    m2 = smp.UnetPlusPlus(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1).to(dev)
    m2.load_state_dict(torch.load('best_gi_unet_model_v2.pth', map_location=dev, weights_only=False)); m2.eval()
    m3 = timm.create_model('efficientnet_b0', pretrained=False, num_classes=1).to(dev)
    m3.load_state_dict(torch.load('best_gi_cause_model.pth', map_location=dev, weights_only=False)); m3.eval()
    return dev, m1, m2, m3

dev, m_bleed, m_seg, m_cause = load_models()
norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
tf_256 = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor(), norm])
col1, col2 = st.columns([1, 1.2])
with col1:
    st.subheader("1. البيانات السريرية والمخبرية (الإسعاف)")
    sex = st.radio("الجنس", ["ذكر", "أنثى"], horizontal=True)
    hb = st.number_input("الهيموغلوبين Hb (g/dL)", value=9.5, step=0.1)
    bun = st.number_input("اليوريا BUN (mg/dL)", value=35.0, step=1.0)
    sbp = st.number_input("الضغط الانقباضي SBP (mmHg)", value=95, step=1)
    hr = st.number_input("النبض HR (bpm)", value=112, step=1)
    melena = st.checkbox("تغوط زفتي (Melena)", value=True)
    syncope = st.checkbox("إغماء (Syncope)", value=False)
    liver = st.checkbox("سوابق مرض كبدي / تشمع / حبن", value=True)
    nsaids = st.checkbox("استخدام مسكنات NSAIDs / أسبرين", value=False)
    plt_cnt = st.number_input("الصفيحات الدموية Platelets (x10^3)", value=110, step=5)
    inr = st.number_input("زمن البروثرومبين INR", value=1.6, step=0.1)

with col2:
    st.subheader("2. صورة التنظير الهضمي العلوي")
    up_file = st.file_uploader("ارفع صورة التنظير (اختياري قبل التنظير)", type=["jpg", "jpeg", "png"])
    run_btn = st.button("تشخيص الحالة وتوليد التوصيات", type="primary", use_container_width=True)

if run_btn:
    gbs = (2 if 18.2<=bun<22.4 else 3 if 22.4<=bun<28 else 4 if 28<=bun<70 else 6 if bun>=70 else 0)
    gbs += (1 if (sex=="ذكر" and 12<=hb<13) or (sex=="أنثى" and 10<=hb<12) else 3 if (sex=="ذكر" and 10<=hb<12) else 6 if hb<10 else 0)
    gbs += (1 if 100<=sbp<110 else 2 if 90<=sbp<100 else 3 if sbp<90 else 0) + (1 if hr>=100 else 0) + (1 if melena else 0) + (2 if syncope else 0) + (2 if liver else 0)
    c_var = float(np.clip((0.45 if liver else 0) + (0.25 if plt_cnt<150 else 0) + (0.20 if inr>1.3 else 0) - (0.20 if nsaids else 0), 0.05, 0.95))

    st.divider()
    st.subheader("التقرير السريري والتوصيات العالمية (ESGE / ACG)")
    if gbs <= 1 and sbp >= 110 and hr < 100:
        st.success(f"خطورة منخفضة (GBS = {gbs}): احتمال النزف الفعال منخفض. متابعة خارجية.")
    elif sbp < 90 or hr > 110:
        st.error(f"خطورة حرجة / صدمة (GBS = {gbs}): إنعاش فوري وتنظير عاجل خلال 12 ساعة.")
    else:
        st.warning(f"خطورة متوسطة إلى عالية (GBS = {gbs}): قبول بالمشفى وتنظير باكر خلال 24 ساعة.")

    st.info(f"التقدير السريري قبل التنظير: احتمال منشأ دوالي = {c_var*100:.0f}%." + (" (ابدأ Octreotide ومضاد حيوي وقائي فوراً)." if c_var>=0.5 else ""))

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
        overlay[mask == 1] = (0, 255, 0)
        blended = cv2.addWeighted(raw_256, 0.7, overlay, 0.3, 0)

        c_a, c_b = st.columns(2)
        c_a.image(endo_img, caption="صورة التنظير الأصلية", use_container_width=True)
        c_b.image(blended, caption=f"تحديد بؤرة النزف (المساحة: {area:.1f}%)", use_container_width=True)

        if p_bleed < 50:
            st.success(f"نتيجة التنظير: لا يوجد نزف فعال واضح (ثقة النزف: {p_bleed:.1f}%).")
        else:
            cause = "نزف دوالي المريء (EVL)" if final_var>=50 else "نزف غير دوالي (إرقاء مزدوج + PPI)"
            st.error(f"تأكيد نزف علوي (الثقة: {p_bleed:.1f}%) | التشخيص المدمج: {cause} (احتمال الدوالي: {final_var:.1f}%).")
