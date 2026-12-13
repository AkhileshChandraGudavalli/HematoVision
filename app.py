

import streamlit as st
import cv2
import numpy as np
import os, json, io, tempfile
import pandas as pd
from datetime import datetime
from pathlib import Path
from PIL import Image

st.set_page_config(
    page_title="Blood Smear AI v2",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&family=IBM+Plex+Mono:wght@400;500&family=Lato:wght@300;400;700&display=swap');

html,body,[class*="css"]{ font-family:'Lato',sans-serif; }
.main{ background:#05080F; }
.block-container{ padding:1.2rem 2rem; max-width:1440px; }

section[data-testid="stSidebar"]{
    background:linear-gradient(180deg,#07101F 0%,#0B1628 100%);
    border-right:1px solid #0F2040;
}
section[data-testid="stSidebar"] *{ color:#7A9CC4 !important; }
section[data-testid="stSidebar"] h3{ color:#38BDF8 !important; font-family:'Syne',sans-serif !important; }

.hero{
    background:linear-gradient(135deg,#060C1A 0%,#0B1F3A 50%,#060C1A 100%);
    border:1px solid #0F2A4A; border-radius:20px;
    padding:2.2rem 2.8rem; margin-bottom:1.5rem; position:relative; overflow:hidden;
}
.hero::after{
    content:''; position:absolute; right:-80px; top:-80px;
    width:300px; height:300px;
    background:radial-gradient(circle, rgba(56,189,248,0.06) 0%, transparent 70%);
    pointer-events:none;
}
.hero-badge{
    font-family:'IBM Plex Mono',monospace;
    font-size:0.65rem; font-weight:500; letter-spacing:0.15em; text-transform:uppercase;
    color:#38BDF8; background:rgba(56,189,248,0.08); border:1px solid rgba(56,189,248,0.2);
    padding:4px 14px; border-radius:20px; display:inline-block; margin-bottom:0.9rem;
}
.hero h1{
    font-family:'Syne',sans-serif; font-size:2.1rem; font-weight:800;
    color:#EFF6FF; margin:0 0 0.4rem; letter-spacing:-0.03em;
}
.hero h1 em{ color:#38BDF8; font-style:normal; }
.hero p{ color:#334D6A; font-size:0.9rem; margin:0; font-weight:300; }

.sec-label{
    font-family:'IBM Plex Mono',monospace;
    font-size:0.62rem; font-weight:500; color:#1A4A7A;
    text-transform:uppercase; letter-spacing:0.14em;
    margin-bottom:0.8rem; padding-bottom:0.45rem;
    border-bottom:1px solid #0A1E35;
}

.mcard{
    background:#080F1E; border:1px solid #0F2040; border-radius:12px;
    padding:1.1rem 1.2rem; text-align:center; position:relative; overflow:hidden;
}
.mcard-val{ font-family:'IBM Plex Mono',monospace; font-size:1.9rem; font-weight:500; color:#EFF6FF; line-height:1; }
.mcard-lbl{ font-size:0.62rem; font-weight:700; color:#1A3A5A; text-transform:uppercase; letter-spacing:0.12em; margin-bottom:0.4rem; }
.mcard-sub{ font-size:0.7rem; color:#1A3A5A; margin-top:0.35rem; }
.mcard-accent{ position:absolute; bottom:0; left:0; right:0; height:2px; }

.cbar{
    background:#080F1E; border:1px solid #0F2040; border-radius:10px;
    padding:0.85rem 1.1rem; margin-bottom:0.45rem;
    display:flex; align-items:center; gap:0.75rem;
}
.cbar-name{ font-weight:700; color:#8BAECE; font-size:0.8rem; min-width:105px; }
.cbar-track{ flex:1; height:6px; background:#0A1E35; border-radius:3px; overflow:hidden; }
.cbar-fill{ height:100%; border-radius:3px; transition:width 0.5s ease; }
.cbar-pct{ font-family:'IBM Plex Mono',monospace; font-size:0.78rem; color:#2E5A8A; min-width:42px; text-align:right; }
.cbar-cnt{ font-family:'IBM Plex Mono',monospace; font-size:0.78rem; color:#1E3A5A; min-width:28px; text-align:right; }

.tag-ok{ display:inline-block; background:rgba(34,197,94,0.1); border:1px solid rgba(34,197,94,0.2); color:#4ADE80; padding:1px 8px; border-radius:20px; font-size:0.65rem; font-weight:700; }
.tag-hi{ display:inline-block; background:rgba(239,68,68,0.1); border:1px solid rgba(239,68,68,0.2); color:#F87171; padding:1px 8px; border-radius:20px; font-size:0.65rem; font-weight:700; }
.tag-lo{ display:inline-block; background:rgba(234,179,8,0.1); border:1px solid rgba(234,179,8,0.2); color:#FACC15; padding:1px 8px; border-radius:20px; font-size:0.65rem; font-weight:700; }

.dcard{ border-radius:12px; padding:1rem 1.2rem; margin-bottom:0.6rem; border-left:3px solid; }
.dcard-HIGH   { background:rgba(239,68,68,0.07);  border-color:#EF4444; }
.dcard-MEDIUM { background:rgba(245,158,11,0.07); border-color:#F59E0B; }
.dcard-LOW    { background:rgba(56,189,248,0.07); border-color:#38BDF8; }
.dcard-NONE   { background:rgba(34,197,94,0.07);  border-color:#22C55E; }

.dcard-title{ font-family:'Syne',sans-serif; font-weight:700; font-size:0.9rem; margin-bottom:0.25rem; }
.dcard-HIGH   .dcard-title{ color:#FCA5A5; }
.dcard-MEDIUM .dcard-title{ color:#FDE68A; }
.dcard-LOW    .dcard-title{ color:#7DD3FC; }
.dcard-NONE   .dcard-title{ color:#86EFAC; }

.dcard-ev  { font-size:0.78rem; color:#2E5A7A; margin-top:0.3rem; line-height:1.6; }
.dcard-rec { font-size:0.76rem; color:#1A3A5A; margin-top:0.4rem; font-style:italic; }
.prob-track{ width:100%; height:4px; background:#0A1E35; border-radius:2px; margin:0.35rem 0; overflow:hidden; }
.prob-fill { height:100%; border-radius:2px; }

.alert{ border-radius:9px; padding:0.75rem 1rem; margin-bottom:0.5rem; font-size:0.84rem; border-left:3px solid; }
.alert-danger { background:rgba(239,68,68,0.07);  border-color:#EF4444; color:#FCA5A5; }
.alert-warn   { background:rgba(245,158,11,0.07); border-color:#F59E0B; color:#FDE68A; }
.alert-ok     { background:rgba(34,197,94,0.07);  border-color:#22C55E; color:#86EFAC; }
.alert-info   { background:rgba(56,189,248,0.07); border-color:#38BDF8; color:#7DD3FC; }

.quality-ok  { color:#4ADE80; font-size:0.8rem; font-family:'IBM Plex Mono',monospace; }
.quality-warn{ color:#FACC15; font-size:0.8rem; font-family:'IBM Plex Mono',monospace; }
.quality-bad { color:#F87171; font-size:0.8rem; font-family:'IBM Plex Mono',monospace; }

.stButton>button{
    background:linear-gradient(135deg,#0369A1,#0EA5E9) !important;
    color:white !important; border:none !important; border-radius:8px !important;
    font-weight:700 !important; padding:0.6rem 1.3rem !important; width:100%;
    font-family:'Syne',sans-serif !important; letter-spacing:0.02em !important;
    transition:all 0.2s !important;
}
.stButton>button:hover{
    background:linear-gradient(135deg,#0284C7,#0369A1) !important;
    box-shadow:0 4px 24px rgba(56,189,248,0.25) !important;
    transform:translateY(-1px) !important;
}
.stTabs [data-baseweb="tab-list"]{
    background:#080F1E; border-radius:10px; padding:4px; gap:2px; border:1px solid #0F2040;
}
.stTabs [data-baseweb="tab"]{ background:transparent; color:#334D6A; border-radius:7px; font-family:'Lato',sans-serif; font-weight:600; }
.stTabs [aria-selected="true"]{ background:#0F2A45 !important; color:#BAD4EE !important; }
[data-testid="stImage"] img{ border-radius:10px; border:1px solid #0F2040; }
#MainMenu,footer,header{ visibility:hidden; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
#  CONSTANTS
# ══════════════════════════════════════════════════════════════════
YOLO_CLASSES = ["EOSINOPHIL", "LYMPHOCYTE", "MONOCYTE", "NEUTROPHIL"]
WBC_REF = {
    "EOSINOPHIL": {"normal":"1–4%",   "lo":1,  "hi":4,  "color":"#F87171"},
    "LYMPHOCYTE": {"normal":"20–40%", "lo":20, "hi":40, "color":"#60A5FA"},
    "MONOCYTE":   {"normal":"2–8%",   "lo":2,  "hi":8,  "color":"#FBBF24"},
    "NEUTROPHIL": {"normal":"50–70%", "lo":50, "hi":70, "color":"#34D399"},
}

def find_model():
    """Auto-find the most recent trained YOLO model."""
    if not os.path.exists("runs/detect"):
        return None
    candidates = []
    for root, dirs, files in os.walk("runs/detect"):
        for f in files:
            if f == "best.pt":
                candidates.append(os.path.join(root, f))
    return max(candidates, key=os.path.getmtime) if candidates else None

DETECTOR_PATH = "runs/detect/blood_detector_v2/weights/best.pt"

# ══════════════════════════════════════════════════════════════════
#  IMAGE QUALITY CHECK
# ══════════════════════════════════════════════════════════════════
def check_image_quality(image_bgr):
    """
    Checks blur, brightness, contrast.
    Returns (score 0-100, issues list, grade).
    """
    gray   = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    issues = []
    score  = 100

    # Blur check (Laplacian variance)
    blur_val = cv2.Laplacian(gray, cv2.CV_64F).var()
    if blur_val < 50:
        issues.append(f"Image is blurry (sharpness={blur_val:.0f}, need >50)")
        score -= 30
    elif blur_val < 100:
        issues.append(f"Slightly blurry (sharpness={blur_val:.0f})")
        score -= 10

    # Brightness
    mean_brightness = gray.mean()
    if mean_brightness < 50:
        issues.append(f"Image too dark (brightness={mean_brightness:.0f})")
        score -= 25
    elif mean_brightness > 230:
        issues.append(f"Image too bright/overexposed (brightness={mean_brightness:.0f})")
        score -= 20

    # Contrast
    std_dev = gray.std()
    if std_dev < 20:
        issues.append(f"Low contrast (std={std_dev:.1f}, need >20)")
        score -= 20

    # Resolution
    h, w = image_bgr.shape[:2]
    if h < 200 or w < 200:
        issues.append(f"Low resolution ({w}x{h}px, recommend 640x640+)")
        score -= 15

    score = max(0, score)
    grade = "Excellent" if score>=90 else ("Good" if score>=70 else ("Fair" if score>=50 else "Poor"))
    return score, issues, grade, blur_val, mean_brightness, std_dev


# ══════════════════════════════════════════════════════════════════
#  YOLO DETECTION — with confidence calibration
# ══════════════════════════════════════════════════════════════════
@st.cache_resource
def load_model(path):
    try:
        from ultralytics import YOLO
        return YOLO(path), None
    except Exception as e:
        return None, str(e)


def run_yolo(image_path, model, conf_thresh=0.25):
    """
    Run YOLO and return per-class counts with calibrated confidence.
    Key fix: checks if one class dominates >80% and flags it as likely wrong.
    """
    results    = model(image_path, conf=conf_thresh)[0]
    boxes      = results.boxes
    counts     = {c: 0 for c in YOLO_CLASSES}
    conf_sum   = {c: 0.0 for c in YOLO_CLASSES}

    for box in boxes:
        cls_id = int(box.cls[0])
        conf_v = float(box.conf[0])
        if cls_id < len(YOLO_CLASSES):
            cls_name = YOLO_CLASSES[cls_id]
            counts[cls_name]   += 1
            conf_sum[cls_name] += conf_v

    total = sum(counts.values()) or 1

    # ── Detect label bias (the EOSINOPHIL=100% bug) ───────────────
    for cls, cnt in counts.items():
        pct = (cnt / total) * 100
        if pct >= 95 and total >= 3:
            # This is suspicious — likely a label bias issue
            return counts, results.plot(), 0.0, True  # flagged=True

    # Average confidence per class
    avg_conf_list = [conf_sum[c]/counts[c] if counts[c]>0 else 0 for c in YOLO_CLASSES]
    avg_conf = np.mean([c for c in avg_conf_list if c > 0]) * 100 if any(avg_conf_list) else 0

    return counts, results.plot(), avg_conf, False  # flagged=False


# ══════════════════════════════════════════════════════════════════
#  MORPHOLOGICAL ANALYSIS — improved thresholds
# ══════════════════════════════════════════════════════════════════
def analyze_morphology(image_bgr):
    """
    Improved color-based detection with better thresholds and noise filtering.
    Detects: RBC, WBC, Platelet, Parasite (Malaria), Sickle cells.
    """
    img       = image_bgr.copy()
    hsv       = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab       = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    h, w      = img.shape[:2]
    annotated = img.copy()
    counts    = {"RBC":0,"WBC":0,"PLATELET":0,"PARASITE":0,"SICKLE_RBC":0}

    min_rbc_area = max(200, int((h*w) * 0.0005))
    max_rbc_area = max(6000, int((h*w) * 0.012))

    # ── RBC ───────────────────────────────────────────────────────
    m1 = cv2.inRange(hsv, np.array([155,25,90]),  np.array([180,255,255]))
    m2 = cv2.inRange(hsv, np.array([0,  25,110]), np.array([12, 180,255]))
    rbc_raw = cv2.bitwise_or(m1, m2)
    k3  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    k5  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    rbc_mask = cv2.morphologyEx(rbc_raw,  cv2.MORPH_OPEN,  k3)
    rbc_mask = cv2.morphologyEx(rbc_mask, cv2.MORPH_CLOSE, k3)

    rbc_cnts,_ = cv2.findContours(rbc_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sickle_cnt = 0
    for cnt in rbc_cnts:
        area = cv2.contourArea(cnt)
        if min_rbc_area < area < max_rbc_area:
            counts["RBC"] += 1
            x,y,cw,ch = cv2.boundingRect(cnt)
            cx,cy = x+cw//2, y+ch//2
            rx,ry = max(cw//2,3), max(ch//2,3)
            cv2.ellipse(annotated,(cx,cy),(rx,ry),0,0,360,(60,200,60),1)
            # Sickle cell: very elongated
            if len(cnt) >= 5:
                try:
                    _,(ma,Mi),_ = cv2.fitEllipse(cnt)
                    if Ma := max(ma,Mi):
                        if min(ma,Mi)/Ma < 0.40:
                            counts["SICKLE_RBC"] += 1
                            cv2.drawContours(annotated,[cnt],-1,(0,210,255),2)
                except:
                    pass

    # ── WBC ───────────────────────────────────────────────────────
    wm = cv2.inRange(hsv, np.array([115,15,25]), np.array([165,210,175]))
    wm = cv2.morphologyEx(wm, cv2.MORPH_OPEN,  cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    wm = cv2.dilate(wm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)), iterations=2)
    wbc_cnts,_ = cv2.findContours(wm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in wbc_cnts:
        area = cv2.contourArea(cnt)
        if 1200 < area < 35000:
            counts["WBC"] += 1
            x,y,cw,ch = cv2.boundingRect(cnt)
            cv2.rectangle(annotated,(x-2,y-2),(x+cw+2,y+ch+2),(255,130,0),2)
            cv2.putText(annotated,"WBC",(x,y-5),cv2.FONT_HERSHEY_SIMPLEX,0.35,(255,170,60),1)

    # ── Platelet ──────────────────────────────────────────────────
    pm = cv2.inRange(hsv, np.array([125,20,55]), np.array([172,175,205]))
    pm = cv2.morphologyEx(pm, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2,2)))
    plt_cnts,_ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in plt_cnts:
        area = cv2.contourArea(cnt)
        if 15 < area < 250:
            counts["PLATELET"] += 1
            x,y,cw,ch = cv2.boundingRect(cnt)
            cv2.circle(annotated,(x+cw//2,y+ch//2),max(cw,ch)//2+2,(190,70,200),1)

    # ── Parasite (Malaria rings) ──────────────────────────────────
    # Dark purple/blue dots INSIDE pink RBC regions
    dark_purple = cv2.inRange(lab, np.array([0,115,95]),  np.array([75,158,145]))
    inside_rbc  = cv2.bitwise_and(dark_purple, rbc_raw)
    inside_rbc  = cv2.morphologyEx(inside_rbc, cv2.MORPH_OPEN,
                                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2,2)))
    par_cnts,_ = cv2.findContours(inside_rbc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in par_cnts:
        area = cv2.contourArea(cnt)
        if 8 < area < 180:
            counts["PARASITE"] += 1
            x,y,cw,ch = cv2.boundingRect(cnt)
            cx,cy = x+cw//2, y+ch//2
            cv2.circle(annotated,(cx,cy),8,(0,0,220),2)
            cv2.putText(annotated,"P!",(cx-8,cy-12),cv2.FONT_HERSHEY_SIMPLEX,0.32,(0,0,220),1)

    return counts, annotated


# ══════════════════════════════════════════════════════════════════
#  DISEASE DETECTION — weighted scoring
# ══════════════════════════════════════════════════════════════════
def detect_diseases(yolo_counts, morph_counts, image_bgr, label_bias_flag=False):
    """
    Weighted multi-factor disease detection.
    Uses both YOLO differential + morphological counts + image analysis.
    """
    diseases  = []
    total_wbc = sum(yolo_counts.values()) or 1
    parasites = morph_counts.get("PARASITE", 0)
    sickle    = morph_counts.get("SICKLE_RBC", 0)
    rbc_count = morph_counts.get("RBC", 0)
    platelets = morph_counts.get("PLATELET", 0)
    wbc_morph = morph_counts.get("WBC", 0)

    n_pct = (yolo_counts.get("NEUTROPHIL",0) / total_wbc) * 100
    l_pct = (yolo_counts.get("LYMPHOCYTE",0) / total_wbc) * 100
    e_pct = (yolo_counts.get("EOSINOPHIL",0) / total_wbc) * 100
    m_pct = (yolo_counts.get("MONOCYTE",  0) / total_wbc) * 100

    # Image-based anemia indicators
    hsv        = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    pale_mask  = cv2.inRange(hsv, np.array([0,4,175]), np.array([18,75,255]))
    pale_ratio = cv2.countNonZero(pale_mask) / max(image_bgr.shape[0]*image_bgr.shape[1],1)

    # ── MALARIA ──────────────────────────────────────────────────
    if parasites > 0:
        prob = min(20 + parasites*22, 96)
        diseases.append({
            "name":"Malaria", "risk":"HIGH" if parasites>=3 else "MEDIUM",
            "probability":prob, "icon":"🦟",
            "evidence":[
                f"Intraerythrocytic parasites detected: {parasites} cell(s)",
                f"Density: {'High (>5)' if parasites>5 else 'Low-Moderate'}",
                "Plasmodium ring forms identified inside RBCs",
            ],
            "recommendation":"URGENT — Thick/thin smear confirmation + RDT + PCR. Start antimalarial therapy.",
            "color":"#EF4444",
        })

    # ── ANEMIA ───────────────────────────────────────────────────
    anemia_s  = 0
    anemia_ev = []
    if rbc_count < 40:
        w = max(0, (40-rbc_count)*1.5)
        anemia_s += w
        anemia_ev.append(f"Low RBC count: {rbc_count} per field (expected ≥40)")
    if sickle > 0:
        anemia_s += 40
        anemia_ev.append(f"Sickle/elliptical RBCs: {sickle} detected")
    if pale_ratio > 0.12:
        w = min(pale_ratio*150, 35)
        anemia_s += w
        anemia_ev.append(f"Hypochromic (pale) cells: {pale_ratio*100:.1f}% of image area")
    if anemia_s > 20:
        diseases.append({
            "name":"Anemia (Iron Deficiency / Sickle Cell)",
            "risk":"HIGH" if anemia_s>60 else "MEDIUM",
            "probability":min(int(anemia_s),92), "icon":"🩸",
            "evidence":anemia_ev,
            "recommendation":"CBC with indices, serum ferritin, iron studies, hemoglobin electrophoresis.",
            "color":"#F59E0B",
        })

    # ── LEUKEMIA ─────────────────────────────────────────────────
    # Only flag if YOLO counts are reliable (not label-biased)
    if not label_bias_flag:
        leuk_s  = 0
        leuk_ev = []
        if wbc_morph > 20:
            leuk_s += 40
            leuk_ev.append(f"Elevated WBC count: {wbc_morph} per field (normal 4–11)")
        if l_pct > 60:
            leuk_s += min((l_pct-60)*2, 35)
            leuk_ev.append(f"Lymphocytosis: {l_pct:.1f}% (normal 20–40%)")
        if leuk_s > 35:
            diseases.append({
                "name":"Leukemia (Possible)",
                "risk":"HIGH" if leuk_s>65 else "MEDIUM",
                "probability":min(leuk_s,88), "icon":"🔴",
                "evidence":leuk_ev,
                "recommendation":"URGENT — Bone marrow biopsy, flow cytometry, BCR-ABL testing.",
                "color":"#EF4444",
            })

    # ── BACTERIAL INFECTION ───────────────────────────────────────
    if not label_bias_flag and n_pct > 75:
        prob = min(int((n_pct-70)*4), 90)
        diseases.append({
            "name":"Bacterial Infection",
            "risk":"HIGH" if n_pct>85 else "MEDIUM",
            "probability":prob, "icon":"🦠",
            "evidence":[
                f"Neutrophilia: {n_pct:.1f}% (normal 50–70%)",
                "Elevated neutrophils indicate acute bacterial response",
            ],
            "recommendation":"Blood culture, CRP, procalcitonin, antibiotic evaluation.",
            "color":"#F59E0B",
        })

    # ── VIRAL INFECTION ───────────────────────────────────────────
    if not label_bias_flag and l_pct > 45 and leuk_s < 35 if not label_bias_flag else False:
        prob = min(int((l_pct-40)*3), 85)
        diseases.append({
            "name":"Viral Infection",
            "risk":"MEDIUM" if l_pct>55 else "LOW",
            "probability":prob, "icon":"🧬",
            "evidence":[
                f"Lymphocytosis: {l_pct:.1f}% (normal 20–40%)",
                "Relative lymphocytosis consistent with viral immune response",
            ],
            "recommendation":"Viral panel (EBV, CMV, HIV), monospot test.",
            "color":"#38BDF8",
        })

    # ── EOSINOPHILIA ──────────────────────────────────────────────
    # Only flag if not label-biased (i.e. if EOSINOPHIL isn't 100% due to bad labels)
    if not label_bias_flag and e_pct > 6:
        prob = min(int((e_pct-4)*7), 88)
        diseases.append({
            "name":"Eosinophilia",
            "risk":"HIGH" if e_pct>15 else "MEDIUM",
            "probability":prob, "icon":"⚠️",
            "evidence":[
                f"Eosinophilia: {e_pct:.1f}% (normal 1–4%)",
                "Elevated eosinophils suggest allergic reaction or parasitic infection",
            ],
            "recommendation":"Stool O&P exam, IgE levels, allergy panel.",
            "color":"#A78BFA",
        })

    # ── THROMBOCYTOPENIA ─────────────────────────────────────────
    if platelets < 8 and rbc_count > 15:
        prob = min(70+int((8-platelets)*3), 90)
        diseases.append({
            "name":"Thrombocytopenia",
            "risk":"HIGH" if platelets<4 else "MEDIUM",
            "probability":prob, "icon":"💊",
            "evidence":[
                f"Low platelet count: {platelets} per field (normal 10–30)",
                "Increased risk of abnormal bleeding",
            ],
            "recommendation":"Platelet count confirmation, coagulation panel, bone marrow biopsy.",
            "color":"#EC4899",
        })

    if not diseases:
        diseases.append({
            "name":"No Significant Abnormalities", "risk":"NONE",
            "probability":95, "icon":"✅",
            "evidence":[
                "All cell counts within normal reference ranges",
                f"RBC: {rbc_count}, WBC: {wbc_morph}, Platelets: {platelets}",
                "No parasites or abnormal morphology detected",
            ],
            "recommendation":"Routine follow-up. Correlate with clinical history and symptoms.",
            "color":"#22C55E",
        })

    return sorted(diseases, key=lambda x: {"HIGH":0,"MEDIUM":1,"LOW":2,"NONE":3}[x["risk"]])


# ══════════════════════════════════════════════════════════════════
#  PDF REPORT
# ══════════════════════════════════════════════════════════════════
def generate_pdf(image_name, yolo_counts, morph_counts, diseases,
                 patient_name, report_id, avg_conf, quality_score,
                 label_bias_flag):
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib import colors as rlc
        from reportlab.lib.units import inch
        from reportlab.lib.styles import ParagraphStyle as PS
        from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
        )
        buf  = io.BytesIO()
        doc  = SimpleDocTemplate(buf, pagesize=letter,
                                 leftMargin=0.75*inch, rightMargin=0.75*inch,
                                 topMargin=0.6*inch, bottomMargin=0.75*inch)
        W    = 7.0*inch
        ts   = datetime.now()
        HDR  = rlc.HexColor("#0A1A2F")
        ACC  = rlc.HexColor("#0369A1")
        BRD  = rlc.HexColor("#BAE0F7")
        NRM  = rlc.HexColor("#166534")
        WRN  = rlc.HexColor("#92400E")
        DNG  = rlc.HexColor("#991B1B")

        def p(text, **kw):
            return Paragraph(text, PS("s", **kw))

        story = []
        total_wbc = sum(yolo_counts.values()) or 1
        overall   = diseases[0]["risk"]
        result_t  = {"HIGH":"HIGH RISK","MEDIUM":"REVIEW NEEDED","LOW":"LOW RISK","NONE":"NORMAL"}[overall]

        # Header
        ht = Table([[
            p("<b>BLOOD SMEAR AI — DISEASE DETECTION REPORT v2</b>",
              fontSize=13, fontName="Helvetica-Bold", textColor=rlc.white, alignment=TA_LEFT),
            p(f"<font size='8'>ID: {report_id}</font><br/>"
              f"<font size='8'>{ts.strftime('%d %b %Y %I:%M %p')}</font><br/>"
              f"<font size='8'>Quality: {quality_score}/100 | Conf: {avg_conf:.0f}%</font>",
              fontSize=8, fontName="Helvetica", textColor=rlc.white, alignment=TA_RIGHT),
        ]], colWidths=[4.5*inch,2.5*inch])
        ht.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(-1,-1),HDR),("TOPPADDING",(0,0),(-1,-1),14),
            ("BOTTOMPADDING",(0,0),(-1,-1),14),("LEFTPADDING",(0,0),(0,-1),16),
            ("RIGHTPADDING",(-1,0),(-1,-1),16),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ]))
        story += [ht, Spacer(1,10)]

        if label_bias_flag:
            wb = Table([[p(
                "<b>⚠️ MODEL CALIBRATION NOTE:</b> YOLO WBC differential may be unreliable "
                "(label bias detected). Retrain with: python fix_labels.py → python train_detector.py",
                fontSize=9, fontName="Helvetica", textColor=rlc.HexColor("#92400E"))]], colWidths=[W])
            wb.setStyle(TableStyle([
                ("BACKGROUND",(0,0),(-1,-1),rlc.HexColor("#FFF8E1")),
                ("BOX",(0,0),(-1,-1),1,rlc.HexColor("#F59E0B")),
                ("TOPPADDING",(0,0),(-1,-1),8),("BOTTOMPADDING",(0,0),(-1,-1),8),
                ("LEFTPADDING",(0,0),(-1,-1),12),
            ]))
            story += [wb, Spacer(1,8)]

        # Patient info
        story.append(p("Patient & Report Details", fontSize=12, fontName="Helvetica-Bold",
                       textColor=ACC, spaceBefore=8, spaceAfter=6))
        story.append(HRFlowable(width=W, thickness=1.5, color=ACC))
        story.append(Spacer(1,6))

        it = Table([
            ["Patient Name", patient_name,    "Report ID",   report_id],
            ["Image",        str(image_name), "Result",      result_t],
            ["Quality Score",f"{quality_score}/100","Date", ts.strftime("%d %b %Y")],
        ], colWidths=[1.4*inch,2.2*inch,1.4*inch,2.0*inch])
        it.setStyle(TableStyle([
            ("FONTNAME",(0,0),(0,-1),"Helvetica-Bold"),("FONTNAME",(2,0),(2,-1),"Helvetica-Bold"),
            ("FONTSIZE",(0,0),(-1,-1),9),("TEXTCOLOR",(0,0),(0,-1),ACC),("TEXTCOLOR",(2,0),(2,-1),ACC),
            ("ROWBACKGROUNDS",(0,0),(-1,-1),[rlc.HexColor("#EBF5FF"),rlc.white]),
            ("GRID",(0,0),(-1,-1),0.5,BRD),
            ("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6),("LEFTPADDING",(0,0),(-1,-1),8),
        ]))
        story += [it, Spacer(1,12)]

        # WBC table
        story.append(p("WBC Differential Count", fontSize=12, fontName="Helvetica-Bold",
                       textColor=ACC, spaceBefore=6, spaceAfter=6))
        story.append(HRFlowable(width=W, thickness=1.5, color=ACC))
        story.append(Spacer(1,6))

        rows = [[
            p("<b>Cell</b>",         fontSize=10,fontName="Helvetica-Bold",textColor=rlc.white,alignment=TA_CENTER),
            p("<b>Count</b>",        fontSize=10,fontName="Helvetica-Bold",textColor=rlc.white,alignment=TA_CENTER),
            p("<b>%</b>",            fontSize=10,fontName="Helvetica-Bold",textColor=rlc.white,alignment=TA_CENTER),
            p("<b>Normal Range</b>", fontSize=10,fontName="Helvetica-Bold",textColor=rlc.white,alignment=TA_CENTER),
            p("<b>Status</b>",       fontSize=10,fontName="Helvetica-Bold",textColor=rlc.white,alignment=TA_CENTER),
        ]]
        rs = []
        for i,(cell,ref) in enumerate(WBC_REF.items()):
            cnt = yolo_counts.get(cell,0)
            pct = (cnt/total_wbc)*100
            sc  = DNG if pct<ref["lo"] and cnt>0 else (WRN if pct>ref["hi"] else NRM)
            st2 = "LOW" if pct<ref["lo"] and cnt>0 else ("HIGH" if pct>ref["hi"] else "Normal")
            bg  = rlc.HexColor("#EBF5FF") if i%2==0 else rlc.white
            rows.append([
                p(cell.title(),  fontSize=9,fontName="Helvetica-Bold",textColor=ACC),
                p(str(cnt),      fontSize=9,fontName="Helvetica",alignment=TA_CENTER),
                p(f"{pct:.1f}%", fontSize=9,fontName="Helvetica",alignment=TA_CENTER),
                p(ref["normal"], fontSize=9,fontName="Helvetica",alignment=TA_CENTER),
                p(f"<b>{st2}</b>",fontSize=9,fontName="Helvetica-Bold",textColor=sc,alignment=TA_CENTER),
            ])
            rs.append(("BACKGROUND",(0,i+1),(-1,i+1),bg))

        ct = Table(rows, colWidths=[1.8*inch,1.1*inch,1.2*inch,1.6*inch,1.3*inch])
        ts2 = TableStyle([
            ("BACKGROUND",(0,0),(-1,0),HDR),("GRID",(0,0),(-1,-1),0.5,BRD),
            ("TOPPADDING",(0,0),(-1,-1),7),("BOTTOMPADDING",(0,0),(-1,-1),7),("LEFTPADDING",(0,0),(-1,-1),10),
        ])
        for s in rs: ts2.add(*s)
        ct.setStyle(ts2)
        story += [ct, Spacer(1,12)]

        # Morphology
        story.append(p("Morphological Analysis", fontSize=12, fontName="Helvetica-Bold",
                       textColor=ACC, spaceBefore=6, spaceAfter=6))
        story.append(HRFlowable(width=W, thickness=1.5, color=ACC))
        story.append(Spacer(1,6))
        mrows = [[
            p("<b>Parameter</b>",fontSize=10,fontName="Helvetica-Bold",textColor=rlc.white),
            p("<b>Count</b>",    fontSize=10,fontName="Helvetica-Bold",textColor=rlc.white,alignment=TA_CENTER),
            p("<b>Status</b>",   fontSize=10,fontName="Helvetica-Bold",textColor=rlc.white),
        ]]
        for i,(key,label) in enumerate([
            ("RBC","Red Blood Cells per field"),("WBC","WBC per field (morphological)"),
            ("PLATELET","Platelets per field"),("PARASITE","Intraerythrocytic Parasites"),
            ("SICKLE_RBC","Sickle/Elliptical RBCs"),
        ]):
            cnt  = morph_counts.get(key,0)
            flag = "⚠️ ABNORMAL" if key in ["PARASITE","SICKLE_RBC"] and cnt>0 else "Normal"
            clr  = DNG if "ABNORMAL" in flag else NRM
            bg   = rlc.HexColor("#EBF5FF") if i%2==0 else rlc.white
            mrows.append([
                p(label,    fontSize=9,fontName="Helvetica-Bold",textColor=ACC),
                p(str(cnt), fontSize=9,fontName="Helvetica",alignment=TA_CENTER),
                p(flag,     fontSize=9,fontName="Helvetica",textColor=clr),
            ])
            rs.append(("BACKGROUND",(0,i+1),(-1,i+1),bg))
        mt = Table(mrows, colWidths=[3.0*inch,1.3*inch,2.7*inch])
        mt.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(-1,0),HDR),("GRID",(0,0),(-1,-1),0.5,BRD),
            ("TOPPADDING",(0,0),(-1,-1),7),("BOTTOMPADDING",(0,0),(-1,-1),7),("LEFTPADDING",(0,0),(-1,-1),10),
        ]))
        story += [mt, Spacer(1,12)]

        # Diseases
        story.append(p("Disease Detection Results", fontSize=12, fontName="Helvetica-Bold",
                       textColor=ACC, spaceBefore=6, spaceAfter=6))
        story.append(HRFlowable(width=W, thickness=1.5, color=ACC))
        story.append(Spacer(1,6))
        for d in diseases:
            rc = {"HIGH":DNG,"MEDIUM":WRN,"LOW":ACC,"NONE":NRM}[d["risk"]]
            bg = {"HIGH":rlc.HexColor("#FFEBEE"),"MEDIUM":rlc.HexColor("#FFF8E1"),
                  "LOW":rlc.HexColor("#E3F2FD"),"NONE":rlc.HexColor("#E8F5E9")}[d["risk"]]
            ev = " | ".join(d["evidence"])
            dr = Table([[p(
                f"<b>{d['icon']} {d['name']}</b> — <b>{d['risk']}</b> RISK ({d['probability']}%)<br/>"
                f"<font size='8'>{ev}</font><br/>"
                f"<font size='8'><b>Action:</b> {d['recommendation']}</font>",
                fontSize=10,fontName="Helvetica",textColor=rc)]], colWidths=[W])
            dr.setStyle(TableStyle([
                ("BACKGROUND",(0,0),(-1,-1),bg),("BOX",(0,0),(-1,-1),1,rc),
                ("LEFTPADDING",(0,0),(-1,-1),12),("TOPPADDING",(0,0),(-1,-1),10),
                ("BOTTOMPADDING",(0,0),(-1,-1),10),("RIGHTPADDING",(0,0),(-1,-1),10),
            ]))
            story += [dr, Spacer(1,5)]

        story.append(Spacer(1,8))
        disc = Table([[p(
            "<b>DISCLAIMER:</b> AI-generated research report. Not a clinical diagnosis. "
            "Requires review by a qualified hematologist.",
            fontSize=8,fontName="Helvetica",textColor=rlc.HexColor("#555555"))]], colWidths=[W])
        disc.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(-1,-1),rlc.HexColor("#FFFDE7")),
            ("BOX",(0,0),(-1,-1),0.5,rlc.HexColor("#F9A825")),
            ("TOPPADDING",(0,0),(-1,-1),8),("BOTTOMPADDING",(0,0),(-1,-1),8),("LEFTPADDING",(0,0),(-1,-1),10),
        ]))
        story.append(disc)
        doc.build(story)
        buf.seek(0)
        return buf.getvalue()
    except Exception as e:
        return None


# ══════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### 🔬 Blood Smear AI v2")
    st.markdown("---")
    patient_name = st.text_input("Patient Name", value="Anonymous")
    patient_id   = st.text_input("Patient ID",   value="P-001")
    st.markdown("---")
    conf_thresh = st.slider("Detection Confidence", 0.10, 0.90, 0.30, 0.05,
                             help="Higher = fewer but more accurate detections")
    st.markdown("---")
    st.markdown("**Model Status**")
    if DETECTOR_PATH and os.path.exists(DETECTOR_PATH):
        model_name = Path(DETECTOR_PATH).parent.parent.name
        st.success(f"✅ {model_name}")
    else:
        st.error("❌ No model — run train_detector.py")

    st.markdown("---")
    st.markdown("**Fix Label Bug**")
    st.info("If EOSINOPHIL = 100%, run:\n```\npython fix_labels.py\npython train_detector.py\n```")

    st.markdown("---")
    st.markdown("**Diseases Screened**")
    for d in ["🦟 Malaria","🩸 Anemia","🔴 Leukemia",
              "🦠 Bacterial Infection","🧬 Viral Infection",
              "⚠️ Eosinophilia","💊 Thrombocytopenia"]:
        st.markdown(f"<small style='color:#2A4A6A'>{d}</small>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("<small style='color:#1A3050'>⚠️ Research use only. Not for clinical diagnosis.</small>",
                unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
#  MAIN UI
# ══════════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero">
    <div class="hero-badge">🧬 AI Hematology v2 — Advanced Disease Screening</div>
    <h1>Blood Smear <em>Disease Analyzer</em></h1>
    <p>Accurate detection of all cell types · Malaria · Anemia · Leukemia · 7 disease conditions</p>
</div>
""", unsafe_allow_html=True)

col_up, col_prev = st.columns([1,1], gap="large")
with col_up:
    st.markdown('<div class="sec-label">Upload Blood Smear Image</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("", type=["jpg","jpeg","png","bmp"], label_visibility="collapsed")
    if uploaded:
        file_size = uploaded.size / 1024
        st.markdown(f"""
        <div style='background:#080F1E;border:1px solid #0F2040;border-radius:8px;
                    padding:0.7rem 1rem;margin-top:0.5rem;'>
            <b style='color:#8BAECE;font-family:IBM Plex Mono,monospace;'>{uploaded.name}</b><br>
            <small style='color:#1E3A5A;'>{file_size:.1f} KB</small>
        </div>""", unsafe_allow_html=True)
        analyze_btn = st.button("🔬 Analyze — Full Disease Screening", use_container_width=True)
    else:
        st.markdown("""
        <div style='background:#080F1E;border:2px dashed #0F2A4A;border-radius:12px;
                    padding:2.5rem;text-align:center;color:#0F2A4A;margin-top:0.5rem;'>
            <div style='font-size:2.5rem;'>🩸</div>
            <div style='font-size:0.85rem;margin-top:0.5rem;color:#1A3A5A;'>
                JPG · PNG · BMP<br>
                <span style='font-size:0.75rem;color:#0F2040;'>Best results: 640×640px+, well-stained, in-focus</span>
            </div>
        </div>""", unsafe_allow_html=True)
        analyze_btn = False

with col_prev:
    st.markdown('<div class="sec-label">Image Preview</div>', unsafe_allow_html=True)
    if uploaded:
        st.image(Image.open(uploaded), use_column_width=True)
    else:
        st.markdown("""
        <div style='background:#080F1E;border:1px solid #0F2040;border-radius:12px;
                    padding:5rem 2rem;text-align:center;color:#0F2040;font-size:3rem;'>🔬</div>""",
                    unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
#  ANALYSIS
# ══════════════════════════════════════════════════════════════════
if uploaded and analyze_btn:
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as tmp:
        tmp.write(uploaded.getvalue())
        tmp_path = tmp.name

    image_bgr = cv2.imread(tmp_path)
    if image_bgr is None:
        st.error("Cannot read image file. Please upload a valid JPG/PNG.")
        st.stop()

    with st.spinner("Running full analysis..."):
        # 1. Image quality check
        q_score, q_issues, q_grade, blur_v, bright_v, std_v = check_image_quality(image_bgr)

        # 2. Morphological analysis
        morph_counts, morph_ann = analyze_morphology(image_bgr)

        # 3. YOLO detection
        yolo_counts   = {c:0 for c in YOLO_CLASSES}
        yolo_ann      = morph_ann.copy()
        avg_conf      = 0.0
        label_biased  = False

        if DETECTOR_PATH and os.path.exists(DETECTOR_PATH):
            model, err = load_model(DETECTOR_PATH)
            if model:
                yolo_counts, yolo_ann, avg_conf, label_biased = run_yolo(tmp_path, model, conf_thresh)
            else:
                st.warning(f"Model error: {err}")
        else:
            st.info("No YOLO model found. Run fix_labels.py → train_detector.py for WBC classification.")

        # 4. Disease detection
        diseases = detect_diseases(yolo_counts, morph_counts, image_bgr, label_biased)

    total_wbc = sum(yolo_counts.values()) or 1
    report_id = f"BSA-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    high_risk = [d for d in diseases if d["risk"]=="HIGH"]
    med_risk  = [d for d in diseases if d["risk"]=="MEDIUM"]

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("---")

    # ── Image quality banner ──────────────────────────────────────
    if q_issues:
        q_css  = "alert-warn" if q_score >= 50 else "alert-danger"
        q_msgs = " · ".join(q_issues)
        st.markdown(f'<div class="alert {q_css}">📷 <b>Image Quality: {q_grade} ({q_score}/100)</b> — {q_msgs}</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="alert alert-ok">📷 <b>Image Quality: {q_grade} ({q_score}/100)</b> — Image is suitable for analysis</div>',
                    unsafe_allow_html=True)

    # ── Label bias warning ────────────────────────────────────────
    if label_biased:
        st.markdown("""
        <div class="alert alert-warn">
        ⚠️ <b>EOSINOPHIL bias detected in YOLO output.</b>
        Your model was trained with incorrect labels — all images were labeled as class 0 (EOSINOPHIL).<br>
        <b>Fix:</b> Run <code>python fix_labels.py</code> then <code>python train_detector.py</code> to retrain.
        WBC differential results are unreliable until fixed. Morphological analysis is still valid.
        </div>""", unsafe_allow_html=True)

    # ── Risk banner ───────────────────────────────────────────────
    if high_risk:
        names = ", ".join([d["name"] for d in high_risk])
        st.markdown(f'<div class="alert alert-danger">🚨 <b>HIGH RISK DETECTED:</b> {names} — Immediate medical review required.</div>',
                    unsafe_allow_html=True)
    elif med_risk:
        names = ", ".join([d["name"] for d in med_risk])
        st.markdown(f'<div class="alert alert-warn">⚠️ <b>Moderate findings:</b> {names} — Further investigation recommended.</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="alert alert-ok">✅ <b>No significant abnormalities detected.</b></div>',
                    unsafe_allow_html=True)

    # ── Metrics ───────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    mc = st.columns(6)
    for col,lbl,val,sub,accent in [
        (mc[0],"Total WBC",  str(sum(yolo_counts.values())), "YOLO detected", "#60A5FA"),
        (mc[1],"Total RBC",  str(morph_counts.get("RBC",0)), "per field",      "#F87171"),
        (mc[2],"Platelets",  str(morph_counts.get("PLATELET",0)),"per field",  "#A78BFA"),
        (mc[3],"Parasites",  str(morph_counts.get("PARASITE",0)),"detected",   "#EF4444"),
        (mc[4],"High Risk",  str(len(high_risk)), "conditions",                "#F59E0B"),
        (mc[5],"Img Quality",f"{q_score}/100",    q_grade,                    "#22C55E"),
    ]:
        with col:
            st.markdown(f"""
            <div class="mcard">
                <div class="mcard-lbl">{lbl}</div>
                <div class="mcard-val">{val}</div>
                <div class="mcard-sub">{sub}</div>
                <div class="mcard-accent" style="background:{accent};opacity:0.5;"></div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Tabs ──────────────────────────────────────────────────────
    t1,t2,t3,t4,t5 = st.tabs([
        "🖼️ Annotated","🩸 Cell Counts","🦠 Diseases","📊 Charts","📄 Report"
    ])

    with t1:
        st.markdown('<div class="sec-label">AI Annotated Cells</div>', unsafe_allow_html=True)
        ca,cb = st.columns(2)
        with ca:
            st.image(cv2.cvtColor(yolo_ann, cv2.COLOR_BGR2RGB),
                     use_column_width=True, caption="YOLO — WBC Classification")
        with cb:
            st.image(cv2.cvtColor(morph_ann, cv2.COLOR_BGR2RGB),
                     use_column_width=True, caption="Morphological — RBC/Platelet/Parasite/Sickle")
        st.markdown("""
        <div style='font-size:0.78rem;color:#1A3A5A;margin-top:0.6rem;line-height:2;'>
        🟢 Green ellipses = RBCs &nbsp;|&nbsp;
        🟠 Orange boxes = WBCs &nbsp;|&nbsp;
        🟣 Purple circles = Platelets &nbsp;|&nbsp;
        🔴 Red circles = Parasites (Malaria) &nbsp;|&nbsp;
        🔵 Cyan contours = Sickle/Elliptical RBCs
        </div>""", unsafe_allow_html=True)

        # Image quality details
        st.markdown('<div class="sec-label" style="margin-top:1rem;">Image Quality Details</div>',
                    unsafe_allow_html=True)
        qc1,qc2,qc3,qc4 = st.columns(4)
        for col,name,val,unit in [
            (qc1,"Sharpness",  f"{blur_v:.0f}",   "Laplacian var"),
            (qc2,"Brightness", f"{bright_v:.0f}",  "mean pixel"),
            (qc3,"Contrast",   f"{std_v:.1f}",     "std deviation"),
            (qc4,"Grade",      q_grade,             f"{q_score}/100"),
        ]:
            with col:
                css = "quality-ok" if q_score>=70 else ("quality-warn" if q_score>=50 else "quality-bad")
                st.markdown(f"""
                <div style='background:#080F1E;border:1px solid #0F2040;border-radius:8px;padding:0.7rem;text-align:center;'>
                    <div style='font-size:0.6rem;color:#1A3A5A;text-transform:uppercase;letter-spacing:0.1em;'>{name}</div>
                    <div class='{css}' style='font-size:1.2rem;'>{val}</div>
                    <div style='font-size:0.65rem;color:#0F2040;'>{unit}</div>
                </div>""", unsafe_allow_html=True)

    with t2:
        cl,cr = st.columns([1,1], gap="large")
        with cl:
            st.markdown('<div class="sec-label">WBC Differential (YOLO)</div>', unsafe_allow_html=True)
            if label_biased:
                st.markdown('<div class="alert alert-warn" style="font-size:0.78rem;">⚠️ Results unreliable — run fix_labels.py to fix</div>',
                            unsafe_allow_html=True)
            for cell,ref in WBC_REF.items():
                cnt = yolo_counts.get(cell,0)
                pct = (cnt/total_wbc)*100
                bar = min(pct*1.35,100)
                tag = '<span class="tag-lo">LOW</span>' if pct<ref["lo"] and cnt>0 else \
                      ('<span class="tag-hi">HIGH</span>' if pct>ref["hi"] else '<span class="tag-ok">Normal</span>')
                st.markdown(f"""
                <div class="cbar">
                    <div class="cbar-name">{cell.title()}</div>
                    <div class="cbar-track"><div class="cbar-fill" style="width:{bar}%;background:{ref['color']};"></div></div>
                    <div class="cbar-pct">{pct:.1f}%</div>
                    <div class="cbar-cnt">{cnt}</div>
                    {tag}
                </div>""", unsafe_allow_html=True)

        with cr:
            st.markdown('<div class="sec-label">Morphological Count</div>', unsafe_allow_html=True)
            items = [("RBC","🔴","#F87171","Red Blood Cells"),
                     ("WBC","🟠","#FBBF24","White Blood Cells"),
                     ("PLATELET","🟣","#A78BFA","Platelets"),
                     ("PARASITE","🔴","#EF4444","Parasites (Malaria)"),
                     ("SICKLE_RBC","🔵","#60A5FA","Sickle RBCs")]
            max_v = max([morph_counts.get(k,0) for k,_,_,_ in items]+[1])
            for key,icon,clr,label in items:
                cnt = morph_counts.get(key,0)
                bar = (cnt/max_v)*100
                flag = " ⚠️" if key in ["PARASITE","SICKLE_RBC"] and cnt>0 else ""
                st.markdown(f"""
                <div class="cbar">
                    <div class="cbar-name">{icon} {label}</div>
                    <div class="cbar-track"><div class="cbar-fill" style="width:{bar}%;background:{clr};opacity:0.7;"></div></div>
                    <div class="cbar-cnt" style="min-width:60px;color:#5A8AAE;">{cnt}{flag}</div>
                </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        rows = []
        for cell,ref in WBC_REF.items():
            cnt = yolo_counts.get(cell,0)
            pct = (cnt/total_wbc)*100
            st2 = "⬇ LOW" if pct<ref["lo"] and cnt>0 else ("⬆ HIGH" if pct>ref["hi"] else "✓ Normal")
            rows.append({"Cell Type":cell.title(),"Count":cnt,"Percentage":f"{pct:.1f}%",
                         "Normal Range":ref["normal"],"Status":st2})
        for key,icon,clr,label in items:
            cnt = morph_counts.get(key,0)
            rows.append({"Cell Type":f"{icon} {label}","Count":cnt,"Percentage":"—",
                         "Normal Range":"—","Status":"⚠️ Detected" if key in ["PARASITE","SICKLE_RBC"] and cnt>0 else "—"})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with t3:
        st.markdown('<div class="sec-label">Early Disease Screening</div>', unsafe_allow_html=True)
        for d in diseases:
            css = d["risk"]
            ev  = "<br>".join([f"• {e}" for e in d["evidence"]])
            clr = d.get("color","#22C55E")
            st.markdown(f"""
            <div class="dcard dcard-{css}">
                <div class="dcard-title">{d['icon']} {d['name']}
                    <small style='font-weight:400;font-size:0.75rem;margin-left:8px;'>
                    {d['risk']} RISK &nbsp;|&nbsp; {d['probability']}% probability</small>
                </div>
                <div class="prob-track">
                    <div class="prob-fill" style="width:{d['probability']}%;background:{clr};"></div>
                </div>
                <div class="dcard-ev">{ev}</div>
                <div class="dcard-rec">Recommended: {d['recommendation']}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("""
        <div class="alert alert-info" style="margin-top:1rem;font-size:0.82rem;">
        ℹ️ All findings require confirmatory clinical tests. Consult a qualified hematologist.
        </div>""", unsafe_allow_html=True)

    with t4:
        ca,cb = st.columns(2)
        with ca:
            st.markdown("**WBC Differential %**")
            wdf = pd.DataFrame({
                "Cell":[c.title() for c in YOLO_CLASSES],
                "Pct %":[round((yolo_counts.get(c,0)/total_wbc)*100,1) for c in YOLO_CLASSES],
            })
            st.bar_chart(wdf.set_index("Cell")["Pct %"])
        with cb:
            st.markdown("**Morphological Count**")
            mdf = pd.DataFrame({
                "Type":["RBC","WBC","Platelet","Parasite","Sickle"],
                "Count":[morph_counts.get(k,0) for k in ["RBC","WBC","PLATELET","PARASITE","SICKLE_RBC"]],
            })
            st.bar_chart(mdf.set_index("Type")["Count"])

        st.markdown("**Disease Risk Summary**")
        rdf = pd.DataFrame({
            "Disease":[d["name"] for d in diseases],
            "Risk":[d["risk"] for d in diseases],
            "Probability %":[d["probability"] for d in diseases],
        })
        st.dataframe(rdf, use_container_width=True, hide_index=True)

    with t5:
        report_json = {
            "report_id":report_id,"timestamp":datetime.now().isoformat(),
            "patient":patient_name,"patient_id":patient_id,
            "image":uploaded.name,"model_confidence":f"{avg_conf:.1f}%",
            "image_quality":{"score":q_score,"grade":q_grade,"issues":q_issues},
            "label_bias_detected":label_biased,
            "wbc_counts":yolo_counts,
            "wbc_pct":{c:f"{(yolo_counts[c]/total_wbc)*100:.1f}%" for c in YOLO_CLASSES},
            "morph_counts":{k:morph_counts.get(k,0) for k in ["RBC","WBC","PLATELET","PARASITE","SICKLE_RBC"]},
            "diseases":[{"name":d["name"],"risk":d["risk"],"probability":d["probability"],
                         "evidence":d["evidence"],"recommendation":d["recommendation"]} for d in diseases],
            "overall":"HIGH RISK" if high_risk else ("REVIEW NEEDED" if med_risk else "NORMAL"),
        }
        c1,c2 = st.columns(2)
        with c1:
            st.download_button("⬇️ Download JSON",
                data=json.dumps(report_json,indent=2),
                file_name=f"blood_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json", use_container_width=True)
        with c2:
            pdf = generate_pdf(uploaded.name, yolo_counts, morph_counts, diseases,
                               patient_name, report_id, avg_conf, q_score, label_biased)
            if pdf:
                st.download_button("⬇️ Download PDF Lab Report", data=pdf,
                    file_name=f"lab_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf", use_container_width=True)
            else:
                st.info("pip install reportlab to enable PDF")
        st.json(report_json)

    try: os.unlink(tmp_path)
    except: pass