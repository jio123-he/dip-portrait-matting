# -*- coding: utf-8 -*-
"""
DIP 人像抠图系统 — 底部Tab导航 · 紧凑单屏设计
  页面: 首页 / 抠图导出 / AI对比 / 背景滤镜 / 图像调节

启动: streamlit run "app .py"
"""

import os, sys, time, io, csv
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

import streamlit as st

from utils.io_utils import imread, imwrite
from config import OUTPUT_DIR, ORIGINAL_IMAGES

from step1_preprocess.preprocess import resize_image
from step1_preprocess.skin_detection import detect_skin
from step1_preprocess.lighting import homomorphic_filter

from step2_segmentation.grabcut_segment import (
    grabcut_segment, post_process_mask, refine_hair
)

from step3_morphology.morphology import (
    threshold_to_binary, conservative_clean, edge_aware_smooth
)
from step3_morphology.hair_refine import hair_refine

from step4_enhancement.enhancement import (
    whiten, denoise_bilateral, sharpen_unsharp, comprehensive_enhance,
    vintage, dream, film, pink
)

from step5_matting.matting import cutout_transparent, cutout_solid, cutout_custom_bg

from ai_baseline import run_all_baselines
from evaluation import evaluate_one

# ============================================================
#  page config + CSS
# ============================================================
st.set_page_config(page_title="人像抠图系统", page_icon="🎨", layout="wide")

st.markdown("""
<style>
    /* ===== 紧凑侧边栏 ===== */
    [data-testid="stSidebar"] {
        min-width: 260px !important;
        max-width: 280px !important;
    }
    [data-testid="stSidebar"] .block-container {
        padding: 0.8rem 0.8rem 0.5rem 0.8rem !important;
    }
    [data-testid="stSidebar"] h1 { font-size: 1.2rem !important; padding: 0 !important; }
    [data-testid="stSidebar"] h2 { font-size: 0.95rem !important; }
    [data-testid="stSidebar"] h3 { font-size: 0.9rem !important; }
    [data-testid="stSidebar"] hr { margin: 0.3rem 0 !important; }
    [data-testid="stSidebar"] .stButton button { font-size: 0.82rem !important; padding: 0.3rem 0.5rem !important; }
    [data-testid="stSidebar"] .stFileUploader section { padding: 0.25rem !important; }
    [data-testid="stSidebar"] .stFileUploader p { font-size: 0.8rem !important; }
    [data-testid="stSidebar"] .stSelectbox label { font-size: 0.8rem !important; }
    [data-testid="stSidebar"] .stExpander { font-size: 0.85rem !important; }

    /* ===== 主容器 ===== */
    .main .block-container {
        padding: 1rem 1.5rem 0.5rem 1.5rem !important;
        max-width: 1100px !important;
    }

    /* ===== 图片限高 ===== */
    [data-testid="stImage"] img {
        max-height: 400px !important;
        object-fit: contain !important;
    }

    /* ===== 导航栏胶囊 ===== */
    div[data-testid="stRadio"] > div[role="radiogroup"] {
        display: flex !important;
        flex-wrap: nowrap !important;
        gap: 6px !important;
        background: #f0f2f5 !important;
        border-radius: 12px !important;
        padding: 5px !important;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] label {
        flex: 1 1 auto !important;
        text-align: center !important;
        padding: 8px 16px !important;
        border-radius: 10px !important;
        font-size: 0.88rem !important;
        cursor: pointer !important;
        transition: all 0.2s !important;
        margin: 0 !important;
        white-space: nowrap !important;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] label[data-selected="true"] {
        background: #ffffff !important;
        box-shadow: 0 1px 4px rgba(0,0,0,0.1) !important;
        font-weight: 600 !important;
    }

    /* ===== 页脚 ===== */
    footer { display: none !important; }
    #MainMenu { display: none !important; }
</style>
""", unsafe_allow_html=True)


# ============================================================
#  helpers (preserved from original)
# ============================================================

def rgba_to_white(rgba):
    """RGBA → white-background BGR"""
    if rgba is None or rgba.shape[2] == 3:
        return rgba
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0
    fg = rgba[:, :, :3].astype(np.float32)
    bg = np.ones_like(fg) * 255
    return np.clip(fg * a + bg * (1 - a), 0, 255).astype(np.uint8)


def bgr_to_pil_bytes(bgr):
    """BGR → PNG bytes (for download)"""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    buf.seek(0)
    return buf


def rgba_to_pil_bytes(rgba):
    """RGBA → PNG bytes preserving alpha"""
    rgba2 = cv2.cvtColor(rgba, cv2.COLOR_BGRA2RGBA)
    buf = io.BytesIO()
    Image.fromarray(rgba2).save(buf, format="PNG")
    buf.seek(0)
    return buf


def mask_diff_viz(mask_a, mask_b, name_a="传统", name_b="AI"):
    """生成 mask 差异可视化: 一致/仅A/仅B 三色图"""
    a = mask_a.copy()
    b = mask_b.copy()
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST)
    if len(a.shape) == 3:
        a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    if len(b.shape) == 3:
        b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    _, a = cv2.threshold(a, 127, 1, cv2.THRESH_BINARY)
    _, b = cv2.threshold(b, 127, 1, cv2.THRESH_BINARY)

    h, w = a.shape
    viz = np.zeros((h, w, 3), dtype=np.uint8)
    both = (a == 1) & (b == 1)
    only_a = (a == 1) & (b == 0)
    only_b = (a == 0) & (b == 1)
    viz[both] = (255, 255, 255)
    viz[only_a] = (255, 0, 0)     # 仅传统 → 蓝色 (BGR)
    viz[only_b] = (0, 0, 255)     # 仅AI → 红色 (BGR)

    total_fg = both.sum() + only_a.sum() + only_b.sum() + 1e-8
    legend = {
        f"{name_a}∩{name_b} (一致)": both.sum(),
        f"仅{name_a}": only_a.sum(),
        f"仅{name_b}": only_b.sum(),
        f"{name_a}占比": f"{only_a.sum()/total_fg*100:.1f}%",
        f"{name_b}占比": f"{only_b.sum()/total_fg*100:.1f}%",
    }
    return viz, legend


@st.cache_resource
def get_test_images():
    if not os.path.isdir(ORIGINAL_IMAGES):
        return []
    return sorted([os.path.join(ORIGINAL_IMAGES, f)
                   for f in os.listdir(ORIGINAL_IMAGES)
                   if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))])


def get_active_matting():
    """根据当前选择返回生效的抠图结果"""
    choice = st.session_state.get("pipeline_choice", "传统方法")
    proc = st.session_state.proc_img

    if choice == "传统方法" or not st.session_state.ai_results:
        return {
            "proc": proc,
            "mask": st.session_state.cleaned_mask,
            "white_bgr": st.session_state.white_bgr,
            "transparent": st.session_state.transparent_rgba,
            "name": "传统方法",
        }
    else:
        ai_data = st.session_state.ai_results.get(choice, {})
        if not ai_data:
            return {
                "proc": proc,
                "mask": st.session_state.cleaned_mask,
                "white_bgr": st.session_state.white_bgr,
                "transparent": st.session_state.transparent_rgba,
                "name": f"{choice} (无数据，回退传统)",
            }

        mask = ai_data.get("aligned_mask")
        if mask is None:
            mask = ai_data.get("mask")
        white = ai_data.get("white_bgr")
        transparent = ai_data.get("aligned_transparent")
        if transparent is None:
            transparent = ai_data.get("result")

        if mask is not None and proc is not None and mask.shape[:2] != proc.shape[:2]:
            mask = cv2.resize(mask, (proc.shape[1], proc.shape[0]))

        if white is None and mask is not None and proc is not None:
            white = cutout_solid(proc, mask, "white")

        if mask is None or white is None:
            return {
                "proc": proc,
                "mask": st.session_state.cleaned_mask,
                "white_bgr": st.session_state.white_bgr,
                "transparent": st.session_state.transparent_rgba,
                "name": f"{choice} (数据不全，已回退传统)",
            }

        return {
            "proc": proc,
            "mask": mask,
            "white_bgr": white,
            "transparent": transparent,
            "name": choice,
        }


# ============================================================
#  session state init
# ============================================================
def init_state():
    defaults = {
        "img_bgr": None, "img_name": "", "img_path": None,
        "proc_img": None, "skin_mask": None, "light_fixed": None,
        "grabcut_mask": None, "fusion_mask": None, "cleaned_mask": None,
        "transparent_rgba": None, "white_bgr": None, "trad_time": 0.0,
        "step4_enhanced": None, "step5_solid": None, "step5_custom": None,
        "ai_results": None, "ai_time": 0.0,
        "gt_mask": None,
        "edit_bg_img": None, "edit_bg_result": None, "edit_filter_result": None,
        "adjust_result": None, "adjust_src": None,
        "pipeline_choice": "传统方法",
        "reset_counter": 0,
        "_last_uploaded": None,
        "current_page": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()


# ============================================================
#  pipeline runners (preserved from original)
# ============================================================
def run_traditional_pipeline():
    img = st.session_state.img_bgr
    max_sz = 1024
    proc = resize_image(img, max_sz)
    st.session_state.proc_img = proc

    # Step 1
    skin = detect_skin(proc, mode="or", refine=True)
    light = homomorphic_filter(proc, r=40)
    light = resize_image(light, max_sz)
    st.session_state.skin_mask = skin
    st.session_state.light_fixed = light

    # Step 2
    fg = grabcut_segment(proc, skin)
    yfy = post_process_mask(fg, skin)
    yfy = refine_hair(proc, yfy, skin)
    st.session_state.grabcut_mask = yfy
    w = cv2.addWeighted(yfy.astype(np.float32), 0.5,
                         skin.astype(np.float32), 0.5, 0)
    _, fusion = cv2.threshold(w, 100, 255, cv2.THRESH_BINARY)
    fusion = fusion.astype(np.uint8)
    st.session_state.fusion_mask = fusion

    # Step 3
    gray_proc = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY)
    mask_gray = cv2.cvtColor(fusion, cv2.COLOR_BGR2GRAY) if len(fusion.shape) == 3 else fusion
    mask_gray = mask_gray.astype(np.uint8)
    mask_bin = threshold_to_binary(mask_gray, 10)
    mask_bin = mask_bin.astype(np.uint8)
    mask_bin = conservative_clean(mask_bin)
    mask_bin = hair_refine(mask_bin, gray_proc, proc)
    mask_soft = edge_aware_smooth(mask_bin, gray_proc, 5, 1e-4)
    mask_soft[mask_soft < 30] = 0
    st.session_state.cleaned_mask = mask_soft

    if mask_soft.shape[:2] != proc.shape[:2]:
        mask_soft = cv2.resize(mask_soft, (proc.shape[1], proc.shape[0]))

    # Step 4
    mask_bin4 = (mask_soft > 30).astype(np.uint8) * 255
    enhanced = {
        "美白": whiten(proc, mask_bin4),
        "降噪(双边)": denoise_bilateral(proc, mask_bin4),
        "锐化(USM)": sharpen_unsharp(proc, mask_bin4),
        "综合增强": comprehensive_enhance(proc, mask_bin4),
        "复古滤镜": vintage(proc),
        "Dream冷调": dream(proc),
        "胶片质感": film(proc),
        "粉色氛围": pink(proc),
    }
    st.session_state.step4_enhanced = enhanced

    # Step 5
    st.session_state.transparent_rgba = cutout_transparent(proc, mask_soft)
    st.session_state.white_bgr = cutout_solid(proc, mask_soft, "white")
    solid = {c: cutout_solid(proc, mask_soft, c) for c in ["white", "red", "blue", "green"]}
    st.session_state.step5_solid = solid

    bgp = os.path.join(os.path.dirname(__file__), "background.jpg")
    if os.path.exists(bgp):
        cbg = imread(bgp)
        if cbg is not None:
            st.session_state.step5_custom = cutout_custom_bg(proc, mask_soft, cbg)


def run_ai_baselines():
    img = st.session_state.img_bgr
    tmpdir = os.path.join(OUTPUT_DIR, "ai_baselines")
    os.makedirs(tmpdir, exist_ok=True)
    tmp = os.path.join(tmpdir, f"{st.session_state.img_name}_input.png")
    imwrite(tmp, img)
    results = run_all_baselines(tmp, tmpdir, methods=["rembg_human"])
    proc = st.session_state.proc_img
    for name, data in results.items():
        ai_mask = data.get("mask")
        ai_result = data.get("result")
        if ai_mask is not None and proc is not None:
            if ai_mask.shape[:2] != proc.shape[:2]:
                ai_mask = cv2.resize(ai_mask, (proc.shape[1], proc.shape[0]))
            data["aligned_mask"] = ai_mask
        if ai_result is not None:
            data["white_bgr"] = rgba_to_white(ai_result)
            if ai_result.shape[:2] != proc.shape[:2]:
                data["aligned_transparent"] = cv2.resize(ai_result, (proc.shape[1], proc.shape[0]))
            else:
                data["aligned_transparent"] = ai_result
    if results:
        st.session_state.ai_results = results


# ============================================================
#  SIDEBAR — 上传 & 运行
# ============================================================
with st.sidebar:
    st.markdown("### 🎨 人像抠图系统")

    st.markdown("📷 **图片来源**")
    src = st.radio("来源", ["上传图片", "测试图片集"],
                   horizontal=True, label_visibility="visible")

    if src == "上传图片":
        uf = st.file_uploader("选择照片", type=["jpg", "jpeg", "png", "bmp"],
                              label_visibility="visible")
        if uf is not None and uf.name != st.session_state.get("_last_uploaded"):
            arr = np.frombuffer(uf.read(), np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is not None:
                h, w = bgr.shape[:2]
                if h > 4000 or w > 4000:
                    scale = 4000 / max(h, w)
                    bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)))
                st.session_state.img_bgr = bgr
                st.session_state.img_name = os.path.splitext(uf.name)[0]
                st.session_state.img_path = None
                for k in ["proc_img", "skin_mask", "light_fixed", "grabcut_mask",
                          "fusion_mask", "cleaned_mask", "transparent_rgba",
                          "white_bgr", "trad_time", "step4_enhanced",
                          "step5_solid", "step5_custom",
                          "ai_results", "ai_time", "gt_mask",
                          "edit_bg_result", "edit_filter_result",
                          "adjust_result", "adjust_src"]:
                    st.session_state[k] = None
                st.session_state.pipeline_choice = "传统方法"
                st.session_state._last_uploaded = uf.name
                st.rerun()
    else:
        tests = get_test_images()
        if tests:
            sel = st.selectbox("选择图片", [os.path.basename(p) for p in tests],
                               label_visibility="visible")
            if st.button("📥 加载", use_container_width=True):
                idx = [os.path.basename(p) for p in tests].index(sel)
                bgr = imread(tests[idx])
                if bgr is not None:
                    h, w = bgr.shape[:2]
                    if h > 4000 or w > 4000:
                        scale = 4000 / max(h, w)
                        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)))
                st.session_state.img_bgr = bgr
                st.session_state.img_name = os.path.splitext(sel)[0]
                st.session_state.img_path = tests[idx]
                for k in ["proc_img", "skin_mask", "light_fixed", "grabcut_mask",
                          "fusion_mask", "cleaned_mask", "transparent_rgba",
                          "white_bgr", "trad_time", "step4_enhanced",
                          "step5_solid", "step5_custom",
                          "ai_results", "ai_time", "gt_mask",
                          "edit_bg_result", "edit_filter_result",
                          "adjust_result", "adjust_src"]:
                    st.session_state[k] = None
                st.rerun()

    st.divider()
    btn_run = st.button("🚀 一键运行 (传统 + AI)", use_container_width=True, type="primary")

    with st.expander("📏 GT Mask (可选)", expanded=False):
        gf = st.file_uploader("上传标准答案", type=["png", "jpg", "jpeg"], key="gt_up",
                              label_visibility="visible")
        if gf is not None:
            gb = np.frombuffer(gf.read(), np.uint8)
            gt = cv2.imdecode(gb, cv2.IMREAD_GRAYSCALE)
            if gt is not None:
                st.session_state.gt_mask = gt
                st.success("GT 已加载")
        if st.button("清除 GT", use_container_width=True):
            st.session_state.gt_mask = None


# ============================================================
#  run button action
# ============================================================
if btn_run:
    if st.session_state.img_bgr is None:
        st.error("请先上传或选择图片")
    else:
        try:
            with st.spinner("传统方法运行中..."):
                t0 = time.time()
                run_traditional_pipeline()
                st.session_state.trad_time = time.time() - t0
        except Exception as e:
            st.error(f"传统方法运行失败: {e}")
            import traceback
            st.code(traceback.format_exc())

        try:
            st.info("🤖 AI模型首次使用需下载 (~170MB)，后续直接从缓存加载")
            with st.spinner("AI 抠图运行中，首次下载约1-2分钟..."):
                run_ai_baselines()
            st.success("✅ AI 完成，模型已缓存")
        except Exception as e:
            st.warning(f"AI 对照组未能运行: {e}")


# ============================================================
#  HEADER + TOP NAVIGATION
# ============================================================
img_loaded = st.session_state.img_bgr is not None

h_left, h_right = st.columns([3, 2])
with h_left:
    st.markdown("### 🎨 人像抠图系统")
with h_right:
    if img_loaded:
        st.caption(f"📷 {st.session_state.img_name}  |  "
                   f"{st.session_state.img_bgr.shape[1]}×{st.session_state.img_bgr.shape[0]}")
    else:
        st.caption("DIP 数字图像处理 · 方案A")

# Top navigation bar using radio
PAGES = ["📋 首页", "📊 AI对比", "🖼️ 背景滤镜", "🎚️ 图像调节"]
page_label = st.radio(
    "",
    PAGES,
    horizontal=True,
    label_visibility="collapsed",
    index=st.session_state.get("current_page", 0),
)
page = PAGES.index(page_label)
if page != st.session_state.get("current_page", 0):
    st.session_state.current_page = page
    st.rerun()

st.divider()

# ----------------------------------------------------------
#  PAGE 0: 首页 — 概览
# ----------------------------------------------------------
if page == 0:
    if img_loaded:
        if st.session_state.cleaned_mask is not None:
            st.success(f"✅ 管线已完成  |  传统耗时: {st.session_state.trad_time:.1f}s")
        else:
            st.info("📷 图片已加载，请在左侧点击「一键运行」")

        col1, col2 = st.columns(2)
        with col1:
            st.caption("📷 原图")
            st.image(cv2.cvtColor(st.session_state.img_bgr, cv2.COLOR_BGR2RGB),
                     use_container_width=True)
        with col2:
            if st.session_state.white_bgr is not None:
                st.caption("✂️ 抠图结果 (白底)")
                st.image(cv2.cvtColor(st.session_state.white_bgr, cv2.COLOR_BGR2RGB),
                         use_container_width=True)
            else:
                st.caption("⏳ 等待运行管线...")
    else:
        st.info("👈 请在左侧边栏上传或选择一张人像照片，然后点击「一键运行」")

# ----------------------------------------------------------
#  PAGE 1: AI对比
# ----------------------------------------------------------
elif page == 1:
    trad_ready = st.session_state.cleaned_mask is not None
    ai_ready = st.session_state.ai_results is not None and len(st.session_state.ai_results) > 0

    if not trad_ready or not ai_ready:
        st.info("👈 请先在首页运行管线 (需传统+AI均完成)")
    else:
        ai_methods = list(st.session_state.ai_results.keys())
        selected_ai = st.selectbox("选择 AI 方法对比", ai_methods,
                                    label_visibility="collapsed")

        ai_data = st.session_state.ai_results[selected_ai]
        ai_mask = ai_data.get("mask")
        ai_result = ai_data.get("result")
        trad_mask = st.session_state.cleaned_mask

        if ai_mask is not None:
            if trad_mask.shape[:2] != ai_mask.shape[:2]:
                ai_mask_aligned = cv2.resize(ai_mask,
                                             (trad_mask.shape[1], trad_mask.shape[0]),
                                             interpolation=cv2.INTER_NEAREST)
            else:
                ai_mask_aligned = ai_mask

            # Mask 对比
            st.caption("📊 Mask 对比 (白=一致 | 蓝=仅传统 | 红=仅AI)")
            mc1, mc2, mc3 = st.columns(3)
            with mc1:
                st.caption("🧪 传统 Mask")
                st.image(trad_mask, clamp=True, use_container_width=True)
            with mc2:
                st.caption(f"🤖 {selected_ai} Mask")
                ai_disp = ai_mask_aligned if len(ai_mask_aligned.shape) == 2 \
                    else cv2.cvtColor(ai_mask_aligned, cv2.COLOR_BGR2GRAY)
                st.image(ai_disp, clamp=True, use_container_width=True)
            with mc3:
                st.caption("🔍 差异图")
                diff_viz, diff_legend = mask_diff_viz(trad_mask, ai_mask_aligned)
                st.image(cv2.cvtColor(diff_viz, cv2.COLOR_BGR2RGB),
                         use_container_width=True)

            # 差异统计
            dcols = st.columns(len(diff_legend))
            for col, (key, val) in zip(dcols, diff_legend.items()):
                with col:
                    st.metric(key, val)

            # 抠图结果对比
            st.divider()
            rc1, rc2 = st.columns(2)
            with rc1:
                st.caption("🧪 传统方法 (白底)")
                st.image(cv2.cvtColor(st.session_state.white_bgr, cv2.COLOR_BGR2RGB),
                         use_container_width=True)
            with rc2:
                st.caption(f"🤖 {selected_ai} (白底)")
                if ai_result is not None:
                    ai_w = rgba_to_white(ai_result)
                    st.image(cv2.cvtColor(ai_w, cv2.COLOR_BGR2RGB),
                             use_container_width=True)
                else:
                    st.caption("🚫 无结果")

            # 指标
            st.divider()
            st.caption("📈 定量指标")
            gt = st.session_state.gt_mask
            trad_m = evaluate_one(trad_mask, gt, "传统方法",
                                  runtime=st.session_state.trad_time)
            ai_m = evaluate_one(ai_mask_aligned, gt, selected_ai,
                                runtime=ai_data.get("time", 0))
            all_m = [trad_m, ai_m]

            rows = []
            for m in all_m:
                rows.append({
                    "方法": m["method"],
                    "IoU": f"{m['iou']:.4f}" if m['iou'] is not None else "—",
                    "Dice": f"{m['dice']:.4f}" if m['dice'] is not None else "—",
                    "Precision": f"{m['precision']:.4f}" if m['precision'] is not None else "—",
                    "Recall": f"{m['recall']:.4f}" if m['recall'] is not None else "—",
                    "边缘平滑": f"{m['edge_smoothness']:.4f}",
                    "毛发保留": f"{m['hair_preservation']:.4f}",
                    "背景残留": f"{m['bg_residue']:.4f}",
                    "耗时(s)": f"{m.get('runtime_s', 0):.2f}",
                })
            st.dataframe(rows, use_container_width=True, hide_index=True)

            # 柱状图
            if gt is not None:
                names = [m["method"] for m in all_m]
                ious = [m["iou"] or 0 for m in all_m]
                dices = [m["dice"] or 0 for m in all_m]
                fig, ax = plt.subplots(figsize=(5, 2.2))
                x = np.arange(len(names))
                w = 0.3
                ax.bar(x - w / 2, ious, w, label="IoU", color="#4C72B0")
                ax.bar(x + w / 2, dices, w, label="Dice", color="#DD8452")
                ax.set_xticks(x)
                ax.set_xticklabels(names)
                ax.set_ylabel("Score")
                ax.set_ylim(0, 1.05)
                ax.legend()
                ax.grid(axis="y", alpha=0.3)
                fig.tight_layout(pad=0.5)
                st.pyplot(fig)

            # 报告导出
            with st.expander("📋 导出对比报告", expanded=False):
                csv_buf = io.StringIO()
                fields = ["method", "iou", "dice", "precision", "recall",
                          "edge_smoothness", "hair_preservation", "bg_residue", "runtime_s"]
                w_csv = csv.DictWriter(csv_buf, fieldnames=fields, extrasaction="ignore")
                w_csv.writeheader()
                for m in all_m:
                    w_csv.writerow(m)

                st.download_button("📥 CSV 指标", csv_buf.getvalue().encode("utf-8-sig"),
                                   file_name=f"{st.session_state.img_name}_comparison.csv",
                                   mime="text/csv")
                diff_buf = io.BytesIO()
                Image.fromarray(cv2.cvtColor(diff_viz, cv2.COLOR_BGR2RGB)).save(diff_buf, format="PNG")
                diff_buf.seek(0)
                st.download_button("📥 差异可视化图", diff_buf,
                                   file_name=f"{st.session_state.img_name}_diff.png",
                                   mime="image/png")

# ----------------------------------------------------------
#  PAGE 2: 背景滤镜
# ----------------------------------------------------------
elif page == 2:
    if not img_loaded or st.session_state.cleaned_mask is None:
        st.info("👈 请先在首页运行管线")
    else:
        choice_options = ["传统方法"]
        if st.session_state.ai_results:
            choice_options += list(st.session_state.ai_results.keys())
        st.radio("抠图结果来源", choice_options, key="pipeline_choice",
                 horizontal=True, label_visibility="collapsed")

        active = get_active_matting()
        proc = active["proc"]
        cm = active["mask"]
        if cm.shape[:2] != proc.shape[:2]:
            cm = cv2.resize(cm, (proc.shape[1], proc.shape[0]))

        st.divider()

        FILTERS = {
            "原图": None, "美白": whiten, "降噪(双边)": denoise_bilateral,
            "锐化(USM)": sharpen_unsharp, "综合增强": comprehensive_enhance,
            "复古滤镜": vintage, "Dream冷调": dream,
            "胶片质感": film, "粉色氛围": pink,
        }

        col_ctrl, col_preview = st.columns([1, 2])

        with col_ctrl:
            # --- 换背景 ---
            st.caption("🖼️ 更换背景")
            bg_mode = st.radio("方式", ["纯色背景", "自定义背景"],
                               horizontal=True, label_visibility="collapsed")
            if bg_mode == "自定义背景":
                bf = st.file_uploader("上传背景图", type=["jpg", "jpeg", "png", "bmp"],
                                      key="edit_bg", label_visibility="collapsed")
                if bf is not None:
                    bb = np.frombuffer(bf.read(), np.uint8)
                    bg_img = cv2.imdecode(bb, cv2.IMREAD_COLOR)
                    if bg_img is not None:
                        st.session_state.edit_bg_img = bg_img
                if st.button("🔄 换背景", use_container_width=True):
                    if st.session_state.get("edit_bg_img") is None:
                        st.error("请先上传背景图")
                    else:
                        st.session_state.edit_bg_result = cutout_custom_bg(
                            proc, cm, st.session_state.edit_bg_img)
            else:
                bg_color = st.selectbox("背景颜色",
                                        ["white", "transparent", "red", "blue", "green",
                                         "gray", "black", "yellow", "pink"],
                                        format_func=lambda x: {
                                            "white": "白色", "transparent": "透明",
                                            "red": "红色", "blue": "蓝色",
                                            "green": "绿色", "gray": "灰色",
                                            "black": "黑色", "yellow": "黄色",
                                            "pink": "粉色",
                                        }.get(x, x),
                                        label_visibility="collapsed")
                if st.button("🔄 换背景", use_container_width=True):
                    if bg_color == "transparent":
                        rgba = cutout_transparent(proc, cm)
                        st.session_state.edit_bg_result = rgba
                        st.session_state.edit_bg_is_transparent = True
                    else:
                        st.session_state.edit_bg_result = cutout_solid(proc, cm, bg_color)
                        st.session_state.edit_bg_is_transparent = False

            st.markdown("---")

            # --- 滤镜 ---
            st.caption("🌈 滤镜效果")
            sel_f = st.selectbox("选择滤镜", list(FILTERS.keys()), label_visibility="collapsed")
            base = st.session_state.get("edit_bg_result")
            if base is None:
                base = cutout_solid(proc, cm, "white")
            if base is not None and base.shape[2] == 4:
                base = rgba_to_white(base)
            if st.button("✨ 应用滤镜", use_container_width=True):
                if FILTERS[sel_f] is not None:
                    mask_bin = (cm > 30).astype(np.uint8) * 255
                    if sel_f in ["美白", "降噪(双边)", "锐化(USM)", "综合增强"]:
                        st.session_state.edit_filter_result = FILTERS[sel_f](base, mask_bin)
                    else:
                        st.session_state.edit_filter_result = FILTERS[sel_f](base)
                else:
                    st.session_state.edit_filter_result = base

        with col_preview:
            st.caption("🖼️ 预览效果")
            preview_img = st.session_state.get("edit_filter_result")
            if preview_img is None:
                preview_img = st.session_state.get("edit_bg_result")
            if preview_img is not None:
                is_rgba = preview_img.shape[2] == 4 if preview_img is not None else False
                if is_rgba:
                    display = rgba_to_white(preview_img)
                    st.image(cv2.cvtColor(display, cv2.COLOR_BGR2RGB),
                             use_container_width=True)
                    st.download_button("📥 导出透明PNG", data=rgba_to_pil_bytes(preview_img),
                                       file_name=f"{st.session_state.img_name}_transparent.png",
                                       mime="image/png")
                else:
                    st.image(cv2.cvtColor(preview_img, cv2.COLOR_BGR2RGB),
                             use_container_width=True)
                    st.download_button("📥 导出结果", data=bgr_to_pil_bytes(preview_img),
                                       file_name=f"{st.session_state.img_name}_result.png",
                                       mime="image/png")
            else:
                st.info("选择背景或滤镜后点击按钮预览")

# ----------------------------------------------------------
#  PAGE 3: 🎚️ 图像调节
# ----------------------------------------------------------
elif page == 3:
    if not img_loaded or st.session_state.cleaned_mask is None:
        st.info("👈 请先在首页运行管线")
    else:
        choice_options = ["传统方法"]
        if st.session_state.ai_results:
            choice_options += list(st.session_state.ai_results.keys())
        st.radio("抠图结果来源", choice_options, key="pipeline_choice",
                 horizontal=True, label_visibility="collapsed")

        active = get_active_matting()
        proc = active["proc"]
        cm = active["mask"]
        if cm.shape[:2] != proc.shape[:2]:
            cm = cv2.resize(cm, (proc.shape[1], proc.shape[0]))

        def get_pipeline_src():
            f = st.session_state.get("edit_filter_result")
            if f is not None:
                return f
            b = st.session_state.get("edit_bg_result")
            if b is not None:
                return b
            w = active["white_bgr"]
            if w is not None:
                return w
            return cutout_solid(proc, cm, "white")

        src = get_pipeline_src()
        if "adjust_src" not in st.session_state:
            st.session_state.adjust_src = src
        else:
            new_src = get_pipeline_src()
            if new_src is not None and new_src is not st.session_state.adjust_src:
                st.session_state.adjust_src = new_src
                src = new_src

        st.caption("🔗 工作流: 抠图 → 换背景 → 滤镜 → 调节")
        st.divider()

        adj_left, adj_right = st.columns([1, 2])

        with adj_left:
            rid = st.session_state.reset_counter
            exposure = st.slider("☀️ 曝光", -100, 100, 0, 1, key=f"adj_exp_{rid}")
            contrast = st.slider("◐ 对比度", 0.5, 2.0, 1.0, 0.05, key=f"adj_con_{rid}")
            saturation = st.slider("🌈 饱和度", 0.0, 2.0, 1.0, 0.05, key=f"adj_sat_{rid}")
            sharpen_amt = st.slider("🔪 锐化", 0.0, 3.0, 0.0, 0.1, key=f"adj_shp_{rid}")
            apply_mode = st.radio("范围", ["仅人物", "全图"],
                                  horizontal=True, label_visibility="collapsed")
            if st.button("↩ 重置参数", use_container_width=True):
                st.session_state.reset_counter += 1
                st.session_state.adjust_src = None
                st.rerun()

        # 实时计算
        result = src.copy().astype(np.float32)
        result += exposure
        np.clip(result, 0, 255, out=result)
        mean = result.mean(axis=(0, 1), keepdims=True)
        result = (result - mean) * contrast + mean
        np.clip(result, 0, 255, out=result)
        hsv = cv2.cvtColor(result.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] *= saturation
        np.clip(hsv[:, :, 1], 0, 255, out=hsv[:, :, 1])
        result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
        if sharpen_amt > 0.01:
            blurred = cv2.GaussianBlur(result, (0, 0), 1.5)
            result = cv2.addWeighted(result, 1.0 + sharpen_amt, blurred, -sharpen_amt, 0)
            np.clip(result, 0, 255, out=result)
        result = result.astype(np.uint8)

        if apply_mode == "仅人物":
            mask_bin = (cm > 30).astype(np.float32)
            mask_3 = np.stack([mask_bin] * 3, axis=-1)
            result = (result * mask_3 + src * (1 - mask_3)).astype(np.uint8)

        with adj_right:
            st.caption("👁️ 实时预览")
            st.image(cv2.cvtColor(result, cv2.COLOR_BGR2RGB), use_container_width=True)
            st.download_button("📥 导出结果", data=bgr_to_pil_bytes(result),
                               file_name=f"{st.session_state.img_name}_adjusted.png",
                               mime="image/png")

# ============================================================
st.caption("DIP 数字图像处理课程大作业 · 方案A · 传统方法主线 · AI对照组")
