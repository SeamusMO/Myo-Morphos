from __future__ import annotations
import os
import glob
import sys
from scipy.ndimage import gaussian_filter1d
import math
from collections import deque
from typing import Optional
import cv2
import numpy as np
import mediapipe as mp
from matplotlib import image, image, image, pyplot as plt
import urllib.request
from pathlib import Path
from contextlib import asynccontextmanager
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode, FaceLandmarkerOptions, FaceLandmarker
import traceback
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import uvicorn
import io
import base64

USER_HEIGHT_INCHES = 70
YEARS_TRAINING = 0
MALEBOOL=True
POSE = ''
DEFINEDSHOULDER = "RIGHT"

"""
Wrist Detector for Bodybuilding Photos
MediaPipe Tasks API (mediapipe >= 0.10)  +  OpenCV 4

poses: [Front/Back Double Bi, Side Chest/Tricep, relaxed, and Lat Spread]
"""

# ── Model download ─────────────────────────────────────────────────────────────
WRIST_MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_heavy/float16/latest/"
    "pose_landmarker_heavy.task"
)
FACE_MODEL_URL   = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
WRIST_MODEL_PATH = Path(__file__).parent / "pose_landmarker_heavy.task"
FACE_MODEL_PATH   = Path(__file__).parent / "face_landmarker.task"

def ensure_model(MODEL_URL,MODEL_PATH):
    if MODEL_PATH.exists():
        return
    print(f"  Downloading MediaPipe pose model (~25 MB) → {MODEL_PATH.name} ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("  Download complete.\n")

def _mediapipe_image_from_bgr(image_bgr: np.ndarray) -> mp.Image:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

# ── Landmark indices (same numbering as old API) ───────────────────────────────
LEFT_EAR  = 7
RIGHT_EAR = 8
LEFT_WRIST  = 15
RIGHT_WRIST = 16
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24
FOREHEAD_PEAK = 10
CHIN_POINT = 152
LEFT_MOUTH = 9
RIGHT_MOUTH = 10
LEFT_ELBOW  = 13
RIGHT_ELBOW = 14
LEFT_KNEE   = 25
RIGHT_KNEE  = 26
LEFT_ANKLE  = 27
RIGHT_ANKLE = 28
LEFT_HEEL   = 29
RIGHT_HEEL  = 30

VISIBILITY_THRESHOLD = 0.5

# ── Visual style ───────────────────────────────────────────────────────────────
WRIST_RADIUS   = 18
WRIST_COLOR    = {"LEFT": (0, 255, 100), "RIGHT": (0, 100, 255)}   # BGR
LABEL_COLOR    = (255, 255, 255)
SHADOW_COLOR   = (0, 0, 0)
FONT           = cv2.FONT_HERSHEY_DUPLEX
FONT_SCALE     = 0.75
FONT_THICKNESS = 2

def scanShoulders(image_bgr: np.ndarray, pose_res, user_height_inches: float) -> dict:
    """
    Fallback pixels-to-inches ratio using shoulder width.
    Used when no face is detected.

    Approximation: shoulder width ≈ height × 0.22
    
    Args:
        image_bgr:           Input image in BGR format.
        pose_landmarker:     Initialized MediaPipe PoseLandmarker instance.
        user_height_inches:  User's total height in inches.

    Returns:
        {
            "left_shoulder_px":  (x, y),
            "right_shoulder_px": (x, y),
            "shoulder_width_px": float,
            "pixels_per_inch":   float,
            "dominant_shoulder": "LEFT" or "RIGHT"
        }
        or {} if shoulders cannot be detected.
    """
    h, w = image_bgr.shape[:2]

    result = pose_res

    if not result.pose_landmarks:
        print("  [FALLBACK] No pose detected — cannot compute shoulder ratio.")
        return {}

    landmarks = result.pose_landmarks[0]

    left_lm  = landmarks[LEFT_SHOULDER]
    right_lm = landmarks[RIGHT_SHOULDER]

    left_vis  = left_lm.visibility  if left_lm.visibility  is not None else 0.0
    right_vis = right_lm.visibility if right_lm.visibility is not None else 0.0

    if left_vis < VISIBILITY_THRESHOLD or right_vis < VISIBILITY_THRESHOLD:
        print(
            f"  [FALLBACK] Low shoulder visibility "
            f"(L: {left_vis:.0%}, R: {right_vis:.0%}) — ratio may be unreliable."
        )

    left_px  = (int(left_lm.x  * w), int(left_lm.y  * h))
    right_px = (int(right_lm.x * w), int(right_lm.y * h))
    #shoulder width calculations
    dx = (left_lm.x - right_lm.x) * w
    dy = (left_lm.y - right_lm.y) * h
    dz = (left_lm.z - right_lm.z) * w

    twodShoulderWidth = math.sqrt(dx**2 + dy**2)   # keep for drawing the line

    # Yaw angle uses horizontal (dx) and depth (dz) — dy is irrelevant to yaw
    theta = math.atan2(abs(dz), abs(dx))
    theta = min(theta, math.radians(45))   # shoulders can't realistically yaw more than ~45° in a photo
    cos_theta = math.cos(theta)            # guaranteed >= 0.707, so max 1.41× correction
    true_frontal_pixels = twodShoulderWidth / cos_theta

    real_shoulder_inches_static = user_height_inches * 0.23
    pixels_per_inch = true_frontal_pixels / real_shoulder_inches_static

    midpoint = ((left_px[0] + right_px[0]) // 2)

    print(
        f"  [FALLBACK] Observed Width: {twodShoulderWidth:.1f} px  |  "
        f"Est. True Frontal: {true_frontal_pixels:.1f} px  |  "
        f"Angle: {math.degrees(theta):.1f} deg  |  "
        f"Scale: {pixels_per_inch:.2f} px/inch"
    )

    return {
        "left_shoulder_px":  left_px,
        "right_shoulder_px": right_px,
        "shoulder_width_px": twodShoulderWidth,      # Keep the raw 2D for drawing lines
        "pixels_per_inch":   pixels_per_inch,        # This is now rotation-corrected!
        "dominant_shoulder": "LEFT" if left_vis >= right_vis else "RIGHT",
        "midpoint": midpoint
    }

def humerusScan(image_bgr: np.ndarray, pose_res, defined_shoulder = DEFINEDSHOULDER) -> float:
    """
    Fallback neck measurement using pose landmarks and edge scanning.

    Strategy:
      1. Identify shoulder and elbow landmarks.
      2. measure the distance between them.
      3. get a 3rd pixels per inch estimate for a weighted average.
      """
    h, w = image_bgr.shape[:2]
    result = pose_res
    if not result.pose_landmarks:
        print("  [FALLBACK] No pose detected — cannot locate neck.")
        return 0.0

    pose_landmarks = result.pose_landmarks[0]
    if defined_shoulder == "RIGHT":
        shoulder = pose_landmarks[RIGHT_SHOULDER]
        elbow = pose_landmarks[RIGHT_ELBOW]
    else:
        shoulder = pose_landmarks[LEFT_SHOULDER]
        elbow = pose_landmarks[LEFT_ELBOW]

    # Calculate the distance between the shoulders and elbows
    shoulderpx = int(shoulder.x * w), int(shoulder.y * h)
    elbowpx = int(elbow.x * w), int(elbow.y * h)
    shoulder_to_elbow_dist_px = math.dist((shoulderpx), (elbowpx))

    if MALEBOOL:
        humerus_PPIScale = ((shoulder_to_elbow_dist_px * 5.38) + 27.8) / USER_HEIGHT_INCHES
    else:
        humerus_PPIScale = ((shoulder_to_elbow_dist_px * 2.8) + 28.1) / USER_HEIGHT_INCHES

    return humerus_PPIScale

def scanFace(image_bgr: np.ndarray, face_landmarker, pose_res=None) -> dict:
    """
    Pass 1: full-image face detection.
    Pass 2: if that fails and pose_res is given, crop to the head
            region (located via nose landmark), upscale, and retry.
    """
    h, w = image_bgr.shape[:2]

    def _run_detection(patch: np.ndarray, x0: int = 0, y0: int = 0, inv_scale: float = 1.0) -> dict:
        """
        Detect face in `patch`, map landmarks back to original image coords.
        inv_scale = 1 / upscale_factor  (so we divide patch pixels by it)
        """
        mp_patch = _mediapipe_image_from_bgr(patch)
        res = face_landmarker.detect(mp_patch)
        print(f"DEBUG: Found {len(res.face_landmarks)} faces")
        if not res.face_landmarks:
            return {}

        lms = res.face_landmarks[0]
        ph, pw = patch.shape[:2]

        def to_orig(lm):
            px = int(lm.x * pw * inv_scale) + x0
            py = int(lm.y * ph * inv_scale) + y0
            return (px, py)

        forehead_px = to_orig(lms[FOREHEAD_PEAK])
        chin_px     = to_orig(lms[CHIN_POINT])

        head_height_px   = math.dist(forehead_px, chin_px)
        REAL_HEAD_INCHES = 9.25
        pixels_per_inch  = head_height_px / REAL_HEAD_INCHES

        return {
            "forehead_px":    forehead_px,
            "chin_px":        chin_px,
            "head_height_px": head_height_px,
            "pixels_per_inch": pixels_per_inch,
        }

    # ── Pass 1: full image ────────────────────────────────────────────────
    result = _run_detection(image_bgr)
    if result:
        return result

    # ── Pass 2: crop to head region via pose nose landmark ────────────────
    if pose_res is None:
        print("  [FACE] No pose result supplied — cannot retry on crop.")
        return {}

    if not pose_res.pose_landmarks:
        print("  [FACE] Pass 2 skipped — no pose detected.")
        return {}

    nose = pose_res.pose_landmarks[0][0]   # landmark 0 = nose tip
    nx, ny = int(nose.x * w), int(nose.y * h)

    # Head crop: generous box centered on nose, ~15 % of image height radius
    r  = int(h * 0.15)
    x1 = max(0, nx - r)
    y1 = max(0, ny - r)
    x2 = min(w, nx + r)
    y2 = min(h, ny + int(r * 1.8))   # a bit more room below for chin

    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        print("  [FACE] Head crop is empty — skipping Pass 2.")
        return {}

    # Upscale so the face fills enough pixels for reliable detection
    scale_up  = max(1.0, 400 / max(crop.shape[:2]))
    if scale_up > 1.0:
        crop = cv2.resize(crop, None, fx=scale_up, fy=scale_up,
                          interpolation=cv2.INTER_LINEAR)

    print(f"  [FACE] Retrying on head crop [{x1},{y1}→{x2},{y2}] ×{scale_up:.1f}")
    return _run_detection(crop, x0=x1, y0=y1, inv_scale=1.0 / scale_up)

def findWrist(image_bgr: np.ndarray, pose_res, edges, pixels_per_inch: float, side: str = "LEFT") -> dict:
    """
    Measures wrist width using silhouette edge map with a visibility-based
    fallback hierarchy:

        1. Wrist landmark         — scan 15% up toward elbow (ideal)
        2. Mid-forearm            — scan 40% up from wrist toward elbow
        3. Just below elbow       — scan 80% up from wrist toward elbow
        4. Elbow landmark itself  — last resort, widest reading, flagged

    Returns:
        {
            "wrist_midpoint":     (x, y),
            "wristWidth":         float (px, corrected),
            "wristWidth_inches":  float,
            "wristCircumference": float (inches),
            "left_distance":      int,
            "right_distance":     int,
            "scan_level":         str   (which fallback was used)
        }
        or {} on total failure.
    """
    if side == "LEFT":
        wrist_idx = LEFT_WRIST
        elbow_idx = LEFT_ELBOW
    elif side == "RIGHT":
        wrist_idx = RIGHT_WRIST
        elbow_idx = RIGHT_ELBOW
    else:
        print("  [WRIST] Invalid side — must be LEFT or RIGHT.")
        return {}

    if edges is None:
        print("  [WRIST] No edge map supplied — cannot measure wrist.")
        return {}

    h, w = image_bgr.shape[:2]
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB),
    )
    result = pose_res
    if not result.pose_landmarks:
        print("  [WRIST] No pose detected.")
        return {}

    landmarks  = result.pose_landmarks[0]
    wrist_lm   = landmarks[wrist_idx]
    elbow_lm   = landmarks[elbow_idx]

    wrist_vis  = wrist_lm.visibility if wrist_lm.visibility is not None else 0.0
    elbow_vis  = elbow_lm.visibility if elbow_lm.visibility is not None else 0.0

    wrist_px   = (int(wrist_lm.x * w), int(wrist_lm.y * h))
    elbow_px   = (int(elbow_lm.x * w), int(elbow_lm.y * h))
    forearm_px = math.dist(wrist_px, elbow_px)

    # ── Visibility-based scan point hierarchy ─────────────────────────────
    #
    #   Each level records:
    #     t            — how far from wrist toward elbow (0=wrist, 1=elbow)
    #     max_range_f  — max scan range as fraction of forearm length
    #     ratio        — anatomical width ratio at this point
    #     label        — logged so you know which level fired
    #
    # As we move up the forearm the limb gets wider, so ratio and
    # max_range_f both increase accordingly.
    #
    SCAN_LEVELS = [
        # (min_wrist_vis, t,    max_range_f, anatomical_ratio, label)
        (0.5,            0.15, 0.45,        0.18,  "WRIST"),
        (0.3,            0.40, 0.55,        0.22,  "MID_FOREARM"),
        (0.1,            0.80, 0.65,        0.26,  "NEAR_ELBOW"),
        (0.0,            1.00, 0.75,        0.30,  "ELBOW"),
    ]

    scan_level: str   = "WRIST"    # or "ANKLE" in findAnkle
    scan_t:     float = 0.15       # or 0.10 in findAnkle
    max_range:  int   = int(forearm_px * 0.40)   # or shin_px * 0.30 in findAnkle
    anat_ratio: float = 0.11       # or 0.10 in findAnkle

    for min_vis, t, range_f, ratio, label in SCAN_LEVELS:
        if wrist_vis >= min_vis:
            scan_level = label
            scan_t     = t
            max_range  = int(forearm_px * range_f)
            anat_ratio = ratio
            break

    if scan_level is None:
        # Should never reach here given the 0.0 floor, but guard anyway
        print("  [WRIST] Could not select scan level.")
        return {}

    if scan_level != "WRIST":
        print(f"  [WRIST {side}] Low wrist visibility ({wrist_vis:.0%}) "
              f"— falling back to {scan_level} scan.")
    
    cx = int(wrist_px[0] + (elbow_px[0] - wrist_px[0]) * scan_t) 
    cy = int(wrist_px[1] + (elbow_px[1] - wrist_px[1]) * scan_t) 

    shoulder_half_dist = forearm_px * 0.5

    left_d, right_d, left_x, right_x = _scan_width_at_y_limited(
        edges,
        cx,
        cy,
        max_range,
        shoulder_distance=shoulder_half_dist,
        extra_limit_multiplier=0.15,  # Add 15% extra search range
        anatomical_ratio=anat_ratio,
    )
    wrist_width_raw = left_d + right_d

    # ── De-rotate: horizontal scan over a tilted arm reads too wide ───────
    forearm_dx = abs(wrist_lm.x - elbow_lm.x)
    forearm_dy = abs(wrist_lm.y - elbow_lm.y)
    arm_angle  = math.atan2(forearm_dy, forearm_dx) if forearm_dx > 0 else 0.0
    arm_angle  = min(arm_angle, math.radians(60))
    cos_arm    = max(0.5, math.cos(arm_angle))
    wrist_width_corrected = wrist_width_raw * cos_arm

    # If result seems too small, use anatomical estimate
    # Real wrists are typically 15-25% of shoulder width
    min_expected_wrist = shoulder_half_dist * 0.12  # At least 12% of shoulder half-width
    if wrist_width_corrected < min_expected_wrist and wrist_width_corrected > 0:
        print(f"  [WRIST SANITY {side}] Measured width {wrist_width_corrected:.1f}px is suspiciously small, boosting to minimum estimate {min_expected_wrist:.1f}px")
        wrist_width_corrected = min_expected_wrist

    # ── If we scanned above the wrist, subtract expected width growth ─────
    # Each scan level reads a wider part of the forearm. We apply a small
    # taper correction so the final number approximates true wrist width.
    # Approximate forearm taper: ~0.07 inches wider per 10% up the forearm.
    TAPER_PER_T = 0.07   # inches per 10% of forearm length
    taper_inches = (scan_t / 0.10) * TAPER_PER_T
    taper_px     = taper_inches * pixels_per_inch

    wrist_width_final = max(0.0, wrist_width_corrected - taper_px)

    # ── Circumference via Ramanujan ellipse ───────────────────────────────
    wrist_width_inches = wrist_width_final / pixels_per_inch
    a_wrist = wrist_width_inches / 2
    b_wrist = a_wrist / 1.1
    h_wrist = ((a_wrist - b_wrist)**2) / ((a_wrist + b_wrist)**2)
    wrist_circumference = math.pi * (a_wrist + b_wrist) * (
        1 + (3 * h_wrist) / (10 + math.sqrt(4 - 3 * h_wrist))
    )

    print(f"  [WRIST {side}] level={scan_level}  midpoint=({cx},{cy})  "
          f"raw={wrist_width_raw}px  arm_angle={math.degrees(arm_angle):.1f}°  "
          f"taper={taper_px:.1f}px  final={wrist_width_final:.1f}px  "
          f"width={wrist_width_inches:.2f}in  circ={wrist_circumference:.2f}in")

    return {
        "wrist_midpoint":     (cx, cy),
        "wristWidth":         wrist_width_final,
        "wristWidth_inches":  wrist_width_inches,
        "wristCircumference": wrist_circumference,
        "left_distance":      left_d,
        "right_distance":     right_d,
        "scan_level":         scan_level,
    }

def findBicepMidpoint(image_bgr: np.ndarray, pose_res, edges, pixels_per_inch: float, right_side: bool = True) -> tuple:
    h_img, w_img = image_bgr.shape[:2]
    result = pose_res
    if not result.pose_landmarks:
        return (0, 0)
    landmarks = result.pose_landmarks[0]

    if right_side:
        elbow_lm    = landmarks[RIGHT_ELBOW]
        shoulder_lm = landmarks[RIGHT_SHOULDER]
    else:
        elbow_lm    = landmarks[LEFT_ELBOW]
        shoulder_lm = landmarks[LEFT_SHOULDER]

    elbow_px    = (int(elbow_lm.x    * w_img), int(elbow_lm.y    * h_img))
    shoulder_px = (int(shoulder_lm.x * w_img), int(shoulder_lm.y * h_img))
    midpoint    = ((elbow_px[0] + shoulder_px[0]) // 2,
                   (elbow_px[1] + shoulder_px[1]) // 2)
    return midpoint

def findQuadMidpoint(image_bgr: np.ndarray, pose_res, edges, pixels_per_inch: float, right_side: bool = True) -> tuple:
    h_img, w_img = image_bgr.shape[:2]
    result = pose_res
    if not result.pose_landmarks:
        return (0, 0)
    landmarks = result.pose_landmarks[0]

    if right_side:
        hip_lm    = landmarks[RIGHT_HIP]
        knee_lm = landmarks[RIGHT_KNEE]
    else:
        hip_lm    = landmarks[LEFT_HIP]
        knee_lm = landmarks[LEFT_KNEE]

    hip_px    = (int(hip_lm.x    * w_img), int(hip_lm.y    * h_img))
    knee_px = (int(knee_lm.x * w_img), int(knee_lm.y * h_img))
    midpoint    = ((hip_px[0] + knee_px[0]) // 2,
                   (hip_px[1] + knee_px[1]) // 2)
    return midpoint
    
def calcGlobalPPI(face_data: dict, shoulder_data: dict, henus_PPIScale: float, image_h: int, image_w: int) -> float:
    """
    Returns a global PPI average based on previous calculations

    Two checks for face:
      1. Head height must be 5–22% of image height (catches cropped/partial reads)
      2. Face ppi must agree with shoulder and henus ppi within 35% (catches bad landmark placement)

    checks for shoulder:
      1. Shoulder width must be 10–50% of image width (catches cropped/partial reads)
      2. Shoulder ppi must agree with face and henus ppi within 35% (catches bad landmark placement)

    checks for henus:
      1. Henus ppi must agree with face and shoulder ppi within 35% (catches bad landmark placement)
      2. Nothing else its perfect and unbiased.
    """
    def calculateWeights(face_data, shoulder_data, henus_ppi, image_dim):
        """
        Calculates weights (0.0 to 1.0) based on anatomical reliability.
        """
        h, w = image_dim
        w_face, w_shoulder, w_henus = 0.0, 0.0, 0.0
        
        # 1. Face Reliability: Best when the head isn't tilted.
        if face_data.get("pixels_per_inch"):
            # Penalty for extreme tilt (asymmetry in landmarks)
            # Assume face_data contains 'tilt_factor' (0.0 clear - 1.0 extreme)
            tilt_penalty = 1.0 - face_data.get("tilt_factor", 0)
            w_face = 0.8 * tilt_penalty 

        # 2. Shoulder Reliability: Highly volatile due to posing/flexing.
        if shoulder_data.get("pixels_per_inch"):
            # If shoulders are > 45% of image width, user is likely 'crowding' the lens
            width_ratio = shoulder_data["shoulder_width_px"] / w
            crowding_penalty = 1.0 if width_ratio < 0.4 else 0.5
            w_shoulder = 0.6 * crowding_penalty # Lower base weight than face

        # 3. Henus Reliability: The "Perfect" anchor.
        if henus_ppi > 0:
            w_henus = 1.0 

        return w_face, w_shoulder, w_henus
    f_ppi = face_data.get("pixels_per_inch", 0)
    s_ppi = shoulder_data.get("pixels_per_inch", 0)
    h_ppi = henus_PPIScale
    wf, ws, wh = calculateWeights(face_data, shoulder_data, h_ppi, (image_h, image_w))
    if h_ppi > 0:
        if abs(f_ppi - h_ppi) / h_ppi > 0.30: wf *= 0.2
        if abs(s_ppi - h_ppi) / h_ppi > 0.30: ws *= 0.2
    total_weight = wf + ws + wh
    
    if total_weight == 0:
        return 0.0
        
    # Weighted Average Formula: 
    # Global PPI = (Σ (Value * Weight)) / Σ Weights
    global_ppi = (f_ppi * wf + s_ppi * ws + h_ppi * wh) / total_weight
    
    return round(global_ppi, 2)

def compute_edge_map(silhouette_img):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    closed = cv2.morphologyEx(silhouette_img, cv2.MORPH_CLOSE, kernel, iterations=2)
    edges = cv2.Canny(closed, 30, 100)
    return edges

def isVisible(landmark, visibility_threshold=0.5) -> bool:
    if landmark.visibility is None or landmark.visibility < visibility_threshold:
        return False
    return True

def _scan_width_at_y_limited(edges, cx, cy, max_range, shoulder_distance: float = 0.0, sample_rows=7, extra_limit_multiplier=None, anatomical_ratio=0.62):
    h, w = edges.shape[:2]
    half = sample_rows // 2
    extra_limit = int(abs(shoulder_distance) * extra_limit_multiplier) if extra_limit_multiplier is not None else int(abs(shoulder_distance))
    search_limit = min(w, max_range + extra_limit)

    def scan_with_range(search_range, rows):
        left_dists, right_dists = [], []
        for dy in range(-rows, rows + 1):
            y = cy + dy
            if y < 0 or y >= h:
                continue
            row = edges[y, :]

            left_slice = row[max(0, cx - search_range):cx]
            if left_slice.size:
                hits = np.where(left_slice == 255)[0]
                if hits.size:
                    left_dists.append(cx - max(0, cx - search_range) - hits[-1])

            right_slice = row[cx + 1:min(w, cx + search_range)]
            if right_slice.size:
                hits = np.where(right_slice == 255)[0]
                if hits.size:
                    right_dists.append(hits[0] + 1)
        return left_dists, right_dists

    # Pass 1: tight scan, normal rows
    left_dists, right_dists = scan_with_range(max_range, half)

    # Pass 2: extend horizontal range to search_limit
    if not left_dists or not right_dists:
        left_dists, right_dists = scan_with_range(search_limit, half)

    # Pass 3: widen the vertical sample window (edges may be patchy)
    if not left_dists or not right_dists:
        left_dists, right_dists = scan_with_range(search_limit, half * 3)

    # Pass 4: scan multiple Y offsets above/below (waist edge may be
    #          slightly mislocated by belly_y estimation)
    if not left_dists or not right_dists:
        for y_offset in [-15, -10, -5, 5, 10, 15, 20, 25]:
            l, r = scan_with_range(search_limit, half)
            # temporarily shift cy
            shifted_left, shifted_right = [], []
            for dy in range(-half, half + 1):
                y = (cy + y_offset) + dy
                if y < 0 or y >= h:
                    continue
                row = edges[y, :]
                for x in range(cx - 1, max(0, cx - search_limit) - 1, -1):
                    if row[x] == 255:
                        shifted_left.append(cx - x)
                        break
                for x in range(cx + 1, min(w, cx + search_limit)):
                    if row[x] == 255:
                        shifted_right.append(x - cx)
                        break
            if not left_dists and shifted_left:
                left_dists = shifted_left
            if not right_dists and shifted_right:
                right_dists = shifted_right
            if left_dists and right_dists:
                print(f"    [INFO] Edge found at y_offset={y_offset:+d}")
                break

    # Final fallback — anatomical estimate from shoulder distance
    # Average waist is ~62% of shoulder width, so shoulder_distance (half-shoulder)
    # gives us a reasonable per-side estimate
    anatomical_fallback = int(abs(shoulder_distance) * anatomical_ratio)

    if not left_dists and not right_dists:
        print(f"    [WARN] All scans failed at y={cy}. Using anatomical estimate ({anatomical_fallback}px per side).")
        left_d = right_d = anatomical_fallback
    else:
        if not left_dists:
            left_d = anatomical_fallback
            print(f"    [WARN] Left edge not found. Using anatomical estimate ({anatomical_fallback}px).")
        else:
            left_d = int(np.median(np.array(left_dists)))

        if not right_dists:
            right_d = anatomical_fallback
            print(f"    [WARN] Right edge not found. Using anatomical estimate ({anatomical_fallback}px).")
        else:
            right_d = int(np.median(np.array(right_dists)))

    return left_d, right_d, cx - left_d, cx + right_d

# ── Per-image pipeline ─────────────────────────────────────────────────────────

def process_image_api(image_array: np.ndarray, pose_landmarker, face_landmarker, silhouette_landmarker, save_output: bool = False) -> dict:
    """
    API version of process_image that returns measurement data as a dictionary
    instead of showing images.
    """
    img = image_array
    
    if img is None:
        return {"error": "Cannot read image"}
    
    silhouette_img = None

    mp_image = _mediapipe_image_from_bgr(img)
    pose_result = pose_landmarker.detect(mp_image)
    silhouette_result = silhouette_landmarker.detect(mp_image)

    # ── Scale detection ────────────────────────────────────────────────────
    face_data = scanFace(img, face_landmarker, pose_result)   # pass pose for crop retry

    # Always run shoulders — needed for bodyMidpoint
    # regardless of whether face succeeded
    shoulder_data     = scanShoulders(img, pose_result, USER_HEIGHT_INCHES)
    bodyMidpoint      = shoulder_data.get("midpoint")          if shoulder_data else None
    humerus_PPIScale    = humerusScan(img, pose_result)

    globalPPI = calcGlobalPPI(face_data, shoulder_data, humerus_PPIScale, img.shape[0], img.shape[1])

    scale_data      = face_data
    scale_data      = shoulder_data

    if silhouette_result.segmentation_masks:
        mask = silhouette_result.segmentation_masks[0].numpy_view()
        MASK_THRESHOLD = 0.5
        silhouette_img = (mask > MASK_THRESHOLD).astype(np.uint8) * 255
        
        # Convert to clean edge map BEFORE passing to scan functions
        edge_map = compute_edge_map(silhouette_img)
    else:
        print("  [INFO] No silhouette mask detected.")
        edge_map = None # backup canny 

    # ── Pass edges into measurement functions ──────────────────────────────
    wrist_data = findWrist(img, pose_result, edge_map, globalPPI, side=DEFINEDSHOULDER)

    # Pass wrist inches into ankle so it can self-infer if needed
    wrist_inches = wrist_data.get("wristWidth_inches") if wrist_data else None

    insertion_data = {}

    warped_img = None

    if wrist_data and wrist_data.get("wristCircumference"):
        wrist_circ = wrist_data["wristCircumference"]
        pose_landmarks = pose_result.pose_landmarks[0] if pose_result.pose_landmarks else None
        maximumNaturalMuscularPotential = calculate_Berkhan_Formula(USER_HEIGHT_INCHES)
        mcdonald_potential_yearly = mcdonald_yearly_potential(YEARS_TRAINING, MALEBOOL)
        
        PROPORTIONAL_DISTRIBUTION_FORMULA = {
        "Torso": 0.35,
        "Legs": 0.4,
        "Shoulders": 0.1,
        "Arms": 0.1,
        "Neck/Forearms/Calves": 0.05
        }

        muscleGroupsGrowth = calculateMuscleGrowthVol(mcdonald_potential_yearly, PROPORTIONAL_DISTRIBUTION_FORMULA)["muscleGroupsGrowth"]
        
        if pose_landmarks and isVisible(landmark=pose_landmarks[LEFT_ELBOW], visibility_threshold=0.5):
            LBicep_data = findBicepMidpoint(img, pose_result, edge_map, globalPPI, False)

        if pose_landmarks and isVisible(landmark=pose_landmarks[RIGHT_ELBOW], visibility_threshold=0.5):
            RBicep_data = findBicepMidpoint(img, pose_result, edge_map, globalPPI, True)
        
        insertion_data = {}
        cannyMuscleMap = cannyMuscleOutline(img)
        if pose_landmarks:
            h_img, w_img  = img.shape[:2]
            shoulder = (int(pose_landmarks[RIGHT_SHOULDER].x * w_img), int(pose_landmarks[RIGHT_SHOULDER].y * h_img)) 
            elbow    = (int(pose_landmarks[RIGHT_ELBOW].x    * w_img), int(pose_landmarks[RIGHT_ELBOW].y    * h_img)) 
            wrist    = (int(pose_landmarks[RIGHT_WRIST].x    * w_img), int(pose_landmarks[RIGHT_WRIST].y    * h_img))

            # 2. Calculate side lengths
            a = math.dist(shoulder, elbow)  # Upper arm
            b = math.dist(elbow, wrist)     # Forearm
            c = math.dist(shoulder, wrist)  # Distance from Shoulder to Wrist

            # 3. Calculate the Angle (Law of Cosines)
            # Ensure the value is clamped between -1 and 1 to avoid math domain errors
            cos_theta = (a**2 + b**2 - c**2) / (2 * a * b)
            cos_theta = max(-1, min(1, cos_theta)) 

            elbowAngle = math.acos(cos_theta)

            imageWarps = {}

            # 4. Flex Check
            scanner = RayCastScanner()
            warped_img = img

            if math.degrees(elbowAngle) < 90:

                # ── LEFT arm ──────────────────────────────────────────────────
                if pose_landmarks and isVisible(pose_landmarks[LEFT_ELBOW], 0.5):
                    LBicep_data = findBicepMidpoint(img, pose_result, edge_map, globalPPI, False)
                    marks = get_bone_vector(pose_landmarks, LEFT_SHOULDER, LEFT_ELBOW, w_img, h_img)

                    if marks is not None and edge_map is not None:
                        ls, le = marks

                        # Angle from landmarks — single source of truth for both warps
                        bicep_angle_L = compute_humerus_angle(ls, le)

                        # ── 1. Deltoid first ──────────────────────────────────
                        warped_img, _, delt_terminus_L, delt_angle_L = deltoidWarp(
                            warped_img, ls, le, edge_map, scanner, globalPPI,
                            pose_landmarks=pose_landmarks, w_img=w_img, h_img=h_img,
                            bicep_angle=bicep_angle_L, side="LEFT",
                        )

                        # ── 2. True insertions → bicep (delt-gated) ───────────
                        insertion_data["LEFT_BICEP"] = findTrueInsertions(
                            silhouette_img, cannyMuscleMap,
                            ls, le, LBicep_data, ppi=globalPPI,
                        )

                        wristPoint = (int(pose_landmarks[LEFT_WRIST].x * w_img), int(pose_landmarks[LEFT_WRIST].y * h_img))

                        warped_img, _, _ = bicepAdaptAndWarp(
                            warped_img,
                            insertion_data["LEFT_BICEP"]["positive_peak"],
                            insertion_data["LEFT_BICEP"]["negative_peak"],
                            wristPoint,
                            edge_map, scanner, ppi=globalPPI, side="LEFT",
                            delt_terminus=delt_terminus_L,
                            delt_scan_dir = delt_angle_L
                        )
                        # ── 3. Tricep (posterior surface, opposite scan dir) ───
                        insertion_data["LEFT_TRICEP"] = findTrueInsertions(
                            silhouette_img, cannyMuscleMap,
                            ls, le, LBicep_data, ppi=globalPPI,
                        )
 
                        warped_img, _, _ = tricepAdaptAndWarp(
                            warped_img,
                            insertion_data["LEFT_TRICEP"]["positive_peak"],
                            insertion_data["LEFT_TRICEP"]["negative_peak"],
                            wristPoint,
                            edge_map, scanner, ppi=globalPPI, side="LEFT",
                            delt_terminus=delt_terminus_L,
                            delt_scan_dir=delt_angle_L
                        )

                # ── RIGHT arm ─────────────────────────────────────────────────
                if pose_landmarks and isVisible(pose_landmarks[RIGHT_ELBOW], 0.5):
                    RBicep_data = findBicepMidpoint(img, pose_result, edge_map, globalPPI, True)
                    marks = get_bone_vector(pose_landmarks, RIGHT_SHOULDER, RIGHT_ELBOW, w_img, h_img)

                    if marks is not None and edge_map is not None:
                        rs, re = marks

                        bicep_angle_R = compute_humerus_angle(rs, re)

                        # ── 1. Deltoid first ──────────────────────────────────
                        warped_img, _, delt_terminus_R, delt_angle_R = deltoidWarp(
                            warped_img, rs, re, edge_map, scanner, globalPPI,
                            pose_landmarks=pose_landmarks, w_img=w_img, h_img=h_img,
                            bicep_angle=bicep_angle_R, side="RIGHT",
                        )

                        # ── 2. True insertions → bicep (delt-gated) ───────────
                        insertion_data["RIGHT_BICEP"] = findTrueInsertions(
                            silhouette_img, cannyMuscleMap,
                            rs, re, RBicep_data, ppi=globalPPI,
                        )

                        wristPoint = (int(pose_landmarks[RIGHT_WRIST].x * w_img), int(pose_landmarks[RIGHT_WRIST].y * h_img))

                        warped_img, _, _ = bicepAdaptAndWarp(
                            warped_img,
                            insertion_data["RIGHT_BICEP"]["positive_peak"],
                            insertion_data["RIGHT_BICEP"]["negative_peak"],
                            wristPoint,
                            edge_map, scanner, ppi=globalPPI, side="RIGHT",
                            delt_terminus=delt_terminus_R,
                            delt_scan_dir = delt_angle_R
                        )
                        # ── 3. Tricep (posterior surface, opposite scan dir) ───
                        insertion_data["RIGHT_TRICEP"] = findTrueInsertions(
                            silhouette_img, cannyMuscleMap,
                            rs, re, RBicep_data, ppi=globalPPI,
                        )
 
                        warped_img, _, _ = tricepAdaptAndWarp(
                            warped_img,
                            insertion_data["RIGHT_TRICEP"]["positive_peak"],
                            insertion_data["RIGHT_TRICEP"]["negative_peak"],
                            wristPoint,
                            edge_map, scanner, ppi=globalPPI, side="RIGHT",
                            delt_terminus=delt_terminus_R,
                            delt_scan_dir=delt_angle_R
                        )


    # Encode annotated image as base64
    if warped_img is not None:
        # -----------------------------------
        success, buffer = cv2.imencode('.jpg', warped_img)
        cv2.imwrite("output.jpg", warped_img) #debug
    else:
        return {"error": "No image to encode"}
    if not success:
        img_base64 = ""
    else:
        img_base64 = base64.b64encode(buffer).decode('utf-8')

    # Return data as dictionary instead of saving to file
    result = {
        "success": True,
        "image": f"data:image/jpeg;base64,{img_base64}",
        "measurements": _make_serializable({
            "wrist_data": wrist_data,
            "face_data": face_data,
            "shoulder_data": shoulder_data,
            "global_ppi": globalPPI,
            "insertion_data": insertion_data,
        })
    }
    
    return result

# ─────────────────────────────────────────────────────────────────────────────
# FastAPI Setup
# ─────────────────────────────────────────────────────────────────────────────

# Global state for landmarkers (initialized on startup)
pose_landmarker = None
face_landmarker = None
silhouette_landmarker = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage MediaPipe model lifecycle using modern FastAPI lifespan."""
    global pose_landmarker, face_landmarker, silhouette_landmarker
    
    # Startup
    print("Initializing MediaPipe models...")
    ensure_model(WRIST_MODEL_URL, WRIST_MODEL_PATH)
    ensure_model(FACE_MODEL_URL, FACE_MODEL_PATH)

    silhouette_options = PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(WRIST_MODEL_PATH)),
        running_mode=RunningMode.IMAGE,
        num_poses=1,
        output_segmentation_masks=True,
    )

    pose_options = PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(WRIST_MODEL_PATH)),
        running_mode=RunningMode.IMAGE,
        num_poses=1,
    )
    
    face_options = FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(FACE_MODEL_PATH)),
        running_mode=RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.3, 
        min_face_presence_confidence=0.3
    )

    pose_landmarker = PoseLandmarker.create_from_options(pose_options)
    face_landmarker = FaceLandmarker.create_from_options(face_options)
    silhouette_landmarker = PoseLandmarker.create_from_options(silhouette_options)
    
    print("MediaPipe models loaded successfully!")
    
    yield
    
    # Shutdown
    if pose_landmarker:
        pose_landmarker.close()
    if face_landmarker:
        face_landmarker.close()
    if silhouette_landmarker:
        silhouette_landmarker.close()
    print("MediaPipe models closed.")


app = FastAPI(
    title="Gym Photo Editor API",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}


@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    """
    Analyze an uploaded image and return measurement data.
    
    Parameters:
    - file: Image file (jpg, png, webp, etc.)
    
    Returns:
    - JSON with measurement results (wrist data, face data, shoulder data, etc.)
    - On any error, returns the original image sent to it as a fallback
    """
    global pose_landmarker, face_landmarker, silhouette_landmarker
    img = None
    
    try:
        if pose_landmarker is None:
            raise HTTPException(status_code=503, detail="Models not initialized")
        
        # Read the uploaded file
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        # Process the image
        result = process_image_api(
            img, 
            pose_landmarker, 
            face_landmarker, 
            silhouette_landmarker,
            save_output=False
        )
        
        return result
        
    except HTTPException as e:
        # For model init errors, re-raise without fallback
        if e.status_code == 503:
            raise e
        # For any other error, try to return original image
        if img is not None:
            try:
                success, buffer = cv2.imencode('.jpg', img)
                if success:
                    img_base64 = base64.b64encode(buffer).decode('utf-8')
                    return {
                        "success": False,
                        "error": str(e.detail),
                        "image": f"data:image/jpeg;base64,{img_base64}"
                    }
            except:
                pass
        raise e
    except Exception as e:
        print(f"Error processing image: {e}")
        traceback.print_exc()
        # Fallback: return the original image
        if img is not None:
            try:
                success, buffer = cv2.imencode('.jpg', img)
                if success:
                    img_base64 = base64.b64encode(buffer).decode('utf-8')
                    return {
                        "success": False,
                        "error": str(e),
                        "image": f"data:image/jpeg;base64,{img_base64}"
                    }
            except:
                pass
        # If we can't encode the image, raise an HTTPException
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

def run_server():
    """Run the FastAPI server"""
    uvicorn.run(app, host="localhost", port=4000)

def compute_humerus_angle(shoulder_px: np.ndarray, elbow_px: np.ndarray) -> float:
    """Humerus angle in degrees. Single source of truth for both warps."""
    return math.degrees(math.atan2(
        float(elbow_px[1]) - float(shoulder_px[1]),
        float(elbow_px[0]) - float(shoulder_px[0]),
    ))


def _project_onto_bone(point_px, origin_px, terminus_px) -> float:
    """
    Normalised t ∈ [0, 1] of point_px projected onto [origin_px → terminus_px].
    Accepts 2- or 3-element tuples/arrays — only x,y are used.
    """
    o  = np.asarray(origin_px[:2],   dtype=float)
    e  = np.asarray(terminus_px[:2], dtype=float)
    p  = np.asarray(point_px[:2],    dtype=float)
    bv = e - o
    ls = float(np.dot(bv, bv))
    if ls < 1e-6:
        return 0.0
    return float(np.clip(np.dot(p - o, bv) / ls, 0.0, 1.0))

def tricepAdaptAndWarp(image, originPoint, terminusPoint, wristPoint,
                       edge_map, scanner, ppi, ml_growth=None,
                       mu=0.45, sigma=0.20, side="RIGHT",
                       delt_terminus=None, delt_scan_dir=None):
    if ml_growth is None:
        PROPORTIONAL_DISTRIBUTION_FORMULA = {
            "Torso": 0.35, "Legs": 0.4, "Shoulders": 0.1,
            "Arms": 0.1,   "Neck/Forearms/Calves": 0.05,
        }
        ml_growth = calculateMuscleGrowthVol(
            mcdonald_yearly_potential(YEARS_TRAINING, MALEBOOL),
            PROPORTIONAL_DISTRIBUTION_FORMULA,
        )["muscleGroupsGrowth"]["Arms"] / 2
 
    tricepAngle_rad = math.atan2(
        terminusPoint[1] - originPoint[1],
        terminusPoint[0] - originPoint[0],
    )
    tricepAngle_deg = math.degrees(tricepAngle_rad)
 
    # ── Scan direction: CW perpendicular — the POSTERIOR side ────────────────
    # bicep uses (-sin θ, cos θ) for RIGHT; tricep uses the opposite:
    # RIGHT tricep: ( sin θ, -cos θ)
    # LEFT  tricep: (-sin θ,  cos θ)  — same flip convention as bicep but inverted
    if side == "RIGHT":
        scan_dir = np.array(
            [math.sin(tricepAngle_rad), -math.cos(tricepAngle_rad)],
            dtype=float,
        )
    else:
        scan_dir = np.array(
            [-math.sin(tricepAngle_rad), math.cos(tricepAngle_rad)],
            dtype=float,
        )
 
    # ── Sanity-check: scan_dir must point AWAY from the wrist ────────────────
    # For the tricep the posterior face is the side that does NOT face the
    # wrist, so we negate the bicep logic: if scan_dir is co-directional with
    # wrist_perp (i.e. it accidentally points toward the wrist / bicep side),
    # flip it.
    bone_vec  = np.array(terminusPoint, dtype=float) - np.array(originPoint, dtype=float)
    bone_unit = bone_vec / (np.linalg.norm(bone_vec) + 1e-9)
    wrist_vec = np.array(wristPoint, dtype=float) - np.array(originPoint, dtype=float)
    wrist_perp = wrist_vec - np.dot(wrist_vec, bone_unit) * bone_unit
    if np.dot(wrist_perp, scan_dir) > 0:   # ← INVERTED vs bicep (> instead of <)
        scan_dir = -scan_dir
        print(
            f"tricepAdaptAndWarp [{side}]: scan_dir flipped to point away from wrist "
            f"→ ({scan_dir[0]:.3f}, {scan_dir[1]:.3f})"
        )
 
    # ── Scan the posterior muscle distribution ────────────────────────────────
    dist_data = scanner.scanMuscleForDistribution(
        edge_map,
        originPoint,
        terminusPoint,
        start_pct=0.2, end_pct=0.6,
        direction_override=scan_dir,
    )
 
    # ── Pixel amplitude from volume model (reuses bicepAdapt) ────────────────
    # bicepAdapt is side-direction-agnostic — it calls bicepPeakFinder which
    # uses scan_bipeak internally.  For the tricep we pass the posterior side
    # directly via a negated side label so scan_bipeak targets the right face.
    tricep_side_label = "LEFT" if side == "RIGHT" else "RIGHT"  # invert for posterior
    pixels_added = bicepAdapt(
        originPoint, terminusPoint, edge_map, scanner, ppi,
        ml_growth, tricepAngle_rad, side=tricep_side_label,
    )
 
    # ── Deltoid taper gating (same logic as bicep) ────────────────────────────
    _TAPER_WIDTH = 0.10
    t_start = 0.0
    if delt_terminus is not None and delt_scan_dir is not None:
        t_raw = _project_onto_bone(delt_terminus, originPoint, terminusPoint)
        if np.dot(delt_scan_dir, scan_dir) > 0:
            t_start = max(0.0, t_raw - _TAPER_WIDTH)
            print(
                f"tricepAdaptAndWarp [{side}]: same-side delt "
                f"→ gating tricep taper at t={t_start:.3f}"
            )
        else:
            print(
                f"tricepAdaptAndWarp [{side}]: opposite-side delt "
                f"→ no gating applied"
            )
 
    # ── Apply the warp ────────────────────────────────────────────────────────
    warped_image = apply_gaussian_warp(
        image, originPoint, terminusPoint,
        amplitude=pixels_added,
        mu=mu, sigma=sigma,
        dist_data=dist_data,
        side_dir=scan_dir,
        t_start=t_start,
    )
 
    print(
        f"tricepAdaptAndWarp [{side}]: "
        f"tricepAngle={tricepAngle_deg:.1f}°  "
        f"pixels_added={pixels_added:.2f}  "
        f"scan_dir=({scan_dir[0]:.3f}, {scan_dir[1]:.3f})"
    )
 
    return warped_image, tricepAngle_deg, pixels_added

#------------------------Muscle Growth Math---------------------------------------------------------------

def get_shifted_vector(p_start, p_end, offset_px, shift_left=True):
    """
    Shifts a bone vector perpendicular to its direction.
    In screen space (Y-down): 
    Left shift = (-dy, dx), Right shift = (dy, -dx)
    """
    dx = p_end[0] - p_start[0]
    dy = p_end[1] - p_start[1]
    mag = np.linalg.norm([dx, dy])
    
    if mag == 0: return p_start, p_end
    
    # Unit normal components
    nx, ny = (-dy / mag, dx / mag) if shift_left else (dy / mag, -dx / mag)
    
    shifted_start = (int(p_start[0] + nx * offset_px), int(p_start[1] + ny * offset_px))
    shifted_end   = (int(p_end[0] + nx * offset_px), int(p_end[1] + ny * offset_px))
    
    return shifted_start, shifted_end

def calculate_Berkhan_Formula(height):
    """
    Calculates Maximum Lean Body Mass Potential.
    (Height in centimeters – 100) = Body weight in kilograms @ 5-6% body fat.
    """
    lbm_kg = ((height / 0.393701) - 100)
    lbm_lbs = lbm_kg * 2.20462  # convert kg to lbs
    return lbm_lbs
  
def calculateMuscleGrowthVol(lbs, muscle_growth_ml: dict):
    """
    Estimates muscle growth volume from mass in pounds
    """
    MUSCLE_DENSITY = 1.06 # g/mL, average density of human muscle
    grams = lbs * 453.592
    ml = grams / MUSCLE_DENSITY
    muscleGroupsGrowth = {}
    for body_part, proportion in muscle_growth_ml.items():
        volume_growth_ml = ml * proportion
        muscleGroupsGrowth[body_part] = volume_growth_ml
        print(f"  {body_part}: {volume_growth_ml:.2f} mL of muscle growth in the next year")
    return {
        "total_growth_ml": sum(muscleGroupsGrowth.values()),
        "muscleGroupsGrowth": muscleGroupsGrowth
    }

def mcdonald_yearly_potential(years_training, maleBool):
    """
    Lyle McDonald's model for muscle gain potential per year.
    Returns potential lbs of muscle gain per year.
    """
    potentialM = [20, 10, 5, 2.5, 1] # Year
    potentialF = [10, 5, 2.5, 1, 0.5] # Year
    if maleBool:
        return potentialM[years_training]
    else:
        return potentialF[years_training]
    
def get_bone_vector(landmarks, start_idx, end_idx, w, h, thresh=0.5):
    """Returns (start_px, end_px) if both are visible, else None."""
    s = landmarks[start_idx]
    e = landmarks[end_idx]
    if s.visibility < thresh or e.visibility < thresh:
        return None
    return (np.array([s.x * w, s.y * h]), np.array([e.x * w, e.y * h]))

#------------------------------------------------- bicep growth functions------------------------------------------------------

def bicepAdapt(originPoint, terminusPoint, edge_map, scanner, ppi, ml_growth, bicepAngle, side="RIGHT"):
    peak_data = bicepPeakFinder(originPoint, terminusPoint, edge_map, scanner, bicepAngle, side=side)
    radiusAtPeak = float(peak_data.get("max_thickness", 0) or 0.0)
    if radiusAtPeak <= 0 or ppi <= 0:
        return 0.0

    radiusAtPeakInches = radiusAtPeak / ppi
    bicep_length_inches = math.dist(originPoint, terminusPoint) / ppi
    if bicep_length_inches <= 0:
        return 0.0

    volume_ml = bicepVolumeCalculator(radiusAtPeakInches, bicep_length_inches)
    if volume_ml <= 0:
        return 0.0

    pixelsAdded = prolateSpheroidVolumeToPixels(volume_ml, ml_growth, radiusAtPeak)
    return pixelsAdded

def bicepPeakFinder(originPoint, terminusPoint, edge_map, scanner, bicepAngle, side="RIGHT"):
    """
    Specialized scan for bicep peak that looks for the most protruding point
    on the anterior side of the arm (relative to the bone vector) within a
    short distance from the bone.
    
    Args:
        side: "LEFT" or "RIGHT" to ensure scan direction points toward bicep
    """
    if not hasattr(scanner, "scan_bipeak"):
        return {"max_thickness": 0}

    raw_result = scanner.scan_bipeak(
        edge_map,
        originPoint,
        terminusPoint,
        search_window=(0.2, 0.6),
        side=side,
    )

    if not raw_result:
        # Fall back to the generic scan if the specialized bicep scan fails.
        fallback = scanner.scan(
            edge_map,
            originPoint,
            terminusPoint,
            start_pct=0.2,
            end_pct=0.6,
        )
        perp_dists = fallback.get("perp_dists", [])
        return {
            "max_thickness": float(np.max(perp_dists)) if perp_dists else 0.0
        }

    thickness = raw_result.get("max_thickness", 0)
    if not thickness and hasattr(scanner, "scan"):
        fallback = scanner.scan(
            edge_map,
            originPoint,
            terminusPoint,
            start_pct=0.2,
            end_pct=0.6,
        )
        perp_dists = fallback.get("perp_dists", [])
        thickness = float(np.max(perp_dists)) if perp_dists else 0.0

    return {"max_thickness": float(thickness)}

def bicepVolumeCalculator(armRadiusAtPeak, bicep_length_inches):
    a = armRadiusAtPeak
    b = bicep_length_inches / 2
    V_cubic_inches = (4/3) * math.pi * (a**2) * b
    return V_cubic_inches * 16.387

def prolateSpheroidVolumeToPixels(initialVolml, additionalVolml, radius_px):
    if initialVolml <= 0 or radius_px <= 0:
        return 0.0
    ratio = (initialVolml + additionalVolml) / initialVolml
    if ratio <= 0:
        return 0.0
    pixelsAdded = 2 * ((ratio ** (1 / 2)) - 1) * radius_px
    return pixelsAdded

def _unit_normal(originPoint, terminusPoint):
    """
    Returns the unit perpendicular vector (left-hand normal) of the bone vector.
    Matches the scanAngle convention: bicepAngle - π/2  →  (-sin θ, cos θ)
    """
    dx = terminusPoint[0] - originPoint[0]
    dy = terminusPoint[1] - originPoint[1]
    length = math.hypot(dx, dy)
    # Unit bone vector
    ux, uy = dx / length, dy / length
    # Perpendicular (rotate 90° CCW = anterior side of arm)
    return (-uy, ux)                          # (−sin θ, cos θ)    

def build_displacement_maps(image_shape, originPoint, terminusPoint,
                            amplitude, mu=0.45, sigma=0.20,
                            transverse_sigma=80.0,
                            blur_kernel=(9, 9),
                            dist_data=None,
                            side_dir=None,
                            mask_transition_px=80.0,
                            t_start=0.0):          # ← suppresses warp for t < t_start
    H, W = image_shape[:2]

    ox, oy     = originPoint
    dx         = terminusPoint[0] - ox
    dy         = terminusPoint[1] - oy
    seg_len_sq = dx * dx + dy * dy

    grid_x, grid_y = np.meshgrid(
        np.arange(W, dtype=np.float32),
        np.arange(H, dtype=np.float32),
    )

    px = grid_x - ox
    py = grid_y - oy

    t_map  = (px * dx + py * dy) / seg_len_sq
    proj_x = t_map * dx
    proj_y = t_map * dy
    out_x  = px - proj_x
    out_y  = py - proj_y

    perp_dist  = np.sqrt(out_x ** 2 + out_y ** 2)
    safe_dist  = np.where(perp_dist > 1e-6, perp_dist, 1.0)
    unit_out_x = out_x / safe_dist
    unit_out_y = out_y / safe_dist

    if side_dir is not None:
        lx, ly   = float(side_dir[0]), float(side_dir[1])
        side_dot = out_x * lx + out_y * ly
        side_mask = (1.0 / (1.0 + np.exp(-side_dot / mask_transition_px))).astype(np.float32)
    else:
        bone_len    = max(math.hypot(dx, dy), 1e-6)
        signed_dist = (dx * py - dy * px) / bone_len
        side_mask   = (1.0 / (1.0 + np.exp(-signed_dist / mask_transition_px))).astype(np.float32)

    transverse_falloff = np.exp(-perp_dist ** 2 / (2.0 * transverse_sigma ** 2))

    if (
        dist_data is not None
        and dist_data["normalized_profile"].size > 1
        and dist_data["peak_dist_px"] > 1e-3
    ):
        longitudinal_g = np.interp(
            t_map,
            dist_data["t_values"],
            dist_data["normalized_profile"],
        ).astype(np.float32)
    else:
        longitudinal_g = np.exp(-((t_map - mu) ** 2) / (2.0 * sigma ** 2))

    taper_width = 0.12 # Slightly wider for a smoother physical transition

    # 1. Get the linear raw tapers
    raw_o = np.clip((t_map - t_start) / taper_width, 0.0, 1.0)
    raw_t = np.clip((1.0 - t_map)      / taper_width, 0.0, 1.0)
    
    # 2. Apply Smoothstep (Hermite interpolation) for seamless C1 continuity
    # This turns the hard 'V' crease into a smooth 'U' curve
    origin_taper = raw_o * raw_o * (3.0 - 2.0 * raw_o)
    terminus_taper = raw_t * raw_t * (3.0 - 2.0 * raw_t)
    
    longitudinal_g = longitudinal_g * origin_taper * terminus_taper

    mag_map = amplitude * side_mask * transverse_falloff * longitudinal_g

    map_x = (grid_x - mag_map * unit_out_x).astype(np.float32)
    map_y = (grid_y - mag_map * unit_out_y).astype(np.float32)

    if blur_kernel is not None:
        map_x = cv2.GaussianBlur(map_x, blur_kernel, 0)
        map_y = cv2.GaussianBlur(map_y, blur_kernel, 0)

    return map_x, map_y

def apply_gaussian_warp(image, originPoint, terminusPoint,
                        amplitude, mu=0.45, sigma=0.20,
                        interpolation=cv2.INTER_LANCZOS4, # <--- UPGRADED
                        border_mode=cv2.BORDER_REFLECT_101,
                        dist_data=None,
                        side_dir=None,
                        t_start=0.0):          
    
    # 1. Get the displacement maps
    map_x, map_y = build_displacement_maps(
        image.shape, originPoint, terminusPoint,
        amplitude, mu, sigma, transverse_sigma=80.0,
        dist_data=dist_data,
        side_dir=side_dir,
        t_start=t_start,
    )

    map_x = cv2.GaussianBlur(map_x, (41, 41), 0)
    map_y = cv2.GaussianBlur(map_y, (41, 41), 0)
    
    # 3. Perform the warp using the ironed-out maps
    warped = cv2.remap(image, map_x, map_y, interpolation, borderMode=border_mode)

    return warped

# ── New helper: mirrors bicepAdapt exactly ────────────────────────────────────

def deltoidAdapt(delt_origin, delt_terminus, edge_map, scanner,
                 ppi, ml_growth, scan_dir, side="RIGHT",
                 dist_data=None):          # ← accept pre-computed scan
    """
    If dist_data is provided (from the detected-endpoint scan), uses it
    directly rather than scanning again.
    """
    if dist_data is None:
        dist_data = scanner.scanMuscleForDistribution(
            edge_map, delt_origin, delt_terminus,
            start_pct=0.0, end_pct=1.0,
            direction_override=scan_dir,
        )

    radius_px = dist_data["peak_dist_px"]
    if radius_px <= 0 or ppi <= 0:
        return 0.0, dist_data

    insertion_len_px = float(np.linalg.norm(delt_terminus - delt_origin))
    radius_in  = radius_px / ppi
    insert_in  = insertion_len_px / ppi
    b          = insert_in / 2.0
    V0_ml      = (2.0 / 3.0) * math.pi * (radius_in ** 2) * b * 16.387

    if V0_ml <= 0:
        return 0.0, dist_data

    pixels_added = prolateSpheroidVolumeToPixels(V0_ml, ml_growth, radius_px)
    return pixels_added, dist_data

# ── Refactored deltoidWarp ────────────────────────────────────────────────────

def _detect_delt_endpoints(
    dist_data_probe:  dict,
    probe_origin:     np.ndarray,
    probe_terminus:   np.ndarray,
    threshold:        float = 0.15,   # proximal: first sample above this
    distal_threshold: float = 0.40,   # distal: stop when profile falls to this fraction of peak
    smooth_window:    int   = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Proximal end — walk forward until profile rises above `threshold`.

    Distal end   — walk forward from the deltoid peak; stop at whichever
                   fires first:
                     1. Inflection valley  (smooth[i+1] > smooth[i])
                        → shoulder/bicep boundary when bicep is flexed.
                     2. `distal_threshold` crossing  (smooth[i] < distal_threshold)
                        → natural deltoid edge when tricep side is smooth/unflexed.
                        A higher value than `threshold` so it trips well before the
                        muscle disappears entirely, avoiding the too-far-down problem.
    """
    norm      = dist_data_probe["normalized_profile"]
    t_vals    = dist_data_probe["t_values"]
    probe_vec = probe_terminus - probe_origin

    if norm.size < 3:
        return probe_origin.copy(), probe_terminus.copy()

    # ── Smooth to suppress noise ───────────────────────────────────────────
    if norm.size >= smooth_window and smooth_window > 1:
        kernel = np.ones(smooth_window, dtype=float) / smooth_window
        smooth = np.convolve(norm, kernel, mode="same")
    else:
        smooth = norm.copy()

    # ── Proximal end ───────────────────────────────────────────────────────
    proximal_t = float(t_vals[0])
    for i in range(len(smooth)):
        if smooth[i] >= threshold:
            proximal_t = float(t_vals[i])
            break

    # ── Deltoid peak ───────────────────────────────────────────────────────
    peak_idx = int(np.argmax(smooth))

    # ── Distal end ────────────────────────────────────────────────────────
    distal_t = float(t_vals[-1])   # safe default

    if peak_idx < len(smooth) - 2:
        for i in range(peak_idx + 1, len(smooth) - 1):

            # ── Stop 1: distal_threshold ──────────────────────────────────
            # Fires on both sides of the arm.
            # On the tricep side (smooth profile) this is the primary stop —
            # the profile descends monotonically and crosses 40% of peak
            # at the natural edge of the deltoid belly.
            # On the bicep side the inflection usually fires first, but this
            # acts as a safety net if the valley is unusually shallow.
            if smooth[i] < distal_threshold:
                distal_t = float(t_vals[i])
                print(
                    f"_detect_delt_endpoints: distal stop via threshold "
                    f"({smooth[i]:.2f} < {distal_threshold}) at t={distal_t:.3f}"
                )
                break

            # ── Stop 2: inflection valley ─────────────────────────────────
            # Profile was falling, now rises → shoulder/bicep valley.
            # Dominant on the bicep/anterior side when the arm is flexed.
            if smooth[i + 1] > smooth[i]:
                distal_t = float(t_vals[i])
                print(
                    f"_detect_delt_endpoints: distal stop via inflection "
                    f"at t={distal_t:.3f}"
                )
                break
    else:
        # Peak right at probe edge — walk backward from end.
        for i in range(len(smooth) - 1, peak_idx - 1, -1):
            if smooth[i] >= distal_threshold:
                distal_t = float(t_vals[i])
                break

    delt_origin   = probe_origin + proximal_t * probe_vec
    delt_terminus = probe_origin + distal_t   * probe_vec
    return delt_origin, delt_terminus


def deltoidWarp(
    image, shoulder_pt, elbow_pt, edge_map, scanner, ppi,
    pose_landmarks, w_img, h_img,
    bicep_angle,            # kept for API compat but no longer drives scan_dir
    ml_growth=0.0,
    side="RIGHT",
    interpolation=cv2.INTER_LINEAR,
    border_mode=cv2.BORDER_REFLECT_101,
    endpoint_threshold=0.15,
) -> tuple:

    # ── Resolve ml_growth ─────────────────────────────────────────────────────
    if ml_growth == 0.0:
        PROPORTIONAL_DISTRIBUTION_FORMULA = {
            "Torso": 0.35, "Legs": 0.40, "Shoulders": 0.10,
            "Arms": 0.10, "Neck/Forearms/Calves": 0.05,
        }
        growth_data = calculateMuscleGrowthVol(
            mcdonald_yearly_potential(YEARS_TRAINING, MALEBOOL),
            PROPORTIONAL_DISTRIBUTION_FORMULA,
        )
        ml_growth = growth_data["muscleGroupsGrowth"]["Shoulders"] / 2

    shoulder_pt = np.asarray(shoulder_pt, dtype=float)
    elbow_pt    = np.asarray(elbow_pt,    dtype=float)
    humerus_vec = elbow_pt - shoulder_pt

    # ── Scan direction: same convention as scan_bipeak / _unit_normal ──────────
    #
    #   _unit_normal returns (-sin θ, cos θ) — the CCW perpendicular to the
    #   bone vector.  For the RIGHT arm this points toward the person's right
    #   (image left), which is the lateral/anterior face of the deltoid.
    #   The LEFT arm flips it, exactly as scan_bipeak does.
    #
    #   IMPORTANT: do NOT use [sin, -cos] here — that is the CW perpendicular
    #   and points into the body for the right arm, making the probe miss the
    #   deltoid surface entirely.
    #
    scan_dir = np.array(_unit_normal(shoulder_pt, elbow_pt), dtype=float)
    if side == "LEFT":
        scan_dir = -scan_dir

    print(
        f"deltoidWarp [{side}]: "
        f"bone=({humerus_vec[0]:.1f}, {humerus_vec[1]:.1f})  "
        f"scan_dir=({scan_dir[0]:.3f}, {scan_dir[1]:.3f})"
    )

    # ── Pass 1: wide probe scan to find actual muscle endpoints ───────────────
    #
    #   Reach 30 % of the humerus length ABOVE the shoulder (caps over acromion)
    #   and 65 % BELOW (well past the deltoid tuberosity) so the threshold walk
    #   always finds both edges rather than clipping at a geometric guess.
    #
    probe_origin   = shoulder_pt - 0.30 * humerus_vec
    probe_terminus = shoulder_pt + 0.65 * humerus_vec

    dist_data_probe = scanner.scanMuscleForDistribution(
        edge_map,
        probe_origin,
        probe_terminus,
        start_pct=0.0,
        end_pct=1.0,
        direction_override=scan_dir,
    )

    # ── Detect where the deltoid profile actually starts and stops ────────────
    delt_origin, delt_terminus = _detect_delt_endpoints(
        dist_data_probe,
        probe_origin,
        probe_terminus,
        threshold=endpoint_threshold,
    )

    print(
        f"deltoidWarp [{side}]: "
        f"probe span={np.linalg.norm(probe_terminus - probe_origin):.0f}px  "
        f"detected span={np.linalg.norm(delt_terminus - delt_origin):.0f}px  "
        f"origin offset={np.linalg.norm(delt_origin - shoulder_pt):.0f}px above shoulder  "
        f"terminus offset={np.linalg.norm(delt_terminus - shoulder_pt):.0f}px below shoulder"
    )

    # ── Pass 2: clean scan over the detected span only ────────────────────────
    #
    #   Re-scanning over [delt_origin, delt_terminus] means t_values go 0→1
    #   exactly over the real muscle belly — so the taper in
    #   build_displacement_maps zeros out at the true muscle edges, not at
    #   geometric guesses.
    #
    dist_data = scanner.scanMuscleForDistribution(
        edge_map,
        delt_origin,
        delt_terminus,
        start_pct=0.0,
        end_pct=1.0,
        direction_override=scan_dir,
    )

    # ── Volume → pixel amplitude (hemi-ellipsoid → prolateSpheroid) ───────────
    pixels_added, dist_data = deltoidAdapt(
        delt_origin, delt_terminus,
        edge_map, scanner,
        ppi, ml_growth,
        scan_dir, side=side,
        dist_data=dist_data,
    )

    if pixels_added <= 0:
        print(f"deltoidWarp [{side}]: no surface found — returning original image")
        # In deltoidWarp, replace:
        return image, 1.0, delt_terminus, scan_dir

    # ── Warp over the detected span ───────────────────────────────────────────
    warped = apply_gaussian_warp(
        image,
        delt_origin,
        delt_terminus,
        amplitude=pixels_added,
        mu=0.45,
        sigma=0.20,
        dist_data=dist_data,
        side_dir=scan_dir,
    )

    radius_px = dist_data["peak_dist_px"]
    M = ((radius_px + pixels_added) / radius_px) if radius_px > 0 else 1.0

    print(
        f"deltoidWarp [{side}]:  "
        f"pixels_added={pixels_added:.2f}  radius={radius_px/ppi:.3f}in  M={M:.4f}"
    )

    return warped, M, delt_terminus, scan_dir

def bicepAdaptAndWarp(image, originPoint, terminusPoint, wristPoint,
                      edge_map, scanner, ppi, ml_growth=None,
                      mu=0.45, sigma=0.20, side="RIGHT",
                      delt_terminus=None, delt_scan_dir=None):

    if ml_growth is None:
        PROPORTIONAL_DISTRIBUTION_FORMULA = {
            "Torso": 0.35, "Legs": 0.4, "Shoulders": 0.1,
            "Arms": 0.1,   "Neck/Forearms/Calves": 0.05,
        }
        ml_growth = calculateMuscleGrowthVol(
            mcdonald_yearly_potential(YEARS_TRAINING, MALEBOOL),
            PROPORTIONAL_DISTRIBUTION_FORMULA,
        )["muscleGroupsGrowth"]["Arms"] / 2

    bicepAngle_rad = math.atan2(
        terminusPoint[1] - originPoint[1],
        terminusPoint[0] - originPoint[0],
    )

    bicepAngle_deg = math.degrees(bicepAngle_rad)

    # ── Scan direction: CCW perpendicular to the bone vector ──────────────
    # (-sin θ, cos θ) points toward the bicep on the RIGHT arm (image-left
    # when the arm is roughly vertical). Flip for LEFT arm so it still points
    # toward the bicep and not the tricep.
    if side == "RIGHT":
        scan_dir = np.array(
            [-math.sin(bicepAngle_rad), math.cos(bicepAngle_rad)],
            dtype=float,
        )
    else:
        scan_dir = np.array(
            [math.sin(bicepAngle_rad), -math.cos(bicepAngle_rad)],
            dtype=float,
        )

    # ── Sanity-check: scan_dir must point toward the wrist side ──────────
    # The wrist lies on the anterior/bicep face of the arm, so the component
    # of (wristPoint - originPoint) perpendicular to the bone should be
    # co-directional with scan_dir.  If it isn't (e.g. the arm is flipped or
    # the side label is wrong), negate scan_dir rather than silently scanning
    # the wrong surface.
    bone_vec = np.array(terminusPoint, dtype=float) - np.array(originPoint, dtype=float)
    bone_unit = bone_vec / (np.linalg.norm(bone_vec) + 1e-9)
    wrist_vec = np.array(wristPoint, dtype=float) - np.array(originPoint, dtype=float)
    # Remove the along-bone component to get only the perpendicular offset.
    wrist_perp = wrist_vec - np.dot(wrist_vec, bone_unit) * bone_unit
    if np.dot(wrist_perp, scan_dir) < 0:
        scan_dir = -scan_dir
        print(
            f"bicepAdaptAndWarp [{side}]: scan_dir flipped to match wrist side "
            f"→ ({scan_dir[0]:.3f}, {scan_dir[1]:.3f})"
        )

    dist_data = scanner.scanMuscleForDistribution(
        edge_map,
        originPoint,
        terminusPoint,
        start_pct=0.2, end_pct=0.6,
        direction_override=scan_dir,
    )

    pixels_added = bicepAdapt(
        originPoint, terminusPoint, edge_map, scanner, ppi,
        ml_growth, bicepAngle_rad, side=side,
    )

   # ── Gate the origin taper past the delt's detected terminus ───────────
    _TAPER_WIDTH = 0.10  # must match build_displacement_maps
    t_start = 0.0
    if delt_terminus is not None and delt_scan_dir is not None:
        t_raw = _project_onto_bone(delt_terminus, originPoint, terminusPoint)
        # Gate only when both warps expand the SAME side of the arm.
        # "Same side" = scan directions are within 90° of each other (dot > 0).
        # Opposite scan dirs (dot ≤ 0) mean they target different surfaces
        # (e.g. deltoid lateral cap vs bicep anterior face) so overlap is safe.
        if np.dot(delt_scan_dir, scan_dir) > 0:
            t_start = max(0.0, t_raw - _TAPER_WIDTH)
            print(
                f"bicepAdaptAndWarp [{side}]: same-side "
                f"→ gating bicep taper at t={t_start:.3f}"
            )
        else:
            print(
                f"bicepAdaptAndWarp [{side}]: opposite-side "
                f"→ no gating applied"
            )

    warped_image = apply_gaussian_warp(
        image, originPoint, terminusPoint,
        amplitude=pixels_added,
        mu=mu, sigma=sigma,
        dist_data=dist_data,
        side_dir=scan_dir,
        t_start=t_start,
    )


    return warped_image, bicepAngle_deg, pixels_added

#------------------------------------------------------------SHOULDER FUNCTIONS-------------------------------------------------------------------------

# ─────────────────────────────────────────────────────────────────────────────

def delt_radius_multiplier(
    radius_px:     float,
    insertion_len_px: float,
    ppi:           float,
    ml_growth:     float,
) -> float:
    """
    Computes the coordinate multiplier  M  such that

        new_radius_px = M × old_radius_px

    derived from the hemi-ellipsoid volume model.

    Volume of a hemi-ellipsoid:  V = (2/3)·π·a²·b
        a = equatorial radius (lateral cap extent)
        b = insertion_length / 2  (polar semi-axis along humerus)

    Holding b constant (growth is purely lateral), volume scales as a².
    Therefore:

        M = sqrt( (V0 + ΔV) / V0 )

    Parameters
    ──────────
    radius_px        : current lateral cap radius in pixels
    insertion_len_px : humerus belly span in pixels (top 35 % of humerus)
    ppi              : pixels per inch
    ml_growth        : mL of muscle to add

    Returns
    ───────
    float — M ≥ 1.0  (1.0 = no change)
    """
    if radius_px <= 0 or ppi <= 0:
        return 1.0

    radius_in = radius_px        / ppi
    insert_in = insertion_len_px / ppi

    b          = insert_in / 2.0
    V0         = (2.0 / 3.0) * math.pi * (radius_in ** 2) * b * 16.387  # mL

    if V0 <= 0:
        return 1.0

    M = math.sqrt((V0 + ml_growth) / V0)

    print(
        f"DEBUG delt_radius_multiplier: "
        f"r={radius_in:.3f}in  b={b:.3f}in  "
        f"V0={V0:.1f}mL  ΔV={ml_growth:.1f}mL  M={M:.4f}"
    )
    return M

# ─────────────────────────────────────────────────────────────────────────────

def delt_rotation_envelope(abduction_deg: float) -> dict:
    """
    Returns all Gaussian envelope parameters driven *solely* by the
    shoulder abduction angle.

    Design
    ──────
    As the arm raises from 0° → 90°, the deltoid belly bunches toward
    the acromion.  All four envelope values interpolate linearly:

        arm-down  (0°)  →  arm-raised (90°)
        mu   : 0.08     →  0.02          peak slides toward shoulder
        sigma: 0.18     →  0.10          curve sharpens (shorter belly)
        gate_min: −0.10 →  −0.05         upper gate tightens
        gate_max:  0.45 →   0.28         separates deltoid from bicep

    Parameters
    ──────────
    abduction_deg : float — arm abduction angle in degrees; clamped to [0, 90].

    Returns
    ───────
    dict with keys: mu, sigma, gate_min, gate_max, interp_t
    """
    t = float(np.clip(abduction_deg / 90.0, 0.0, 1.0))

    mu       = 0.08 + t * (0.02 - 0.08)
    sigma    = 0.18 + t * (0.10 - 0.18)
    gate_min =  0.0  + t * ( 0.02 -  0.0)
    gate_max =  0.45 + t * ( 0.28 -  0.45)

    return {
        "mu":       mu,
        "sigma":    sigma,
        "gate_min": gate_min,
        "gate_max": gate_max,
        "interp_t": t,
    }

# ─────────────────────────────────────────────────────────────────────────────

def build_delt_displacement_maps(
    image_shape:       tuple,
    shoulder_pt:       np.ndarray,
    elbow_pt:          np.ndarray,
    scan_dir:          np.ndarray,          # unit vector pointing laterally outward
    amplitude:         float,
    dist_data:         Optional[dict] = None,
    transverse_sigma:  float          = 80.0,
    blur_kernel:       tuple          = (5, 5),
    scan_end_pct:      float          = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Per-pixel radial displacement maps for deltoid growth.

    Identical architecture to build_displacement_maps (bicep) with one
    targeted change: the anterior mask (signed cross-product > 0) is
    replaced by a lateral mask (dot product of radial vector with scan_dir
    > 0), so only the cap side of the shoulder expands.

    dist_data drives the longitudinal envelope so the real muscle shape is
    conserved during growth — same as the bicep pipeline.
    """
    H, W = image_shape[:2]

    ox, oy     = float(shoulder_pt[0]), float(shoulder_pt[1])
    dx         = float(elbow_pt[0]) - ox
    dy         = float(elbow_pt[1]) - oy
    seg_len_sq = dx * dx + dy * dy

    if seg_len_sq < 1e-6:
        grid_x, grid_y = np.meshgrid(
            np.arange(W, dtype=np.float32),
            np.arange(H, dtype=np.float32),
        )
        return grid_x, grid_y

    grid_x, grid_y = np.meshgrid(
        np.arange(W, dtype=np.float32),
        np.arange(H, dtype=np.float32),
    )

    px = grid_x - ox
    py = grid_y - oy

    # ── Longitudinal parameter (0 = shoulder, 1 = elbow) ─────────────────
    t_map  = (px * dx + py * dy) / seg_len_sq

    # ── Per-pixel radial outward vector (bone axis → pixel) ──────────────
    # Identical to bicep FIX 1: each pixel gets its own expansion direction.
    proj_x = t_map * dx
    proj_y = t_map * dy
    out_x  = px - proj_x          # perpendicular component (outward)
    out_y  = py - proj_y

    perp_dist  = np.sqrt(out_x ** 2 + out_y ** 2)
    safe_dist  = np.where(perp_dist > 1e-6, perp_dist, 1.0)
    unit_out_x = out_x / safe_dist
    unit_out_y = out_y / safe_dist

    # ── Lateral mask: only the scan_dir side of the bone expands ─────────
    # Bicep uses signed_cross > 0 (anterior side).
    # Deltoid uses dot(radial_vector, scan_dir) > 0 (lateral cap side).
    lx, ly       = float(scan_dir[0]), float(scan_dir[1])
    lateral_mask = (out_x * lx + out_y * ly > 0).astype(np.float32)

    # ── Transverse (radial) falloff ───────────────────────────────────────
    transverse_falloff = np.exp(-perp_dist ** 2 / (2.0 * transverse_sigma ** 2))

    # ── Longitudinal envelope from measured distribution ──────────────────
    if (
        dist_data is not None
        and dist_data["normalized_profile"].size > 1
        and dist_data["peak_dist_px"] > 1e-3
    ):
        longitudinal_g = np.interp(
            t_map,
            dist_data["t_values"],
            dist_data["normalized_profile"],
        ).astype(np.float32)
    else:
        # Gaussian fallback: deltoid belly sits near the acromion (~t=0.12)
        mu, sigma      = 0.12, 0.12
        longitudinal_g = np.exp(-((t_map - mu) ** 2) / (2.0 * sigma ** 2))

    # ── Insertion taper at both ends of the SCAN region ──────────────────
    # Bicep FIX 2: "nailed to the floor" at both insertions.
    # For deltoid the scan ends at scan_end_pct, not 1.0, so we gate there.
    taper_width    = 0.06
    origin_taper   = np.clip(t_map / taper_width,                          0.0, 1.0)
    terminus_taper = np.clip((scan_end_pct - t_map) / taper_width,         0.0, 1.0)
    longitudinal_g = longitudinal_g * origin_taper * terminus_taper

    # ── Displacement magnitude ────────────────────────────────────────────
    mag_map = amplitude * lateral_mask * transverse_falloff * longitudinal_g

    # ── Balloon warp: pull source pixels inward along the radial direction ─
    map_x = (grid_x - mag_map * unit_out_x).astype(np.float32)
    map_y = (grid_y - mag_map * unit_out_y).astype(np.float32)

    if blur_kernel is not None:
        map_x = cv2.GaussianBlur(map_x, blur_kernel, 0)
        map_y = cv2.GaussianBlur(map_y, blur_kernel, 0)

    return map_x, map_y

def deltoid_volume_calculator(
    lateral_radius_inches:   float,
    insertion_length_inches: float,
) -> float:
    """Hemi-ellipsoid volume for the lateral deltoid cap (mL). Unchanged."""
    a = lateral_radius_inches
    b = insertion_length_inches / 2.0
    return (2.0 / 3.0) * math.pi * (a ** 2) * b * 16.387
 
def deltoid_volume_to_pixels(
    radius_at_acromion_px: float,
    initial_vol_ml:        float,
    additional_vol_ml:     float,
) -> float:
    """Volume delta → lateral pixel displacement. Unchanged."""
    if initial_vol_ml <= 0 or radius_at_acromion_px <= 0:
        return 0.0
    scale        = math.sqrt((initial_vol_ml + additional_vol_ml) / initial_vol_ml)
    return radius_at_acromion_px * (scale - 1.0)


# ── Geometry helper ───────────────────────────────────────────────────────────
def _signed_cross(origin, terminus, pt):
    d = terminus - origin
    v = pt - np.array(origin)  # if pt is already array, skip
    # negate to correct for OpenCV's downward-Y axis
    return -((d[0]) * (v[1]) - (d[1]) * (v[0]))

def _make_serializable(obj):
    """Recursively remove non-serializable values (callables, numpy types)."""
    if isinstance(obj, dict):
        return {
            k: _make_serializable(v)
            for k, v in obj.items()
            if not callable(v)
        }
    elif isinstance(obj, (list, tuple)):
        return [_make_serializable(i) for i in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    return obj

def get_bone_vector_with_fallback(
    landmarks,
    start_idx:    int,
    end_idx:      int,
    w:            int,
    h:            int,
    height_px:    float,           # user's full standing height in pixels
    thresh:       float = 0.5,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """
    Returns (origin_px, terminus_px, is_predicted).

    Tries the real landmarks first.  If either is below the visibility
    threshold it falls back to an anatomically-derived estimate so the
    caller always receives a usable bone vector instead of None.

    Femur proportion
    ────────────────
    The femur is ~26.74 % of standing height (De Leva 1996).  Given the
    hip position (which is nearly always visible), the knee is predicted
    by projecting straight down by that distance.  This is a reasonable
    prior for standing / slight-squat poses and gives the AI smoothing
    pipeline a real starting point rather than a blank gap.
    """
    FEMUR_RATIO = 0.2674    # femur / total standing height

    s = landmarks[start_idx]
    e = landmarks[end_idx]

    start_visible = s.visibility >= thresh
    end_visible   = e.visibility >= thresh

    origin_px    = np.array([s.x * w, s.y * h], dtype=float)
    terminus_px  = np.array([e.x * w, e.y * h], dtype=float)

    if start_visible and end_visible:
        return origin_px, terminus_px, False      # fully observed — no prediction

    if not start_visible and not end_visible:
        # Both invisible: cannot anchor the bone at all.
        # Return a centre-screen vertical stub so downstream code never
        # receives None — the is_predicted=True flag lets the caller decide
        # how much weight to place on this result.
        stub_top = np.array([w / 2, h * 0.4], dtype=float)
        stub_bot = np.array([w / 2, h * 0.4 + height_px * FEMUR_RATIO], dtype=float)
        print("DEBUG: Both hip and knee invisible — using centre-screen stub.")
        return stub_top, stub_bot, True

    if not end_visible:
        # Hip visible, knee missing → project downward by femur length
        femur_len   = height_px * FEMUR_RATIO
        terminus_px = origin_px + np.array([0.0, femur_len])
        print(f"DEBUG: Knee (idx {end_idx}) below visibility threshold — "
              f"predicting from hip + femur ratio ({femur_len:.1f} px).")
        return origin_px, terminus_px, True

    # start not visible, end visible (uncommon) → back-project from knee
    femur_len  = height_px * FEMUR_RATIO
    origin_px  = terminus_px - np.array([0.0, femur_len])
    print(f"DEBUG: Hip (idx {start_idx}) below visibility threshold — "
          f"back-projecting from knee ({femur_len:.1f} px).")
    return origin_px, terminus_px, True

# -----------------------------GEN AI MUSCLE EXPANSION------------------------------

def cannyMuscleOutline(img_bgr: np.ndarray, close_kernel_size: int = 5) -> np.ndarray:
    """Auto-Canny + morphological closing to heal fragmented muscle outlines."""
    gray  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    v     = np.median(gray.astype(np.float32))
    sigma = 0.33
    lower = int(max(0,   (1.0 - sigma) * v))
    upper = int(min(255, (1.0 + sigma) * v))
    edges = cv2.Canny(gray, lower, upper)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (close_kernel_size, close_kernel_size))
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

def _compute_contour_curvature(
    points:       np.ndarray,
    smooth_sigma: float = 2.0,
    ppi:          Optional[float] = None,
) -> np.ndarray:
    """
    Signed, normalised curvature κ ∈ [−1, 1] at every contour point.

    FIX: removed dead `midpoint` parameter that was accepted but never
    referenced inside the function body.
    """
    if ppi is not None and ppi > 0:
        sigma = float(np.clip(smooth_sigma * (ppi / 72.0), 1.0, 8.0))
    else:
        sigma = float(smooth_sigma)

    xs = gaussian_filter1d(points[:, 0].astype(float), sigma=sigma, mode='wrap')
    ys = gaussian_filter1d(points[:, 1].astype(float), sigma=sigma, mode='wrap')

    dx  = np.gradient(xs);   dy  = np.gradient(ys)
    ddx = np.gradient(dx);   ddy = np.gradient(dy)

    denom     = np.where((dx**2 + dy**2)**1.5 < 1e-6, 1e-6, (dx**2 + dy**2)**1.5)
    curvature = (dx * ddy - dy * ddx) / denom

    max_abs = np.max(np.abs(curvature))
    return curvature / max_abs if max_abs > 1e-9 else curvature

def _contour_normals(lp: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """
    Unit normal vectors at each contour point (rotated 90° from the tangent).

    Returns
    ───────
    (N, 2) array of unit normals.
    """
    xs  = gaussian_filter1d(lp[:, 0].astype(float), sigma=sigma, mode='wrap')
    ys  = gaussian_filter1d(lp[:, 1].astype(float), sigma=sigma, mode='wrap')
    dx  = np.gradient(xs)
    dy  = np.gradient(ys)

    # Tangent → normal: rotate 90°
    normals   = np.stack([-dy, dx], axis=1)            # (N, 2)
    norms     = np.linalg.norm(normals, axis=1, keepdims=True)
    norms     = np.where(norms < 1e-9, 1.0, norms)
    return normals / norms

def _surface_normal_score(
    curvatures: np.ndarray,
    normals:    np.ndarray,
    bone_dists: np.ndarray,
    bone_unit:  np.ndarray,
    idxs:       np.ndarray,
    eps_dist:   float = 20.0,
) -> np.ndarray:
    """
    score = (−κ) · cos(θ) · exp(−dist / eps_dist)

    κ      – normalised signed curvature
    θ      – angle between contour normal and the bone unit vector
    dist   – perpendicular distance from the bone axis (pixels)

    A true insertion is concave (−κ > 0), oriented roughly perpendicular to
    the bone (cos θ near ±1), and close to the bone axis (dist ≈ 0).
    """
    local_k    = curvatures[idxs]                           # κ ∈ [−1, 1]
    local_norm = normals[idxs]                              # (M, 2) unit normals
    local_dist = bone_dists[idxs]                           # (M,) px

    # cos θ = dot(contour_normal, bone_unit)
    cos_theta  = np.abs(np.dot(local_norm, bone_unit))      # (M,) ∈ [0, 1]

    score = (
        -local_k
        * cos_theta
        * np.exp(-local_dist / eps_dist)
    )
    return score

def findTrueInsertions(
    silhouette_img,
    edge_map,
    origin_data,
    terminus_data,
    muscle_midpoint,
    anchor_search_radius: int   = 60,
    ppi:                  Optional[float] = None,
    # ── NEW: side mask ───────────────────────────────────────────────────
    shoulder_lm:          Optional[dict]  = None,
    side:                 str             = "right",   # "right" or "left"
) -> dict:
    """
    Detects bicep insertion points on the contour of an arm silhouette.

    New parameters
    ──────────────
    shoulder_lm : Raw MediaPipe shoulder landmark dict (with "pixel" key).
                  When provided, a directional half-plane mask is applied so
                  the face and opposite arm cannot steal contours.
    side        : "right" or "left" – controls which half-plane is KEPT.
    """
    if isinstance(origin_data, dict):
        origin_x,   origin_y   = origin_data["pixel"]
    else:
        origin_x,   origin_y   = float(origin_data[0]), float(origin_data[1])

    if isinstance(terminus_data, dict):
        terminus_x, terminus_y = terminus_data["pixel"]
    else:
        terminus_x, terminus_y = float(terminus_data[0]), float(terminus_data[1])

    origin_pt   = np.array([origin_x,   origin_y],   dtype=float)
    terminus_pt = np.array([terminus_x, terminus_y], dtype=float)

    # ── 1.  ROI ───────────────────────────────────────────────────────────
    x_min, x_max = sorted([int(origin_x), int(terminus_x)])
    y_min, y_max = sorted([int(origin_y), int(terminus_y)])
    margin = int(1.0 * ppi) if ppi else 50

    x_min = max(0,                   x_min - margin)
    x_max = min(edge_map.shape[1]-1, x_max + margin)
    y_min = max(0,                   y_min - margin)
    y_max = min(edge_map.shape[0]-1, y_max + margin)

    roi_edges = edge_map[y_min : y_max+1, x_min : x_max+1].copy()

    # ── 2.  DIRECTIONAL ROI MASK  (NEW) ──────────────────────────────────
    #
    #  Zero-out the half of the ROI that lies on the wrong side of the
    #  shoulder column.  For a right-arm pose everything to the LEFT of the
    #  shoulder x-coordinate is suppressed; left-arm inverts the rule.
    #
    if shoulder_lm is not None:
        sh_x = int(shoulder_lm["pixel"][0])
        local_sh_x = sh_x - x_min
        roi_w = roi_edges.shape[1]

        if side == "right":
            # Keep the right half (x > shoulder); zero the left
            cut = np.clip(local_sh_x, 0, roi_edges.shape[1])
            if cut > 0:
                roi_edges[:, :cut] = 0
        else:
            # Keep the left half (x < shoulder); zero the right
            cut = np.clip(local_sh_x, 0, roi_edges.shape[1])
            if cut < roi_w:
                roi_edges[:, cut:] = 0

    # ── 3.  Bone-aligned morphological closing ────────────────────────────
    bone_angle_deg = math.degrees(math.atan2(
        terminus_y - origin_y, terminus_x - origin_x))
    ksize      = 9
    rect_kern  = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, 3))
    # cv2.getRotationMatrix2D requires a float-tuple centre;
    #      integer tuples raise TypeError in OpenCV 4.x.
    rot_mat    = cv2.getRotationMatrix2D((ksize / 2.0, 1.0), -bone_angle_deg, 1.0)
    rot_kern   = cv2.warpAffine(
        rect_kern.astype(np.float32), rot_mat, (ksize, ksize),
        flags=cv2.INTER_NEAREST)
    rot_kern   = (rot_kern > 0.5).astype(np.uint8)
    circ_kern  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    combined   = cv2.bitwise_or(
        rot_kern,
        cv2.resize(circ_kern, (ksize, ksize), interpolation=cv2.INTER_NEAREST))
    roi_edges  = cv2.morphologyEx(roi_edges, cv2.MORPH_CLOSE, combined)

    # ── 4.  Contours in ROI → full-image coords ───────────────────────────
    contours, _ = cv2.findContours(
        roi_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return {"positive_peak": None, "negative_peak": None}

    roi_offset    = np.array([x_min, y_min], dtype=int)
    contours_full = [c + roi_offset for c in contours]
    longest       = max(contours_full, key=len)
    lp            = longest[:, 0, :]        # (N, 2) as (x, y)
    if len(lp) < 5:
        return {"positive_peak": None, "negative_peak": None}

    # ── 4b.  Enforce CW winding (shoelace test) ───────────────────────────
    x_c = lp[:, 0].astype(float)
    y_c = lp[:, 1].astype(float)
    signed_area = 0.5 * float(
        np.sum(x_c[:-1] * y_c[1:] - x_c[1:] * y_c[:-1])
        + (x_c[-1] * y_c[0] - x_c[0] * y_c[-1])
    )
    if signed_area < 0:
        lp = lp[::-1]

    # ── 5.  Curvature ─────────────────────────────────────────────────────
    curvatures = _compute_contour_curvature(lp, smooth_sigma=2.0, ppi=ppi)

    # ── 6.  Surface normals  (NEW) ────────────────────────────────────────
    sigma_for_normals = 2.0 if ppi is None else float(
        np.clip(2.0 * (ppi / 72.0), 1.0, 8.0))
    normals = _contour_normals(lp, sigma=sigma_for_normals)

    # ── 7.  Bone axis ─────────────────────────────────────────────────────
    bone_vec  = terminus_pt - origin_pt
    bone_len  = float(np.linalg.norm(bone_vec))
    bone_unit = bone_vec / bone_len if bone_len > 1e-6 else np.array([1.0, 0.0])

    def _perp_dist_to_bone(pts: np.ndarray) -> np.ndarray:
        if bone_len < 1e-6:
            return np.zeros(len(pts), dtype=float)
        t    = np.dot(pts.astype(float) - origin_pt, bone_vec) / (bone_len ** 2)
        t    = np.clip(t, 0.0, 1.0)
        proj = origin_pt + np.outer(t, bone_vec)
        return np.linalg.norm(pts.astype(float) - proj, axis=1)

    bone_dists = _perp_dist_to_bone(lp)

    # ── 8.  Anchor-constrained insertion finder (updated scoring) ─────────

    def _anchor_peak(anchor_pt: np.ndarray) -> Optional[np.ndarray]:
        dists = np.linalg.norm(lp.astype(float) - anchor_pt, axis=1)
        mask  = dists <= anchor_search_radius

        if not np.any(mask):
            nearest_idx  = int(np.argmin(dists))
            nearest_dist = float(dists[nearest_idx])
            if nearest_dist > 100.0:
                mid_pt      = np.array(muscle_midpoint, dtype=float)
                offset_vec  = 0.20 * (mid_pt - anchor_pt)
                fallback_xy = anchor_pt + offset_vec
                return np.array([float(fallback_xy[0]), float(fallback_xy[1])])
            mask               = np.zeros(len(lp), dtype=bool)
            mask[nearest_idx]  = True

        idxs  = np.where(mask)[0]

        # ── Surface-normal score (replaces original score) ────────────────
        #
        #   score = (−κ) · |cos θ| · exp(−dist / 20)
        #
        #   κ      normalised signed curvature
        #   θ      angle between contour normal and bone unit vector
        #   dist   perpendicular distance to bone axis (pixels)
        #
        scores = _surface_normal_score(
            curvatures, normals, bone_dists, bone_unit, idxs, eps_dist=20.0)

        best_local = int(np.argmax(scores))
        best_idx   = int(idxs[best_local])

        return np.array([float(lp[best_idx, 0]), float(lp[best_idx, 1])])

    return {
        "positive_peak": _anchor_peak(origin_pt),     # shoulder / axilla side
        "negative_peak": _anchor_peak(terminus_pt),   # elbow / wrist side
    }

# ═══════════════════════════════════════════════════════════════════════════
#  10. RAY-CAST SCANNER
# ═══════════════════════════════════════════════════════════════════════════

class RayCastScanner:
    """
    Finds muscle insertion points by casting perpendicular rays from the
    bone axis directly into the gradient field.

    Why this works when contours fail
    ──────────────────────────────────
    In an "arms-behind-head" pose the arm silhouette physically merges with
    the head / trapezius, forming one large connected blob.  cv2.findContours
    then returns a single outline that wraps around both structures, so the
    "longest contour" heuristic picks up the wrong geometry.

    RayCastScanner sidesteps blob topology entirely.  It samples N evenly-
    spaced points along the bone axis (axilla → wrist), casts a ray in each
    perpendicular direction from every sample, and walks outward until it
    finds the first significant gradient peak.  That peak is the muscle
    surface — regardless of whether the silhouette is closed, merged, or
    partially occluded.

    Insertion detection
    ───────────────────
    The perpendicular distance from the bone to the surface forms a 1-D
    profile along the arm:

        low (tendon) → rising → HIGH (muscle belly) → falling → low (tendon)

    The proximal insertion ("positive_peak") is located at the first sample
    where this profile rises above `insertion_rise_ratio` of its peak value,
    coming from the origin end.  The distal insertion ("negative_peak") is
    the symmetric point from the terminus end.

    Args:
        n_samples:            Number of rays cast along the bone.
        max_ray_len:          Maximum search distance per ray (pixels).
        min_gradient:         Minimum Sobel magnitude to count as a surface hit.
        ray_start_offset:     Pixels skipped at the start of each ray to avoid
                              sampling the bone itself.
        insertion_rise_ratio: Fraction of the peak belly distance at which
                              the muscle-tendon transition is declared.
        blur_sigma:           Gaussian pre-blur σ applied to the gradient
                              magnitude to suppress skin-texture noise.
        profile_smooth_sigma: Gaussian σ for smoothing the distance profile
                              before finding insertion dips.
    """

    def __init__(
        self,
        n_samples:            int   = 40,
        max_ray_len:          int   = 110,
        min_gradient:         float = 12.0,
        ray_start_offset:     int   = 4,
        insertion_rise_ratio: float = 0.45,
        blur_sigma:           float = 1.5,
        profile_smooth_sigma: float = 2.5,
    ) -> None:
        self.n_samples            = n_samples
        self.max_ray_len          = max_ray_len
        self.min_gradient         = min_gradient
        self.ray_start_offset     = ray_start_offset
        self.insertion_rise_ratio = insertion_rise_ratio
        self.blur_sigma           = blur_sigma
        self.profile_smooth_sigma = profile_smooth_sigma

    # ── internal helpers ─────────────────────────────────────────────────────

    def _gradient_magnitude(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Returns a float32 Sobel gradient-magnitude map, pre-blurred to
        suppress high-frequency skin-texture noise.
        """
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self.blur_sigma > 0:
            ks   = int(2 * math.ceil(2 * self.blur_sigma) + 1)   # odd kernel
            gray = cv2.GaussianBlur(gray, (ks, ks), self.blur_sigma)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        return np.sqrt(gx * gx + gy * gy)

    def _first_peak_on_ray(
        self,
        grad_mag:  np.ndarray,
        start:     np.ndarray,
        direction: np.ndarray,
    ) -> tuple[Optional[np.ndarray], float]:
        """
        Walks along `direction` from `start`, skipping the first
        `ray_start_offset` pixels, and returns (surface_point, gradient)
        at the first gradient peak that exceeds `min_gradient`.

        A "peak" is detected when the gradient value begins to fall after
        rising above the threshold — i.e. we capture the true maximum of
        the edge profile rather than its leading edge.

        Returns (None, 0.0) if no qualifying peak is found within
        `max_ray_len` pixels.
        """
        h, w       = grad_mag.shape
        prev_g     = 0.0
        peak_pt    = None
        peak_g     = 0.0
        found_rise = False          # True once we have crossed min_gradient

        for r in range(self.ray_start_offset, self.max_ray_len):
            pt  = start + r * direction
            ix  = int(round(pt[0]))
            iy  = int(round(pt[1]))
            if not (0 <= ix < w and 0 <= iy < h):
                break

            g = float(grad_mag[iy, ix])

            if g >= self.min_gradient:
                found_rise = True
                if g > peak_g:
                    peak_g  = g
                    peak_pt = pt.copy()
            elif found_rise:
                # Gradient has dropped below threshold after a qualifying
                # rise: the true peak has been passed.
                break

            prev_g = g

        return (peak_pt, peak_g) if peak_pt is not None else (None, 0.0)

    # ── public API ───────────────────────────────────────────────────────────

    def scan(
        self,
        img:   np.ndarray,
        origin_pt:   np.ndarray,
        terminus_pt: np.ndarray,
        start_pct:   float = 0.0,
        end_pct:     float = 1.0,
        direction_override: Optional[np.ndarray] = None   # ← now typed as ndarray, not float
    ) -> dict:
        """
        (docstring unchanged — one addition below)

        direction_override
        ──────────────────
        When supplied, this unit vector replaces the bone-perpendicular CW/CCW
        pair as the primary scan direction.  Its negation is used as the
        "opposite side" ray so that the two-sided averaging logic is preserved.
        This is the entry point for bicep-angle-driven deltoid scanning:

            scanner.scan(edge_map, shoulder_pt, elbow_pt,
                         start_pct=0.0, end_pct=0.35,
                         direction_override=delt_scan_direction(bicep_angle, is_right))
        """
        # ── Gradient map ──────────────────────────────────────────────────────
        if img.ndim == 2:
            grad_mag = img.astype(np.float32, copy=False)
        elif img.ndim == 3 and img.shape[2] in (1, 2):
            grad_mag = img[..., 0].astype(np.float32, copy=False)
        else:
            grad_mag = self._gradient_magnitude(img)

        # ── Bone axis ─────────────────────────────────────────────────────────
        bone_vec = terminus_pt - origin_pt
        bone_len = float(np.linalg.norm(bone_vec))
        if bone_len < 1e-6:
            return {"positive_peak": None, "negative_peak": None,
                    "surface_pts": [], "perp_dists": []}

        bone_unit = bone_vec / bone_len

        # ── Scan directions ───────────────────────────────────────────────────
        if direction_override is not None:
            override = np.asarray(direction_override, dtype=float)
            norm     = float(np.linalg.norm(override))
            if norm < 1e-6:
                raise ValueError("direction_override must be a non-zero vector.")
            perp_cw  =  override / norm   # supplied direction (e.g. lateral outward)
            perp_ccw = -perp_cw           # opposite side keeps two-sided averaging intact
        else:
            # Default: perpendicular to the bone axis (original behaviour)
            perp_cw  = np.array([ bone_unit[1], -bone_unit[0]], dtype=float)
            perp_ccw = np.array([-bone_unit[1],  bone_unit[0]], dtype=float)

        # ── (rest of scan() is unchanged from here) ───────────────────────────
        ts          = np.linspace(start_pct, end_pct, self.n_samples)
        # Allow the scan window to extend beyond the bone endpoints when
        # requested by using the normalized bone direction explicitly.
        sample_pts  = origin_pt + np.outer(ts, bone_unit) * bone_len

        surface_pts: list[tuple[float, float]] = []
        perp_dists:  list[float]               = []

        for bone_pt in sample_pts:
            pt_cw,  g_cw  = self._first_peak_on_ray(grad_mag, bone_pt, perp_cw)
            pt_ccw, g_ccw = self._first_peak_on_ray(grad_mag, bone_pt, perp_ccw)

            if pt_cw is None and pt_ccw is None:
                # No surface found on either side of this sample — skip it.
                continue

            if pt_cw is not None and pt_ccw is not None:
                # Both sides found: average them to get the muscle centreline
                # surface, weighted by gradient strength.
                w_total  = g_cw + g_ccw
                chosen   = (g_cw * pt_cw + g_ccw * pt_ccw) / w_total
            else:
                chosen = pt_cw if pt_cw is not None else pt_ccw  # type: ignore[assignment]

            if chosen is not None:
                dist = float(np.linalg.norm(chosen - bone_pt))
                surface_pts.append((float(chosen[0]), float(chosen[1])))
                perp_dists.append(dist)

        n_found = len(surface_pts)
        if n_found < 3:
            # Too few hits to characterise the muscle belly — abort.
            return {"positive_peak": None, "negative_peak": None,
                    "surface_pts": surface_pts, "perp_dists": perp_dists}

        # ── Smooth the distance profile ───────────────────────────────────
        dists_arr    = np.array(perp_dists, dtype=float)
        smooth_dists = gaussian_filter1d(
            dists_arr, sigma=self.profile_smooth_sigma, mode='nearest')

        peak_dist = float(np.max(smooth_dists))
        if peak_dist < 1e-3:
            return {"positive_peak": None, "negative_peak": None,
                    "surface_pts": surface_pts, "perp_dists": perp_dists}

        threshold = peak_dist * self.insertion_rise_ratio

        # ── Proximal insertion: first index (from origin) above threshold ─
        pos_idx = 0
        for i, d in enumerate(smooth_dists):
            if d >= threshold:
                pos_idx = i
                break

        # ── Distal insertion: first index (from terminus) above threshold ─
        neg_idx = n_found - 1
        for i in range(n_found - 1, -1, -1):
            if smooth_dists[i] >= threshold:
                neg_idx = i
                break

        def _pack(idx: int) -> tuple[float, float, float]:
            x, y = surface_pts[idx]
            return (x, y, 0.0)

        return {
            "positive_peak": _pack(pos_idx),
            "negative_peak": _pack(neg_idx),
            "surface_pts":   surface_pts,
            "perp_dists":    perp_dists,
        }
    
    def scan_bipeak(
        self, 
        img: np.ndarray, 
        origin_pt: np.ndarray, 
        terminus_pt: np.ndarray,
        search_window: tuple[float, float] = (0.35, 0.65), # Search the middle 30%
        side: str = "RIGHT"
    ) -> dict:
        """
        Scans from the middle of the arm (midpoint between origin and terminus)
        to the top of the bicep peak in a single direction (anterior/bicep direction).
        
        Returns the distance from midpoint to the detected peak, maintaining a constant
        scan angle that avoids hitting the lats.
        
        Args:
            side: "LEFT" or "RIGHT" to ensure scan points toward bicep, not tricep
        """
        grad_mag = self._gradient_magnitude(img) if img.ndim == 3 else img.astype(np.float32)
        bone_vec = terminus_pt - origin_pt
        bone_len = np.linalg.norm(bone_vec)
        if bone_len < 1e-6:
            return {"peak_point": None, "max_thickness": 0}

        bone_unit = bone_vec / bone_len
        
        # Calculate the midpoint between origin (shoulder) and terminus (elbow)
        midpoint = origin_pt + 0.5 * bone_vec
        
        # Scan direction: perpendicular to bone, pointing toward anterior/bicep
        # For LEFT arm, flip the direction so it points toward the bicep (outward)
        scan_dir = np.array(_unit_normal(origin_pt, terminus_pt), dtype=float)
        if side == "LEFT":
            scan_dir = -scan_dir  # Flip direction for left arm
        
        # Cast a single ray from midpoint in the anterior direction to find the bicep peak
        peak_pt, peak_gradient = self._first_peak_on_ray(grad_mag, midpoint, scan_dir)
        
        if peak_pt is None:
            # Fallback: try scanning further out in case the bicep edge is distant
            # Search along the arm axis for the point with maximum anterior protrusion
            ts = np.linspace(search_window[0], search_window[1], self.n_samples)
            sample_pts = origin_pt + np.outer(ts, bone_unit) * bone_len
            
            max_dist = 0.0
            best_peak = None
            
            for bone_pt in sample_pts:
                pt, _ = self._first_peak_on_ray(grad_mag, bone_pt, scan_dir)
                if pt is not None:
                    dist = np.linalg.norm(pt - bone_pt)
                    if dist > max_dist:
                        max_dist = dist
                        best_peak = pt
            
            return {
                "peak_point": best_peak,
                "max_thickness": float(max_dist),
                "peak_source": "fallback-scan",
            }
        
        # Calculate distance from midpoint to the detected peak
        bicep_distance = np.linalg.norm(peak_pt - midpoint)
        
        print(f"bicep peak @ {peak_pt}, distance from midpoint: {bicep_distance:.1f}px, gradient: {peak_gradient:.1f}")

        return {
            "peak_point": peak_pt,
            "max_thickness": float(bicep_distance),
            "peak_source": "midpoint-to-peak",
        }
    def scanMuscleForDistribution(
        self,
        img:               np.ndarray,
        origin_pt:         np.ndarray,
        terminus_pt:       np.ndarray,
        start_pct:         float = 0.0,
        end_pct:           float = 1.0,
        direction_override: Optional[np.ndarray] = None,
    ) -> dict:
        """
        Scans the muscle perpendicular to the scan direction and returns the
        full thickness distribution along the bone axis.

        Instead of summarising the profile down to a single radius (as scan()
        does), this captures the *shape* of the distribution so it can be
        conserved during growth.  Growth only changes the peak scale; the
        normalised envelope — which encodes where the belly is thickest, how
        sharply it tapers at the insertions, and any asymmetries — stays fixed.

        Design
        ──────
        For each of `n_samples` points spaced along the bone from `start_pct`
        to `end_pct`, a ray is cast in the scan direction (bone-perpendicular by
        default, or `direction_override` if supplied).  The perpendicular distance
        from the bone to the first gradient peak is recorded at every t-position.

        The resulting profile is then:

            normalised[i] = perp_dists[i] / peak_dist_px

        where peak_dist_px = max(perp_dists).  This normalised array is the
        shape that is conserved.  At growth time, the caller computes a new
        peak_dist_px′ and the displacement at any point is:

            displaced_dist(t) = normalised(t) × peak_dist_px′

        Querying by pixel x-coordinate
        ────────────────────────────────
        The returned dict includes a callable:

            query_by_x(x_px, new_peak_dist_px) -> float

        It interpolates the normalised profile at an arbitrary pixel x-coordinate
        and multiplies by `new_peak_dist_px`, giving the displaced thickness at
        that column.  For near-vertical arms (where many bone sample points share
        similar x values), use `query_by_t` (also returned) with the normalised
        t-parameter instead.

        Parameters
        ──────────
        img               : BGR image OR pre-computed float32 gradient magnitude
        origin_pt         : proximal landmark in pixel coords (e.g. acromion)
        terminus_pt       : distal  landmark in pixel coords (e.g. elbow)
        start_pct         : fraction of bone length where scanning starts  [0,1]
        end_pct           : fraction of bone length where scanning ends    [0,1]
        direction_override: unit vector overriding bone-perpendicular direction;
                            matches the `direction_override` contract of scan()

        Returns
        ───────
        dict
            t_values           np.ndarray [N]    bone-position parameters  [0,1]
            sample_xs          np.ndarray [N]    pixel x of each bone sample
            sample_ys          np.ndarray [N]    pixel y of each bone sample
            perp_dists         np.ndarray [N]    raw perpendicular thickness (px)
            normalized_profile np.ndarray [N]    shape envelope  ∈ [0, 1]
            peak_dist_px       float             max measured thickness (px)
            surface_pts        list[(x,y)]       muscle surface hit coords
            scan_dir           np.ndarray [2]    unit direction actually used
            query_by_x         callable(x_px, new_peak_dist_px) -> float
            query_by_t         callable(t,   new_peak_dist_px) -> float
        """
        # ── Gradient map (reuse scan() convention) ────────────────────────────
        if img.ndim == 2:
            grad_mag = img.astype(np.float32, copy=False)
        elif img.ndim == 3 and img.shape[2] in (1, 2):
            grad_mag = img[..., 0].astype(np.float32, copy=False)
        else:
            grad_mag = self._gradient_magnitude(img)

        # ── Bone axis ─────────────────────────────────────────────────────────
        origin_pt   = np.asarray(origin_pt,   dtype=float)
        terminus_pt = np.asarray(terminus_pt, dtype=float)
        bone_vec    = terminus_pt - origin_pt
        bone_len    = float(np.linalg.norm(bone_vec))

        if bone_len < 1e-6:
            empty = np.array([], dtype=float)
            return {
                "t_values": empty, "sample_xs": empty, "sample_ys": empty,
                "perp_dists": empty, "normalized_profile": empty,
                "peak_dist_px": 0.0, "surface_pts": [],
                "scan_dir": np.array([0.0, 0.0]),
                "query_by_x": lambda x, s: 0.0,
                "query_by_t": lambda t, s: 0.0,
            }

        bone_unit = bone_vec / bone_len

        # ── Scan direction (mirrors scan() exactly) ────────────────────────────
        if direction_override is not None:
            override = np.asarray(direction_override, dtype=float)
            norm     = float(np.linalg.norm(override))
            if norm < 1e-6:
                raise ValueError("direction_override must be a non-zero vector.")
            scan_dir = override / norm
        else:
            # CW perpendicular to the bone (lateral side of the arm)
            scan_dir = np.array([bone_unit[1], -bone_unit[0]], dtype=float)

        # ── Cast one ray per sample point ────────────────────────────────────
        ts          = np.linspace(start_pct, end_pct, self.n_samples)
        # Allow the scan window to extend beyond the bone endpoints when
        # requested by using the normalized bone direction explicitly.
        sample_pts  = origin_pt + np.outer(ts, bone_unit) * bone_len

        recorded_t:    list[float]        = []
        recorded_xs:   list[float]        = []
        recorded_ys:   list[float]        = []
        perp_dists:    list[float]        = []
        surface_pts:   list[tuple]        = []

        for i, bone_pt in enumerate(sample_pts):
            hit_pt, _ = self._first_peak_on_ray(grad_mag, bone_pt, scan_dir)

            if hit_pt is None:
                # No surface found — record zero thickness so the shape is not
                # distorted by gaps.  Gaps occur at insertions and are correct.
                dist = 0.0
                hit_xy = (float(bone_pt[0]), float(bone_pt[1]))
            else:
                dist   = float(np.linalg.norm(hit_pt - bone_pt))
                hit_xy = (float(hit_pt[0]), float(hit_pt[1]))
                surface_pts.append(hit_xy)

            recorded_t.append(float(ts[i]))
            recorded_xs.append(float(bone_pt[0]))
            recorded_ys.append(float(bone_pt[1]))
            perp_dists.append(dist)

        t_arr    = np.array(recorded_t,  dtype=float)
        xs_arr   = np.array(recorded_xs, dtype=float)
        ys_arr   = np.array(recorded_ys, dtype=float)
        dist_arr = np.array(perp_dists,  dtype=float)

        # ── Smooth the raw profile (same sigma as scan()) ─────────────────────
        if len(dist_arr) > 2:
            dist_arr = gaussian_filter1d(
                dist_arr, sigma=self.profile_smooth_sigma, mode='nearest'
            )

        peak_dist = float(np.max(dist_arr)) if dist_arr.size > 0 else 0.0

        # ── Normalise → shape envelope ∈ [0, 1] ──────────────────────────────
        if peak_dist > 1e-3:
            norm_profile = dist_arr / peak_dist
        else:
            norm_profile = np.zeros_like(dist_arr)

        # ── Interpolating callables ───────────────────────────────────────────
        def query_by_t(t: float, new_peak_dist_px: float) -> float:
            """
            Return the muscle thickness at normalised bone position `t` ∈ [0,1],
            scaled to `new_peak_dist_px`.

            Uses linear interpolation over the stored t_values grid.
            """
            envelope_at_t = float(np.interp(t, t_arr, norm_profile))
            return envelope_at_t * new_peak_dist_px

        def query_by_x(x_px: float, new_peak_dist_px: float) -> float:
            """
            Return the muscle thickness at pixel x-coordinate `x_px`, scaled to
            `new_peak_dist_px`.

            Interpolates the normalised profile over the bone-sample x-coordinates.
            The bone sample xs are used as the independent axis, so this works best
            when the limb has a meaningful horizontal span.  For near-vertical arms
            (|Δx| < 20 px over the whole segment), prefer query_by_t instead.
            """
            # np.interp requires a monotonically increasing x axis.
            # Sort by x so the limb direction doesn't matter.
            sort_idx   = np.argsort(xs_arr)
            xs_sorted  = xs_arr[sort_idx]
            nps_sorted = norm_profile[sort_idx]

            envelope_at_x = float(np.interp(x_px, xs_sorted, nps_sorted))
            return envelope_at_x * new_peak_dist_px

        return {
            "t_values":           t_arr,
            "sample_xs":          xs_arr,
            "sample_ys":          ys_arr,
            "perp_dists":         dist_arr,        # smoothed raw distances
            "normalized_profile": norm_profile,    # the conserved shape
            "peak_dist_px":       peak_dist,
            "surface_pts":        surface_pts,
            "scan_dir":           scan_dir,
            "query_by_x":         query_by_x,
            "query_by_t":         query_by_t,
        }

# ── Per-image pipeline ─────────────────────────────────────────────────────────

def process_image(image_path: str, pose_landmarker, face_landmarker, silhouette_landmarker, save_output: bool = False):
    """Wrapper that loads image from file and processes it."""
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    
    if img is None:
        print(f"  [ERROR] Cannot read: {image_path}")
        return None
    
    return process_image_api(img, pose_landmarker, face_landmarker, silhouette_landmarker, save_output)

# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    ensure_model(WRIST_MODEL_URL, WRIST_MODEL_PATH)
    ensure_model(FACE_MODEL_URL, FACE_MODEL_PATH)

    if len(sys.argv) < 2:
        print("Usage: python main.py <image_path_or_directory>")
        sys.exit(1)
    
    input_arg = sys.argv[1]
    paths = []

    # Check if the argument is a directory
    if os.path.isdir(input_arg):
        # Support common image formats
        extensions = ['*.jpg', '*.jpeg', '*.png', '*.webp']
        for ext in extensions:
            # Recursive=False so it only looks in the top level of the folder
            paths.extend(glob.glob(os.path.join(input_arg, ext)))
            # Add uppercase versions too just in case
            paths.extend(glob.glob(os.path.join(input_arg, ext.upper())))
        
        paths = sorted(list(set(paths))) # Remove duplicates and sort
        print(f"  [INFO] Found {len(paths)} images in {input_arg}")
    else:
        # If it's not a directory, treat as a list of files
        paths = sys.argv[1:]

    if not paths:
        print(f"  [ERROR] No valid images found at: {input_arg}")
        sys.exit(1)

    # Re-using your landmarker options
    silhouette_options = PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(WRIST_MODEL_PATH)),
        running_mode=RunningMode.IMAGE,
        num_poses=1,
        output_segmentation_masks=True,
    )

    pose_options = PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(WRIST_MODEL_PATH)),
        running_mode=RunningMode.IMAGE,
        num_poses=1,
    )
    
    face_options = FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(FACE_MODEL_PATH)),
        running_mode=RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.3, 
        min_face_presence_confidence=0.3
    )

    # Use context managers for all three
    with PoseLandmarker.create_from_options(pose_options) as pose_landmarker, \
         FaceLandmarker.create_from_options(face_options) as face_landmarker, \
         PoseLandmarker.create_from_options(silhouette_options) as silhouette_landmarker:
        
        for i, path in enumerate(paths):
            print(f"\n--- Processing [{i+1}/{len(paths)}]: {os.path.basename(path)} ---")
            try:
                process_image(path, pose_landmarker, face_landmarker, silhouette_landmarker)
            except Exception as e:
                print(f"  [CRASH] Error processing {path}: {e}")
                traceback.print_exc()
                continue # Keep going even if one image fails

if __name__ == "__main__":
    run_server()
