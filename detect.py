import cv2
import numpy as np
from collections import deque
from datetime import datetime
import math
import argparse
from ultralytics import YOLO

# =========================
# CONFIG
# =========================
WEIGHTS_DEFAULT = "best_nano_111.pt"

# Multi-level thresholds (สัดส่วนพื้นที่ของกรอบต่อพื้นที่ภาพ + Optical Flow)
AREA_WARN = 0.015   # 1.5%
AREA_CRIT = 0.05    # 5%
FLOW_WARN = 1.2     # px/frame 
FLOW_CRIT = 3.0     # px/frame

# Fire growth tracking
HISTORY_LEN = 60            # เก็บ 60 เฟรมล่าสุด (~2 วินาทีที่ 30 FPS)
GROWTH_SLOPE_WARN = 0.004   # slope ขั้นเตือน
GROWTH_SLOPE_CRIT = 0.012   # slope ขั้นวิกฤต

# Adaptive sensitivity ตามความสว่างเฉลี่ยของภาพ (value channel 0-255)
ADAPT_LOW_LIGHT_BOOST = 1.4   # กลางคืน -> เพิ่มความไว
ADAPT_BRIGHT_DROP = 0.8       # กลางวันจัด -> ลดความไว
LOW_LIGHT_V = 70
BRIGHT_V = 180

# ลูกศร AR แสดงทิศควัน
AR_STEP = 30        # sampling grid for arrows
AR_SCALE = 0.8      # arrow length scale

# =========================
# Utility Functions 🛠️
# (ลบ ensure_log_header ออก)
# =========================

def estimate_flame_temp_from_h(hue: float) -> int:
    """ประมาณอุณหภูมิจาก Hue (0-179 ของ OpenCV HSV)"""
    if hue >= 95:
        return 1400
    if 25 <= hue < 95:
        return int(1100 + (hue-25) * (250/70))
    if 10 <= hue < 25:
        return int(900 + (hue-10) * (200/15))
    return 800

def bbox_area_ratio(x1,y1,x2,y2,frame_area)->float:
    """คำนวณสัดส่วนพื้นที่อย่างรวดเร็ว"""
    a = (x2-x1) * (y2-y1)
    return a / float(frame_area + 1e-6)

def mean_h_v_in_bbox_np(frame_bgr, box):
    """ใช้ Numpy array ops เพื่อความเร็วในการหาค่าเฉลี่ย H และ V"""
    x1,y1,x2,y2 = [int(v) for v in box]
    x1 = max(0,x1); y1 = max(0,y1)
    x2 = min(frame_bgr.shape[1], x2); y2 = min(frame_bgr.shape[0], y2)
    
    if x2 <= x1 or y2 <= y1:
        return None, None
    
    crop = frame_bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    
    h_mean = np.mean(hsv[..., 0])
    v_mean = np.mean(hsv[..., 2])
    return h_mean, v_mean

def optical_flow(prev_gray, gray):
    """คำนวณ Optical Flow Farneback"""
    flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None,
                                        0.5, 3, 15, 3, 5, 1.2, 0)
    mag, ang = cv2.cartToPolar(flow[...,0], flow[...,1], angleInDegrees=True)
    return flow, mag, ang

def direction_text_from_vector(vx, vy):
    # OpenCV y axis down; ใช้ทิศตามจอ
    ang = (math.degrees(math.atan2(-vy, vx)) + 360) % 360
    dirs = ['Right','Up-Right','Up','Up-Left','Left','Down-Left','Down','Down-Right']
    idx = int(((ang + 22.5) % 360) // 45)
    return dirs[idx], ang

def clock_position_text(cx, cy, W, H):
    """ระบุตำแหน่งของจุดศูนย์กลางเป็นตำแหน่งนาฬิกา"""
    dx = cx - (W/2)
    dy = (H/2) - cy  # หมุนแกน y ให้ขึ้นเป็นบวก
    ang = (math.degrees(math.atan2(dy, dx)) + 360) % 360
    # 12 ชั่วโมงรอบวง
    hour = int((ang + 15) // 30) + 3
    hour = ((hour - 1) % 12) + 1
    return f"{hour} o'clock"

def polyfit_slope(values_deque: deque):
    """คำนวณความชันแนวโน้มด้วย Linear Regression"""
    if len(values_deque) < 5:
        return 0.0
    y = np.array(values_deque, dtype=np.float32)
    x = np.arange(len(y), dtype=np.float32)
    try:
        k, b = np.polyfit(x, y, 1)
        return float(k)
    except np.linalg.LinAlgError:
        return 0.0
    except Exception:
        return 0.0

def put_filled_rect_text(img, text, org, color=(0,0,0), fg=(255,255,255), scale=0.6, thickness=1, pad=6, font=cv2.FONT_HERSHEY_SIMPLEX):
    """วาดข้อความที่มีพื้นหลังทึบ"""
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x,y = org
    cv2.rectangle(img, (x-pad, y-th-pad), (x+tw+pad, y+pad), color, -1)
    cv2.putText(img, text, (x, y), font, scale, fg, thickness, cv2.LINE_AA)

# =========================
# Main Class 🧠
# =========================
class FireSmokeVI:
    def __init__(self, weights=WEIGHTS_DEFAULT, conf=0.25, device=None):
        self.model = YOLO(weights)
        self.conf = conf
        self.device = device
        self.prev_gray = None
        self.fire_area_hist = deque(maxlen=HISTORY_LEN)

        self.class_map = self.model.names
        self.fire_alias = {"fire","flame"}
        self.smoke_alias = {"smoke","smokes","fume","fumes"}

    def is_fire(self, name:str)->bool:
        return name and name.lower() in self.fire_alias

    def is_smoke(self, name:str)->bool:
        return name and name.lower() in self.smoke_alias

    def adaptive_factors(self, v_mean: float):
        """กำหนดตัวคูณความไวตามความสว่างเฉลี่ยของภาพ"""
        area_boost = 1.0
        flow_boost = 1.0
        if v_mean < LOW_LIGHT_V:
            area_boost = ADAPT_LOW_LIGHT_BOOST
            flow_boost = ADAPT_LOW_LIGHT_BOOST
        elif v_mean > BRIGHT_V:
            area_boost = ADAPT_BRIGHT_DROP
            flow_boost = ADAPT_BRIGHT_DROP
        return area_boost, flow_boost, v_mean

    def process(self, frame_bgr):
        H, W = frame_bgr.shape[:2]
        FRAME_AREA = W * H

        # ----- 1. Optical Flow (Optimized: ใช้ภาพที่ลดขนาด) -----
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        
        SMALL_W, SMALL_H = W // 2, H // 2
        small_gray = cv2.resize(gray, (SMALL_W, SMALL_H), interpolation=cv2.INTER_LINEAR)
        
        if self.prev_gray is None:
            self.prev_gray = small_gray.copy()
            
        flow_small, mag_small, ang_small = optical_flow(self.prev_gray, small_gray)
        self.prev_gray = small_gray
        
        flow_avg = float(np.mean(mag_small)) * 2.0 

        mean_vx = float(np.mean(flow_small[...,0])) * 2.0
        mean_vy = float(np.mean(flow_small[...,1])) * 2.0
        dir_text, dir_angle = direction_text_from_vector(mean_vx, mean_vy)
        
        # Adaptive factors
        v_mean = float(np.mean(small_gray))
        area_fac, flow_fac, v_mean = self.adaptive_factors(v_mean=v_mean) 
        area_warn = AREA_WARN * area_fac
        area_crit = AREA_CRIT * area_fac
        flow_warn = FLOW_WARN * flow_fac
        flow_crit = FLOW_CRIT * flow_fac

        # ----- 2. Detection (YOLOv8) -----
        results = self.model.predict(source=frame_bgr, conf=self.conf, verbose=False, device=self.device)[0]

        has_fire, has_smoke = False, False
        fire_area_ratio_sum = 0.0
        smoke_area_ratio_sum = 0.0
        est_temp_list = []
        smoke_masks = []
        
        biggest_bbox_area = 0
        biggest_bbox_center = (W//2, H//2)

        if hasattr(results, "boxes") and results.boxes is not None:
            boxes_xyxy = results.boxes.xyxy.cpu().numpy().astype(int)
            confidences = results.boxes.conf.cpu().numpy()
            class_ids = results.boxes.cls.cpu().numpy().astype(int)

            for i in range(len(boxes_xyxy)):
                x1,y1,x2,y2 = boxes_xyxy[i]
                cls_id = class_ids[i]
                conf = confidences[i]
                
                name = self.class_map.get(cls_id, str(cls_id))

                color = (255,255,255)
                label_txt = f"{name} {conf:.2f}"
                current_area = (x2-x1) * (y2-y1)
                
                if self.is_fire(name):
                    color = (0,0,255)
                    has_fire = True
                    r = bbox_area_ratio(x1,y1,x2,y2,FRAME_AREA)
                    fire_area_ratio_sum += r
                    
                    h_mean, v_local = mean_h_v_in_bbox_np(frame_bgr, (x1,y1,x2,y2))
                    if h_mean is not None:
                        local_boost = 1.0 + max(0, (v_local - 150) / 100) 
                        est_temp_list.append(estimate_flame_temp_from_h(h_mean) * local_boost)
                elif self.is_smoke(name):
                    color = (200,200,200)
                    has_smoke = True
                    r = bbox_area_ratio(x1,y1,x2,y2,FRAME_AREA)
                    smoke_area_ratio_sum += r
                    smoke_masks.append((x1,y1,x2,y2))

                if current_area > biggest_bbox_area:
                    biggest_bbox_area = current_area
                    biggest_bbox_center = ((x1+x2)//2, (y1+y2)//2)
                    
                cv2.rectangle(frame_bgr, (x1,y1), (x2,y2), color, 2)
                put_filled_rect_text(frame_bgr, label_txt, (x1, max(20,y1-6)),
                                     color=(0,0,0), fg=color, scale=0.55, thickness=1)

        # ----- 3. Trend & Classification -----
        self.fire_area_hist.append(fire_area_ratio_sum)
        growth_slope = polyfit_slope(self.fire_area_hist)

        area_total = fire_area_ratio_sum + smoke_area_ratio_sum
        
        # Multi-level severity
        if has_fire and (area_total > area_crit or flow_avg > flow_crit or growth_slope > GROWTH_SLOPE_CRIT):
            severity = "CRITICAL"
            sev_col = (0,0,255)
        elif (area_total > area_warn or flow_avg > flow_warn or growth_slope > GROWTH_SLOPE_WARN) and (has_fire or has_smoke):
            severity = "WARNING"
            sev_col = (0,255,255)
        else:
            severity = "SAFE"
            sev_col = (0,200,0)

        # ----- 4. Visualization (Smoke AR arrows) -----
        if smoke_masks:
            # ใช้ Flow จากภาพขนาดเต็มเพื่อความแม่นยำในการวาด AR
            flow_full, _, _ = optical_flow(cv2.resize(self.prev_gray, (W, H), interpolation=cv2.INTER_LINEAR), gray)
            
            for (x1,y1,x2,y2) in smoke_masks:
                for yy in range(y1, y2, AR_STEP):
                    for xx in range(x1, x2, AR_STEP):
                        if 0 <= yy < H and 0 <= xx < W:
                            vx = flow_full[yy, xx, 0]
                            vy = flow_full[yy, xx, 1]
                            end = (int(xx + AR_SCALE*vx), int(yy + AR_SCALE*vy))
                            cv2.arrowedLine(frame_bgr, (xx,yy), end, (150,150,150), 1, tipLength=0.3)

        # อุณหภูมิเฉลี่ยจากทุกกล่องไฟ
        est_temp = int(np.mean(est_temp_list)) if est_temp_list else None

        # ----- 5. AI Scene Description (Rule-based) -----
        summary_main = []
        
        if severity == "CRITICAL":
            summary_main.append("**CRITICAL WARNING:**")
        elif severity == "WARNING":
            summary_main.append("WARNING:")
        
        if growth_slope > GROWTH_SLOPE_CRIT:
            summary_main.append("Rapid flame expansion")
        elif growth_slope > GROWTH_SLOPE_WARN:
            summary_main.append("Fire growth detected")
            
        if has_smoke and flow_avg > flow_warn:
            summary_main.append(f"Smoke moving {dir_text.lower()}")
        elif has_smoke:
            summary_main.append("Smoke detected")
            
        pos_text = clock_position_text(*biggest_bbox_center, W, H)

        scene_summary = " ".join(summary_main)
        if scene_summary:
            scene_summary += f" @ {pos_text}"
        
        if est_temp:
             scene_summary += f" [Est. Temp: {est_temp}°C]"
        elif not scene_summary:
            scene_summary = "No significant risk detected."

        # ----- 6. HUD -----
        put_filled_rect_text(frame_bgr, f"Severity: {severity}",
                             (12, 28), color=(40,40,40), fg=sev_col, scale=0.8, thickness=2)
        put_filled_rect_text(frame_bgr, f"Flow/Growth: {flow_avg:.2f} px/f, k={growth_slope:.4f}",
                             (12, 60), color=(20,20,20), fg=(255,255,255), scale=0.6)
        put_filled_rect_text(frame_bgr, f"Area: {area_total*100:.2f}% (Th: {area_crit*100:.2f}%)",
                             (12, 92), color=(20,20,20), fg=(255,255,255), scale=0.6)

        # วาง Scene Summary ด้านล่าง
        y_base = H - 16
        put_filled_rect_text(frame_bgr, f"AI Scene: {scene_summary}",
                             (12, y_base), color=(0,0,0), fg=(255,255,255), scale=0.7, thickness=1, pad=8)

        return frame_bgr, {
            "severity": severity,
            "has_fire": has_fire,
            "has_smoke": has_smoke,
            "area_total": area_total,
            "flow_avg": flow_avg,
            "growth_slope": growth_slope,
            "smoke_dir": dir_text,
            "est_temp": est_temp
        }

# =========================
# Runner 🏃
# =========================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=WEIGHTS_DEFAULT, help="path to YOLOv8 weights (.pt)")
    ap.add_argument("--src", default="C:\\Users\\66160167\\Desktop\\detect fire and smoke\\smoke5.mp4", help="video file path or 0 for webcam")
    ap.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    ap.add_argument("--save", action="store_true", help="save annotated video to outputs/")
    args = ap.parse_args()

    model = FireSmokeVI(weights=args.weights, conf=args.conf)

    source = 0 if str(args.src).isdigit() else args.src
    cap = cv2.VideoCapture(source)
    assert cap.isOpened(), f"Cannot open source: {source}"

    # เตรียม writer ถ้าบันทึกวิดีโอ (ยังคงเก็บส่วน save video ไว้ใน outputs/)
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        output_dir = Path("outputs")
        output_dir.mkdir(exist_ok=True, parents=True)
        out_path = output_dir / f"annotated_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
        writer = cv2.VideoWriter(str(out_path), fourcc, 30.0, (w,h))
        print(f"[+] Saving annotated video -> {out_path}")

    win_name = "Fire–Smoke Visual Intelligence"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        annotated, info = model.process(frame)
        cv2.imshow(win_name, annotated)
        if writer is not None:
            writer.write(annotated)

        # กด q เพื่อออก
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    if writer is not None: writer.release()
    cv2.destroyAllWindows()
    # ลบข้อความแจ้ง Log ออก
    print(f"[✓] Processing finished.")

if __name__ == "__main__":
    main()