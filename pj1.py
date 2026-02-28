
import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict, deque
import time


VIDEO_PATH      = "Video_py/videoplayback.mp4"   
MODEL_PATH      = "yolov8n.pt"
CONF_THRESHOLD  = 0.45
IOU_THRESHOLD   = 0.15   
VELOCITY_WINDOW = 8      
SUDDEN_STOP_THR = 25    
FAST_SPEED_THR  = 8      
CONFIRM_FRAMES  = 4   
COOLDOWN_SEC    = 5      
VEHICLE_LABELS  = {"car", "motorcycle", "bus", "truck"}


CLR_BOX_NORMAL   = (0, 220, 100)
CLR_BOX_INVOLVED = (0, 140, 255)
CLR_ALERT        = (0, 0, 255)
CLR_TEXT         = (255, 255, 255)
CLR_HUD_BG       = (20, 20, 20)



def compute_iou(boxA, boxB):
    
    xA = max(boxA[0], boxB[0]);  yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]);  yB = min(boxA[3], boxB[3])
    inter_w = max(0, xB - xA);  inter_h = max(0, yB - yA)
    inter   = inter_w * inter_h
    if inter == 0:
        return 0.0
    areaA = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    areaB = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])
    return inter / float(areaA + areaB - inter)


def centroid(box):
    return ((box[0]+box[2])//2, (box[1]+box[3])//2)


def draw_rounded_rect(img, pt1, pt2, color, radius=8, thickness=-1):
 
    x1, y1 = pt1;  x2, y2 = pt2
    overlay = img.copy()
    cv2.rectangle(overlay, (x1+radius, y1), (x2-radius, y2), color, thickness)
    cv2.rectangle(overlay, (x1, y1+radius), (x2, y2-radius), color, thickness)
    for cx, cy in [(x1+radius, y1+radius), (x2-radius, y1+radius),
                   (x1+radius, y2-radius), (x2-radius, y2-radius)]:
        cv2.circle(overlay, (cx, cy), radius, color, thickness)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)



class VehicleTracker:
   

    def __init__(self, max_lost=10, iou_min=0.25):
        self.next_id   = 0
        self.tracks    = {}        
        self.max_lost  = max_lost
        self.iou_min   = iou_min

    def update(self, detections):
        
        if not detections:
            for tid in list(self.tracks):
                self.tracks[tid]["lost"] += 1
                if self.tracks[tid]["lost"] > self.max_lost:
                    del self.tracks[tid]
            return []

        active_ids = [tid for tid, t in self.tracks.items() if t["lost"] == 0]
        used_dets  = set()
        matched    = {}   
        for tid in active_ids:
            best_iou  = self.iou_min
            best_didx = -1
            for didx, det in enumerate(detections):
                if didx in used_dets:
                    continue
                iou = compute_iou(self.tracks[tid]["box"], det[:4])
                if iou > best_iou:
                    best_iou  = iou
                    best_didx = didx
            if best_didx >= 0:
                matched[tid]          = best_didx
                used_dets.add(best_didx)

        for tid, didx in matched.items():
            det = detections[didx]
            self.tracks[tid]["box"]   = det[:4]
            self.tracks[tid]["label"] = det[4]
            self.tracks[tid]["lost"]  = 0
            self.tracks[tid]["history"].append(centroid(det[:4]))


        for tid in active_ids:
            if tid not in matched:
                self.tracks[tid]["lost"] += 1

        for tid in list(self.tracks):
            if self.tracks[tid]["lost"] > self.max_lost:
                del self.tracks[tid]


        for didx, det in enumerate(detections):
            if didx not in used_dets:
                self.tracks[self.next_id] = {
                    "box":     det[:4],
                    "label":   det[4],
                    "lost":    0,
                    "history": deque([centroid(det[:4])], maxlen=VELOCITY_WINDOW+2),
                }
                self.next_id += 1

        result = []
        for tid, t in self.tracks.items():
            if t["lost"] > 0:
                continue
            hist = t["history"]
            if len(hist) >= 2:
                dxs = [abs(hist[k][0]-hist[k-1][0]) for k in range(1, len(hist))]
                dys = [abs(hist[k][1]-hist[k-1][1]) for k in range(1, len(hist))]
                speed = float(np.mean([np.hypot(dx, dy) for dx, dy in zip(dxs, dys)]))
            else:
                speed = 0.0
            result.append((*t["box"], t["label"], tid, speed))
        return result

def main():
    model   = YOLO(MODEL_PATH)
    cap     = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {VIDEO_PATH}")
        return

    tracker          = VehicleTracker()
    accident_counter = 0         
    last_alert_time  = 0        
    frame_idx        = 0
 
    peak_speed: dict[int, float] = defaultdict(float)

    print("[INFO] Starting — press Q to quit.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

    
        results    = model(frame, verbose=False)
        detections = []
        for r in results:
            for box in r.boxes:
                cls   = int(box.cls[0])
                conf  = float(box.conf[0])
                label = model.names[cls]
                if label in VEHICLE_LABELS and conf >= CONF_THRESHOLD:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
 
                    if (x2-x1) > 20 and (y2-y1) > 20:
                        detections.append((x1, y1, x2, y2, label))
 
        tracked = tracker.update(detections)
 
        for *box, label, tid, speed in tracked:
            if speed > peak_speed[tid]:
                peak_speed[tid] = speed
 
        involved_ids     = set()
        raw_collision    = False
        sudden_stop_flag = False

        boxes_by_id = {tid: box for *box, label, tid, speed in
                       [(t[0],t[1],t[2],t[3],t[4],t[5],t[6]) for t in tracked]}

        for i, ti in enumerate(tracked):
            x1,y1,x2,y2, label_i, tid_i, speed_i = ti
            box_i = (x1,y1,x2,y2)

           
            if peak_speed[tid_i] > FAST_SPEED_THR and speed_i < SUDDEN_STOP_THR * 0.4:
                sudden_stop_flag = True

            for tj in tracked[i+1:]:
                x3,y3,x4,y4, label_j, tid_j, speed_j = tj
                box_j = (x3,y3,x4,y4)

                iou = compute_iou(box_i, box_j)
                if iou >= IOU_THRESHOLD:
                    raw_collision = True
                    involved_ids.add(tid_i)
                    involved_ids.add(tid_j)

       
        high_iou = any(
            compute_iou(
                (tracked[i][0], tracked[i][1], tracked[i][2], tracked[i][3]),
                (tracked[j][0], tracked[j][1], tracked[j][2], tracked[j][3])
            ) >= 0.40
            for i in range(len(tracked))
            for j in range(i+1, len(tracked))
        )

        collision_signal = raw_collision and (sudden_stop_flag or high_iou)

        if collision_signal:
            accident_counter += 1
        else:
            accident_counter = max(0, accident_counter - 1)

        now            = time.time()
        cooldown_ok    = (now - last_alert_time) >= COOLDOWN_SEC
        accident_alert = (accident_counter >= CONFIRM_FRAMES) and cooldown_ok

        if accident_alert:
            last_alert_time = now
 
        for ti in tracked:
            x1,y1,x2,y2, label, tid, speed = ti
            color = CLR_BOX_INVOLVED if tid in involved_ids else CLR_BOX_NORMAL
            cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)

            badge = f"{label} #{tid}  {speed:.1f}px/f"
            (tw, th), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(frame, (x1, y1-th-6), (x1+tw+4, y1), color, -1)
            cv2.putText(frame, badge, (x1+2, y1-4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,0,0), 1, cv2.LINE_AA)

         
            hist = list(tracker.tracks[tid]["history"])
            for k in range(1, len(hist)):
                alpha = k / len(hist)
                col   = tuple(int(c * alpha) for c in color)
                cv2.line(frame, hist[k-1], hist[k], col, 1)

       
        hud_h = 56
        overlay = frame.copy()
        cv2.rectangle(overlay, (0,0), (frame.shape[1], hud_h), CLR_HUD_BG, -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        hud_text = (f"Frame: {frame_idx:05d}  |  "
                    f"Vehicles: {len(tracked):02d}  |  "
                    f"Confirm: {min(accident_counter, CONFIRM_FRAMES)}/{CONFIRM_FRAMES}  |  "
                    f"Cooldown: {max(0, COOLDOWN_SEC-(now-last_alert_time)):.1f}s")
        cv2.putText(frame, hud_text, (12, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, CLR_TEXT, 1, cv2.LINE_AA)

    
        if accident_alert or (accident_counter >= CONFIRM_FRAMES and not cooldown_ok):
            bh = 80
            overlay2 = frame.copy()
            cv2.rectangle(overlay2, (0, frame.shape[0]-bh),
                          (frame.shape[1], frame.shape[0]), (0,0,200), -1)
            cv2.addWeighted(overlay2, 0.7, frame, 0.3, 0, frame)

            msg = "⚠  ACCIDENT DETECTED  ⚠"
            (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_DUPLEX, 1.1, 2)
            tx = (frame.shape[1] - tw) // 2
            ty = frame.shape[0] - bh//2 + th//2
            cv2.putText(frame, msg, (tx, ty),
                        cv2.FONT_HERSHEY_DUPLEX, 1.1, (255,255,255), 2, cv2.LINE_AA)

        cv2.imshow("Accident Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Done.")


if __name__ == "__main__":
    main()