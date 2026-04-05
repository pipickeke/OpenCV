"""

opencv案例_31：目标追踪

专注Python、Java、大模型、视觉处理、算法知识分享

更多内容，请关注公众号：皮皮克克

"""
import cv2

#1, 打开视频
video_path = './data/video/slam_dunk.mp4'
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise ValueError("视频无法打开")

#2,读取第一帧
ret, frame = cap.read()
if not ret:
    raise ValueError("无法读取帧")

print("正在显示第一帧，请用鼠标框选要追踪的目标，然后按 ENTER 确认。")
bbox = cv2.selectROI("select target", frame, fromCenter=False, showCrosshair=False)
cv2.destroyWindow("select target")

if bbox == (0,0,0,0):
    print(f"未选择目标，退出")
    cap.release()
    exit(1)

print(f"目标已选定")

#3, 初始化CSRT追踪器
tracker = cv2.TrackerCSRT_create()
tracker.init(frame, bbox)

#4, 开始追踪
print(f"开始追踪...，按q退出")
while True:
    ret, frame = cap.read()
    if not ret:
        print(f"播放完毕")
        break

    success, bbox = tracker.update(frame)
    if success:
        (x,y,w,h) = [int(v) for v in bbox]
        cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(frame, "Tracking", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
    else:
        cv2.putText(frame, "LOST", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("CSRT video tracker....", frame)

    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"追踪结束")