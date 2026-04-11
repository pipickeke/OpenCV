"""

opencv案例_32：背景建模

专注Python、Java、大模型、视觉处理、算法知识分享

更多内容，请关注公众号：皮皮克克

"""
import cv2

#1, 打开视频
video_path = './data/video/slam_dunk.mp4'
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise ValueError('视频无法打开')

#2，创建MOG2背景减除器
fgbg = cv2.createBackgroundSubtractorMOG2(
    history=500, #背景模型历史帧数
    varThreshold=50, #像素与模型匹配的方差阈值
    detectShadows=True #是否检测阴影
)

#3, 主循环
while True:
    ret,frame = cap.read()
    if not ret:
        break

    #应用背景减除，得到前景掩码
    fgmask = fgbg.apply(frame)

    cv2.imshow('Original Frame', frame)
    cv2.imshow('Foreground Mask', fgmask)

    #按q退出
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

# 结束
cap.release()
cv2.destroyAllWindows()


