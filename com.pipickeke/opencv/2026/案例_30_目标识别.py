"""

opencv案例_30：目标识别

专注Python、Java、大模型、视觉处理、算法知识分享

更多内容，请关注公众号：皮皮克克

"""
import cv2
import matplotlib.pyplot as plt
import numpy as np

# 解决中文乱码
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

#1, 加载目标模版图像
template_path = './data/img/luckin_coffee.jpg'
template = cv2.imread(template_path, cv2.IMREAD_COLOR)
#转为灰度图，因为下面的ORB只能处理灰度图
gray_template = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)

#2, 初始化特征提取
orb = cv2.ORB_create(nfeatures=500)
# 特征点匹配器
# BFMatcher: Brute Force Matcher 暴力匹配器
# crossCheck 开启双向验证：目标验证模版，模版也验证目标
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

# 提取特征
# kp_template: 图片里面的关键点
# des_template： 特征点的描述子
# 例如：kp_template = 这个人脸上的关键位置（眼角、鼻尖、嘴角…）
# des_template = 这些位置的详细特征（单眼皮？鼻梁多高？…）
kp_template, des_template = orb.detectAndCompute(gray_template, None)
if des_template is None:
    raise ValueError("无法提取特征")

print(f"模版特征已加载，提取出{len(kp_template)}个关键点")

#3，加载目标图像
target = cv2.imread('./data/img/luckin_coffee_in_scene.jpg')

#用于plt显示
target_to_show = cv2.cvtColor(target, cv2.COLOR_BGR2RGB)
#用于检测
target_gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)

#4, 在目标图像中检测
kp_target, des_target = orb.detectAndCompute(target_gray, None)

if des_target is not None:
    # 把两图片的特征点一对一对匹配
    matches = bf.match(des_template, des_target)
    # 排序
    matches = sorted(matches, key=lambda x: x.distance)
    # 只保留顺序较高的（比较像的）
    good_matches = [m for m in matches if m.distance < 50]
    print(f"匹配到{len(good_matches)}个有效匹配点")

    # 显示
    if len(good_matches) >= 10:
        #获取坐标
        # reshape(-1,1,2) : 把二维坐标转换为三维的，因为opencv的强制要求
        """
        [[x1,y1],
         [x2,y2],
         [x3,y3]]
        形状：(3, 2)
        
        reshape后：
        [[[x1,y1]],
         [[x2,y2]],
         [[x3,y3]]]
        形状：(3, 1, 2)
        """
        src_pts = np.float32([kp_template[m.queryIdx].pt for m in good_matches]).reshape(-1,1,2)
        dst_pts = np.float32([kp_target[m.trainIdx].pt for m in good_matches]).reshape(-1,1,2)

        # 计算单性矩阵
        # cv2.RANSAC 超级智能算法
        # 允许点有 5 个像素 的误差
        H,mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)


        if H is not None:
            h,w = template.shape[:2]
            # 边框
            pts = np.float32([[0,0], [0, h-1], [w-1,h-1], [w-1,0]]).reshape(-1,1,2)
            # 投影
            dst = cv2.perspectiveTransform(pts, H)

            # 绘制识别框
            result_img = cv2.polylines(target.copy(), [np.int32(dst)], True, (0,255,0), 3)
            cv2.putText(result_img, "Target Recognized!", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        else:
            result_img = target.copy()
            cv2.putText(result_img, "Recognition Failed", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    else:
        result_img = target.copy()
        cv2.putText(result_img, "Not Found", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)


#5,结果显示
plt.figure(figsize=(12,6))
plt.subplot(1,2,1)
plt.imshow(cv2.cvtColor(template, cv2.COLOR_BGR2RGB))
plt.title("原图")

plt.subplot(1,2,2)
plt.imshow(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
plt.title("检测图")
plt.tight_layout()
plt.show()


