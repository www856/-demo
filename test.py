from PIL import Image
from scipy.spatial import distance as dist
from imutils import perspective
from imutils import contours
import os
import numpy as np
import argparse
import imutils

import cv2
from ultralytics import YOLO
from cv2 import getTickCount, getTickFrequency
import time
# 定义一个中点函数，后面会用到
def midpoint(ptA, ptB):
    return ((ptA[0] + ptB[0]) * 0.5, (ptA[1] + ptB[1]) * 0.5)
#单位换算
def inches_to_mm(inches):
    return inches * 25.4


def is_point_inside_polygon(x, y, polygon):#接受一个点的坐标 (x, y) 和一个多边形的顶点列表 polygon 作为输入参数。
    """
    检查点是否在多边形内部
    参考：https://wrf.ecse.rpi.edu/Research/Short_Notes/pnpoly.html
    """
    n = len(polygon)#获取多边形的顶点数量，即多边形的边数。
    inside = False#初始化一个布尔变量 inside，用于表示点是否在多边形内部，默认为 False。
    j = n - 1#将 j 初始化为多边形顶点列表中的最后一个顶点的索引，以便进行循环迭代
    for i in range(n):
        if ((polygon[i][1] > y) != (polygon[j][1] > y)) and \
                (x < polygon[i][0] + (polygon[j][0] - polygon[i][0]) * (y - polygon[i][1]) / (
                        polygon[j][1] - polygon[i][1])):#这是一个条件判断语句，用于检查点是否在多边形的边上。它首先检查当前顶点和前一个顶点的 y 坐标是否在点 y 的上方，并根据结果执行相应操作。
            # 这是一个判断点是否在多边形内部的条件表达式，它使用了点在多边形边的两个顶点之间的线性插值来确定点的位置。
            inside = not inside#如果点在多边形的边上，则取反 inside 的值，以表示点不在多边形内部。
        j = i#将 j 更新为当前顶点的索引，以便在下一次迭代中使用
    return inside#返回变量 inside，指示点是否在多边形内部


def find_polygon_pixels(masks_xy, boxes_cls):  # 所有掩码像素点及其对应类别属性的列表
    # 初始化存储所有像素点和类别属性的列表
    all_pixels_with_cls = []

    # 遍历每个多边形
    for i, polygon in enumerate(masks_xy):
        cls = boxes_cls[i]  # 当前多边形的类别属性

        # 将浮点数坐标点转换为整数类型
        polygon = [(int(point[0]), int(point[1])) for point in polygon]

        # 找出当前多边形的边界框
        min_x = min(point[0] for point in polygon)
        max_x = max(point[0] for point in polygon)
        min_y = min(point[1] for point in polygon)
        max_y = max(point[1] for point in polygon)

        # 在边界框内遍历所有像素点
        for x in range(min_x, max_x + 1):
            for y in range(min_y, max_y + 1):
                # 检查像素点是否在多边形内部
                if is_point_inside_polygon(x, y, polygon):
                    # 将像素点坐标和类别属性组合成元组，添加到列表中
                    all_pixels_with_cls.append(((x, y), cls))

    return all_pixels_with_cls


def reconstruct_image(image_size, pixels_with_cls):
    # 创建一个和图片原始大小相同的黑色图像
    reconstructed_image = np.zeros((image_size[0], image_size[1], 3), dtype=np.uint8)

    # 将属性为 0 的像素点设为绿色，属性为 1 的像素点设为蓝色 ，其余的像素点默认为背景设为黑色
    for pixel, cls in pixels_with_cls:
        if cls == 0:
            reconstructed_image[pixel[1], pixel[0]] = [0, 255, 0]  # 绿色
        elif cls == 1:
            reconstructed_image[pixel[1], pixel[0]] = [0, 0, 255]  # 蓝色
        elif cls == 2:
            reconstructed_image[pixel[1], pixel[0]] = [255, 255, 0]  # 黄色
        else:
            reconstructed_image[pixel[1], pixel[0]] = [0, 0, 0]  # 黑色

    return reconstructed_image

# 设置一些需要改变的参数
ap = argparse.ArgumentParser()
# ap.add_argument("-i", "--image", required=True,
#                 help="path to the input image")
ap.add_argument("-w", "--width", type=float, required=True,
                help="width of the left-most object in the image (in inches)")

args = vars(ap.parse_args())

# 加载YOLOv8（或类似）实例分割模型
model = YOLO(r'E:/ultralytics-main/run/6_012desk/best.pt') #方桌 # 请根据实际路径修改
# model = YOLO(r'E:/ultralytics-main/run/7_round/best.pt')#圆桌
# results = model(r'E:/ultralytics-main/A80.jpg')
# image =
# 设置摄像头索引
cap = cv2.VideoCapture(3)

# 设置截图间隔帧数
frame_interval = 6
frame_count = 0

# 在开始循环之前初始化一个空列表来存储每个轮廓的测量结果
measurements = []

# 检查摄像头是否成功打开
if not cap.isOpened():
    print("无法打开摄像头")
    exit()
processed_contours = []  # 处理过的轮廓
while True:
    # # 读取摄像头的下一帧
    ret, frame = cap.read()
    #cv2.imshow('frame', frame)

    # 如果读取成功
    if ret:
        frame_count += 1

        # 每隔指定帧数显示一次
        if frame_count % frame_interval == 0:

            results = model(frame,conf=0.75)

            for result in results:
                boxes = result.boxes  # 输出的检测框
                masks = result.masks  # 输出的掩码信息
                classes = boxes.cls#输出的类别
                classes_sorted = sorted(classes)#0,1,2

            masks_xy = masks.xy  # 每个掩码的边缘点坐标
            boxes_cls = boxes.cls  # 每个多边形的类别属性

            annotated_frame = results[0].plot()

            # 调用函数找出每个多边形内部的点和相应的类别属性
            all_pixels_with_cls = find_polygon_pixels(masks_xy, boxes_cls)
            # image_width ,image_height = frame.shape[:2]
            # image_size = (image_width,image_height)
            image_size = frame.shape[:2]
            print('图像size：',image_size)
            #print("所有像素点和相应的类别属性：", all_pixels_with_cls)  # 在终端显示所有掩码对应的坐标以及对应的属性元组

            reconstructed_image = reconstruct_image(image_size, all_pixels_with_cls)  # 重建图像
            # Image.fromarray(reconstructed_image).save("mask_image.png")  # 保存图像
            # frame = Image.fromarray(reconstructed_image)

            # 如果你需要将图像转换为灰度图像，你需要先将Pillow图像对象转换回NumPy数组
            img = np.array(Image.fromarray(reconstructed_image))  # 将Pillow图像转换为NumPy数组
            bgr_image = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


            # 将图像转换为灰度图像
            gray_frame = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)

            # 进行边缘检测
            edged = cv2.Canny(gray_frame, 0, 150)

            # #查找轮廓
            # 最外层
            # cnts = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = cv2.findContours(edged, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            contours = imutils.grab_contours(contours)

            contour_areas = [cv2.contourArea(contour) for contour in contours]

            # # 寻找相似轮廓并删除
            # unique_areas = []  # 用于存储已经出现过的轮廓面积
            # cnts = []
            # for i, contour in enumerate(contours):
            #     if contour_areas[i] not in unique_areas:
            #         cnts.append(contour)
            #         unique_areas.append(contour_areas[i])
            #     else:
            #         continue

            # 寻找相似轮廓并删除
            epsilon = 1  # 容忍误差

            unique_contours = []  # 用于存储已经出现过的轮廓面积
            cnts = []

            for i, contour in enumerate(contours):
                area = contour_areas[i]
                is_unique = True

                # 检查当前轮廓是否与已经出现过的轮廓相似
                for unique_contour in cnts:
                    if cv2.matchShapes(contour, unique_contour, cv2.CONTOURS_MATCH_I1, 0.0) < epsilon:
                        is_unique = False
                        break

                # 如果当前轮廓面积与已经出现过的面积不相似，则添加到列表中
                if is_unique:
                    cnts.append(contour)
            # 对轮廓按照从大到小排序
            # sorted_cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
            cnts = sorted(cnts, key=cv2.contourArea, reverse=True)

            # 初始化 'pixels per metric'
            pixelsPerMetric = None

            # 循环遍历每一个轮廓

            for c in cnts:

                if cv2.contourArea(c) > 0:
                    # 根据物体轮廓计算出外切矩形框
                    # orig = image.copy()


                    box = cv2.minAreaRect(c)
                    box = cv2.cv.BoxPoints(box) if imutils.is_cv2() else cv2.boxPoints(box)
                    box = np.array(box, dtype="int")

                    # 按照top-left, top-right, bottom-right, bottom-left的顺序对轮廓点进行排序，并绘制外切的BB，用绿色的线来表示
                    box = perspective.order_points(box)
                    cv2.drawContours(annotated_frame, [box.astype("int")], -1, (0, 255, 0), 2)

                    # 绘制BB的4个顶点，用红色的小圆圈来表示
                    for (x, y) in box:
                        cv2.circle(img, (int(x), int(y)), 5, (0, 0, 255), -1)

                    # 分别计算top-left 和top-right的中心点和bottom-left 和bottom-right的中心点坐标
                    (tl, tr, br, bl) = box
                    (tltrX, tltrY) = midpoint(tl, tr)#顶部中心
                    (blbrX, blbrY) = midpoint(bl, br)#底部中心

                    # 分别计算top-left和bottom-left的中心点和top-righ和bottom-right的中心点坐标
                    (tlblX, tlblY) = midpoint(tl, bl)#左中心
                    (trbrX, trbrY) = midpoint(tr, br)#右中心

                    #桌子分区
                    # area1 = (0 ,0 ,tltrX, tlblY)
                    # area2 = (tltrX, tltrY, trbrX ,trbrY)
                    # area3 = (tlblX, tlblY ,blbrX, blbrY)
                    # area4 = (tltrX, tlblY, tltrX*2, tlblY*2)
                    #
                    # # 将区域信息输出到图像上
                    # font = cv2.FONT_HERSHEY_SIMPLEX
                    # cv2.putText(img, 'Area 1', (int(area1[0]), int(area1[1])), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                    # cv2.putText(img, 'Area 2', (int(area2[0]), int(area2[1])), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                    # cv2.putText(img, 'Area 3', (int(area3[0]), int(area3[1])), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                    # cv2.putText(img, 'Area 4', (int(area4[0]), int(area4[1])), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


                    # 绘制BB的4条边的中心点，用蓝色的小圆圈来表示
                    cv2.circle(annotated_frame, (int(tltrX), int(tltrY)), 5, (255, 0, 0), -1)
                    cv2.circle(annotated_frame, (int(blbrX), int(blbrY)), 5, (255, 0, 0), -1)
                    cv2.circle(annotated_frame, (int(tlblX), int(tlblY)), 5, (255, 0, 0), -1)
                    cv2.circle(annotated_frame, (int(trbrX), int(trbrY)), 5, (255, 0, 0), -1)

                    # 在中心点之间绘制直线，用紫红色的线来表示
                    cv2.line(annotated_frame, (int(tltrX), int(tltrY)), (int(blbrX), int(blbrY)),
                             (255, 0, 255), 2)
                    cv2.line(annotated_frame, (int(tlblX), int(tlblY)), (int(trbrX), int(trbrY)),
                             (255, 0, 255), 2)

                    # 计算两个中心点之间的欧氏距离，即图片距离
                    dB = dist.euclidean((tltrX, tltrY), (blbrX, blbrY))
                    dA = dist.euclidean((tlblX, tlblY), (trbrX, trbrY))

                    # 初始化测量指标值，参考物体在图片中的宽度已经通过欧氏距离计算得到，参考物体的实际大小已知
                    if pixelsPerMetric is None:
                        pixelsPerMetric = dB / args["width"]

                    # 计算目标的实际大小（宽和高），用英尺来表示
                    dimA = dA / pixelsPerMetric
                    dimB = dB / pixelsPerMetric

                    # 转化为mm,保留一位小数
                    DA = round(inches_to_mm(dimA), 1)
                    DB = round(inches_to_mm(dimB), 1)




                    measurements.append([DA, DB])

                cv2.putText(annotated_frame, "{:.1f}mm".format(DA),
                            (int(tltrX - 15), int(tltrY - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (255, 255, 255), 2)
                cv2.putText(annotated_frame, "{:.1f}mm".format(DB),
                            (int(trbrX + 10), int(trbrY)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (255, 255, 255), 2)

            measurement = []

            for i,d in enumerate(measurements):
                if d not in measurement:
                    if i==0:
                        measurement.append(d)
                    if i>=1 and d[1]!=550.0:
                        measurement.append(d)

            for i,(DA, DB) in zip(classes_sorted,measurement):


                print("classes = {:.0f},DA = {:.1f}mm, DB = {:.1f}mm".format(i,DA, DB))

            cv2.imshow('img', annotated_frame)
              # show image
            #cv2.imshow("image", img)
            cv2.waitKey(0)

    # 释放资源并关闭所有窗口

cap.release()
cv2.destroyAllWindows()