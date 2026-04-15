from ultralytics import YOLO
import torch
import cv2


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class Model:
    def __init__(self):
        self.model = YOLO("yolo26n.pt")

    def predict(self, videopath: str, show = False):
        return self.model.track(device=device,source=videopath,conf=0.2, show=show, line_width = 2, classes = 0, persist=True, save = True, tracker="botsort.yaml")

    def testReturn(self, videopath):
        video = cv2.VideoCapture(videopath)

        while True:
            ret, frame = video.read()

            return self.model.track(frame)


if __name__ == "__main__":
    model = Model()
    """res = model.predict(r'D:\Project_DL\CCTV_Tracking\data\cctv1.mp4')
    print(res)"""

    res = model.testReturn(r'D:\Project_DL\CCTV_Tracking\data\cctv1.mp4')
    print(res[0].boxes.xyxy)
    print(res[0].boxes.id)