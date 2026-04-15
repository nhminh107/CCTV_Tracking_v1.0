from model.model import Model
from motion.motionAnalysis import MotionAnalyzer
from utils.convert import track_to_list

# JUST FOR TEST

model = Model()
res = model.predict("data/cctv1.mp4")
motion_analyzer = MotionAnalyzer()

for it in res:
    box_T = it[0].boxes.xyxy
    id_T = it[0].boxes.id
    res2 = track_to_list(box_T, id_T)
    ma1 = motion_analyzer.update(res2)
    print(ma1)
