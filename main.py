from model.model import Model
from motion.motionAnalysis import MotionAnalyzer
from utils.convert import track_to_list

# JUST FOR TEST

model = Model()
res = model.predict("data/cctv1.mp4")
