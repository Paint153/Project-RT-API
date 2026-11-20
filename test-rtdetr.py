from ultralytics import RTDETR

model = RTDETR("models/rtdetr_model.pt")

print(model.names)
