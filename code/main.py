from ultralytics import YOLO

# Load a pretrained YOLO11n model
model = YOLO("yolov8n.yaml")

# Train the model on the COCO8 dataset for 100 epochs
train_results = model.train(
    data="config.yaml",  # Path to dataset configuration file
    epochs=50,  # Number of training epochs

)

