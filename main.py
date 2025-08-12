import cv2
import os
from inference_sdk import InferenceHTTPClient

# Initialize depth camera capture object
cap = cv2.VideoCapture(0)  # Use the VideoCapture index (0) for the default camera

# Check if the depth camera is opened successfully
if not cap.isOpened():
    print("Error: Unable to open depth camera.")
    exit()

# Create a directory to save the captured images
output_dir = "captured_images"
os.makedirs(output_dir, exist_ok=True)

# Loop to capture frames from the depth camera
frame_count = 0
while True:
    # Capture frame-by-frame
    ret, frame = cap.read()

    # Check if the frame is captured successfully
    if not ret:
        print("Error: Failed to capture frame.")
        break

    # Save the frame as an image
    output_path = os.path.join(output_dir, f"frame_{frame_count:04d}.jpg")
    cv2.imwrite(output_path, frame)

    # Increment the frame count
    frame_count += 1

    # Break the loop if desired number of frames captured
    if frame_count >= 20:  
        break

# Release the capture object
cap.release()

# Initialize the client
CLIENT = InferenceHTTPClient(
    api_url="https://detect.roboflow.com",
    api_key="Xb0xY7YjLFhmxQ6QHedl"
)

def main():
    # Get image path dynamically using the last captured frame
    last_frame_path = os.path.join(output_dir, f"frame_{frame_count-1:04d}.jpg")

    # Perform inference on the captured image
    result = CLIENT.infer(last_frame_path, model_id="automated_boom_sprayer01/1")

    # Check if any objects are detected
    if result.get("predictions"):
        # Objects detected, print 1
        print("Pest Detected\nSPRAY pesticide")

        # Print detected objects and their details, including the class name
        for prediction in result["predictions"]:
            class_name = prediction.get("class", "Unknown")
            confidence = prediction.get("confidence", 0.0)
            print(f"Pest identified: {class_name}")  # Print the class name instead of the label
            print(f"Confidence: {confidence}")

    else:
        # No objects detected, print 0
        print("No Pest Detected\nDO NOT SPRAY pesticide")

if __name__ == "__main__":
    main()
