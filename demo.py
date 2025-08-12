import tkinter as tk
from tkinter import filedialog
from inference_sdk import InferenceHTTPClient

# Initialize the client
CLIENT = InferenceHTTPClient(
    api_url="https://detect.roboflow.com",
    api_key="MPuOlcPipYXElwWQkibF"
)

def get_image_path():
    root = tk.Tk()
    root.withdraw()

    file_path = filedialog.askopenfilename(title="Select Image File", filetypes=[("Image files", "*.jpg;*.png;*.jpeg")])

    return file_path

def main():
    # Get image path dynamically using file dialog
    image_path = get_image_path()

    # Perform inference on the local image
    result = CLIENT.infer(image_path, model_id="automatic-boom-sprayers/2")

    # Check if any objects are detected
    if result.get("predictions"):
        # Objects detected, print 1
        print("Pest Detected\nSPRAY pesticide")

        # Print detected objects and their details, including the class name
        for prediction in result["predictions"]:
            class_name = prediction.get("class_name", "Unknown")  # Update to match new model's prediction structure
            confidence = prediction.get("confidence", 0.0)
            print(f"Pest identified: {class_name}")
            print(f"Confidence: {confidence}")

    else:
        # No objects detected, print 0
        print("No Pest Detected\nDO NOT SPRAY pesticide")

if __name__ == "__main__":
    main()
