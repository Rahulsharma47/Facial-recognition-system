import cv2
import threading

# Initialize variables
cpt = 0
max_images = 200  # Maximum number of images to capture
stop_capture = False  # Flag to stop the capture loop


def check_for_stop():
    """Check terminal input to stop the program."""
    global stop_capture
    input("Press Enter at any time to stop capturing...\n")
    stop_capture = True


# Start the webcam video stream
vidStream = cv2.VideoCapture(0)

# Start a separate thread for checking terminal input
input_thread = threading.Thread(target=check_for_stop)
input_thread.start()

while cpt < max_images and not stop_capture:  # Stop if limit is reached or user stops it
    ret, frame = vidStream.read()  # Read frame and return code

    if not ret:  # Check if the frame is captured correctly
        print("Failed to capture image. Exiting.")
        break

    # Show the frame in a window
    cv2.imshow("Dataset Creation", frame)

    # Save the captured frame to the specified path
    cv2.imwrite(f"/Users/rahulsharma/ML_project/Face_recognition/images/0/image{cpt:04d}.jpg", frame)
    cpt += 1

    # Check for 'q' key press to exit
    if cv2.waitKey(10) == ord('q'):
        print("Exiting...")
        break

# Release the video stream and close the window
vidStream.release()
cv2.destroyAllWindows()

print(f"Dataset creation complete. {cpt} images saved.")
