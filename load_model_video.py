import numpy as np
import cv2
import os
from face_recognition import *  # Import all functions from your face_recognition.py

def process_frame(frame, face_recognizer, name_dict, faces_detected, gray_img):
    """Process each detected face in the frame"""
    for face in faces_detected:
        (x, y, w, h) = face
        roi_gray = gray_img[y:y + h, x:x + w]
        
        # Convert roi_gray to correct format if needed
        if len(roi_gray.shape) == 3:
            roi_gray = cv2.cvtColor(roi_gray, cv2.COLOR_BGR2GRAY)
        
        # Ensure roi_gray is the correct size for your model
        try:
            label, confidence = face_recognizer.predict(roi_gray)
            # Convert frame to correct format if needed
            if isinstance(frame, np.ndarray):
                # Draw rectangle
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                
                # Add text labels
                predicted_name = name_dict.get(label, "Unknown")
                confidence_text = f"{confidence:.2f}%"
                
                # Put text for name
                cv2.putText(frame, predicted_name, (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
                
                # Put text for confidence
                cv2.putText(frame, confidence_text, (x, y+h+25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        except Exception as e:
            print(f"Error processing face: {str(e)}")
            
    return frame

def process_frame(frame, face_recognizer, name_dict, faces_detected, gray_img):
    """Process each detected face in the frame"""
    for face in faces_detected:
        (x, y, w, h) = face
        roi_gray = gray_img[y:y + h, x:x + w]
        
        # Convert roi_gray to correct format if needed
        if len(roi_gray.shape) == 3:
            roi_gray = cv2.cvtColor(roi_gray, cv2.COLOR_BGR2GRAY)
        
        # Ensure roi_gray is the correct size for your model
        try:
            label, confidence = face_recognizer.predict(roi_gray)
            
            # Get gender and emotion from analyze_face function
            gender, emotion = analyze_face(frame, face)
            
            # Convert frame to correct format if needed
            if isinstance(frame, np.ndarray):
                # Draw rectangle
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                
                # Add text labels
                predicted_name = name_dict.get(label, "Unknown")
                confidence_text = f"{confidence:.2f}%"
                gender_emotion_text = f"Gender: {gender}, Mood: {emotion}"
                
                # Put text for name
                cv2.putText(frame, predicted_name, (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
                
                # Put text for confidence
                cv2.putText(frame, confidence_text, (x, y+h+25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                
                # Put text for gender and emotion
                cv2.putText(frame, gender_emotion_text, (x, y+h+50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        except Exception as e:
            print(f"Error processing face: {str(e)}")
            
    return frame
    q
def add_ui_elements(frame, faces_detected):
    """Add UI elements to the frame"""
    if isinstance(frame, np.ndarray):
        # Add face count
        face_count_text = f"Faces detected: {len(faces_detected)}"
        cv2.putText(frame, face_count_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return frame

def main():
    # Initialize face recognizer
    face_recognizer = cv2.face.LBPHFaceRecognizer_create()
    face_recognizer.read(r'/Users/rahulsharma/ML_project/Face_recognition/trainingData.yml')

    # Initialize video capture
    cap = cv2.VideoCapture(0)
    
    # Configure camera properties for better quality (if supported)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    # Dictionary for name mapping
    name = {0: "vikramjeet"}

    print("Press 'q' to exit")
    print("Starting face recognition...")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break

            # Ensure frame is in correct format
            if frame is None or not isinstance(frame, np.ndarray):
                print("Error: Invalid frame format")
                continue

            # Convert frame to RGB if needed
            if len(frame.shape) == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

            # Detect faces
            faces_detected, gray_img = faceDetection(frame)
            
            if len(faces_detected) > 0:
                # Process each detected face
                frame = process_frame(frame, face_recognizer, name, faces_detected, gray_img)
            
            # Add UI elements regardless of face detection
            frame = add_ui_elements(frame, faces_detected)

            # Resize frame for display
            display_width = 1000
            aspect_ratio = frame.shape[1] / frame.shape[0]
            display_height = int(display_width / aspect_ratio)
            
            resized_frame = cv2.resize(frame, (display_width, display_height))

            # Create window with useful properties
            cv2.namedWindow("Face Recognition", cv2.WINDOW_NORMAL)
            cv2.setWindowProperty("Face Recognition", cv2.WND_PROP_TOPMOST, 1)
            
            # Show the frame
            cv2.imshow("Face Recognition", resized_frame)

            # Check for 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("Exiting...")
                break

    except Exception as e:
        print(f"An error occurred: {str(e)}")
    
    finally:
        # Clean up
        cap.release()
        cv2.destroyAllWindows()
        
        # Ensure all windows are closed properly
        for i in range(4):
            cv2.waitKey(1)

if __name__ == "__main__":
    main()