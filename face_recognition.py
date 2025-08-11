import numpy as np
import cv2
import os
from deepface import DeepFace


#Face detection is done
def faceDetection(test_img):             
    gray_img=cv2.cvtColor(test_img,cv2.COLOR_BGR2GRAY)
    face_haar=cv2.CascadeClassifier(r'/Users/rahulsharma/ML_project/Face_recognition/haarcascade_frontalface_alt.xml') #Give path to haar classifier as i have given
    faces=face_haar.detectMultiScale(gray_img,scaleFactor=1.2,minNeighbors=3)
    return faces,gray_img


#Labels for training data has been created

def labels_for_training_data(directory):
    faces=[]
    faceID=[]
    

    for path,subdirnames,filenames in os.walk(directory):
        for filename in filenames:
            if filename.startswith("."):
                print("skipping system file")
                continue
            id=os.path.basename(path)
            img_path=os.path.join(path,filename)
            print ("img_path",img_path)
            print("id: ",id)
            test_img=cv2.imread(img_path)
            if test_img is None:
                print ("Not Loaded Properly")
                continue

            faces_rect,gray_img=faceDetection(test_img)
            if len(faces_rect)!=1:
                continue
            (x,y,w,h)=faces_rect[0]
            roi_gray=gray_img[y:y+w,x:x+h]
            faces.append(roi_gray)
            faceID.append(int(id))
    return faces,faceID


#Here training Classifier is called
def train_classifier(faces,faceID):                              
    face_recognizer=cv2.face.LBPHFaceRecognizer_create()
    face_recognizer.train(faces,np.array(faceID))
    return face_recognizer

def analyze_face(img, face):
    """Analyze face for gender and emotion with improved gender handling"""
    try:
        (x, y, w, h) = face
        face_img = img[y:y+h, x:x+w]
        analysis = DeepFace.analyze(face_img, actions=['gender', 'emotion'], enforce_detection=False)
        
        if isinstance(analysis, list):
            analysis = analysis[0]
            
        # Get the dominant gender (with highest probability)
        gender_dict = analysis['gender']
        if isinstance(gender_dict, dict):
            gender = max(gender_dict.items(), key=lambda x: x[1])[0]
        else:
            gender = gender_dict  # If it's already a string
            
        emotion = max(analysis['emotion'].items(), key=lambda x: x[1])[0]
        
        return gender, emotion
    except Exception as e:
        print(f"Analysis error: {str(e)}")
        return "Unknown", "Unknown"

def draw_rounded_rect(img, face, color=(0, 255, 0), radius=15):
    """Draw a rectangle with rounded corners and gradient effect"""
    (x, y, w, h) = face
    
    # Create gradient effect
    alpha = 0.3
    overlay = img[y:y+h, x:x+w].copy()
    cv2.rectangle(overlay, (0, 0), (w, h), color, -1)
    img[y:y+h, x:x+w] = cv2.addWeighted(overlay, alpha, img[y:y+h, x:x+w], 1 - alpha, 0)
    
    # Draw rounded rectangle borders
    cv2.rectangle(img, (x+radius, y), (x+w-radius, y+h), color, 2)
    cv2.rectangle(img, (x, y+radius), (x+w, y+h-radius), color, 2)
    
    cv2.ellipse(img, (x+radius, y+radius), (radius, radius), 180, 0, 90, color, 2)
    cv2.ellipse(img, (x+w-radius, y+radius), (radius, radius), 270, 0, 90, color, 2)
    cv2.ellipse(img, (x+radius, y+h-radius), (radius, radius), 90, 0, 90, color, 2)
    cv2.ellipse(img, (x+w-radius, y+h-radius), (radius, radius), 0, 0, 90, color, 2)

def put_text(img, text, x, y, color=(255, 255, 255), bg_color=(0, 0, 0)):
    """Add stylized text with semi-transparent background and shadow effect"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 2
    padding = 10
    
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    
    # Draw semi-transparent background
    overlay = img[y-text_height-padding:y+padding, x-padding:x+text_width+padding].copy()
    cv2.rectangle(overlay, (0, 0), (text_width+2*padding, text_height+2*padding), bg_color, -1)
    alpha = 0.7
    img[y-text_height-padding:y+padding, x-padding:x+text_width+padding] = cv2.addWeighted(
        overlay, alpha, 
        img[y-text_height-padding:y+padding, x-padding:x+text_width+padding], 
        1 - alpha, 0
    )
    
    # Add text shadow
    cv2.putText(img, text, (x+2, y+2), font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)

def add_ui_elements(img, faces_detected, confidence=None, gender=None, emotion=None):
    """Add modern UI elements with improved layout and styling"""
    h, w = img.shape[:2]
    
    # Add stylish top bar
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, 60), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)
    
    # Add bottom info panel
    cv2.rectangle(overlay, (0, h-120), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)
    
    # Status information with color coding
    if len(faces_detected) == 0:
        status_text = "No Face Detected"
        status_color = (0, 0, 255)
    else:
        status_text = f"Detected Faces: {len(faces_detected)}"
        status_color = (0, 255, 0)
    
    put_text(img, status_text, 20, h-90, color=status_color)
    
    # Add gender and emotion with improved styling
    if gender and emotion:
        emotion_color = {
            'happy': (0, 255, 0),
            'sad': (255, 0, 0),
            'angry': (0, 0, 255),
            'neutral': (255, 255, 0)
        }.get(emotion.lower(), (255, 255, 255))
        
        put_text(img, f"Gender: {gender}", 20, h-60)
        put_text(img, f"Emotion: {emotion}", 20, h-30, color=emotion_color)
    
    # Add confidence meter with color gradient
    if confidence is not None:
        recognition_percent = max(0, min(100, 100 - confidence))
        
        if recognition_percent < 50:
            conf_color = (0, 0, 255)  # Red
        elif recognition_percent < 70:
            conf_color = (0, 165, 255)  # Orange
        else:
            conf_color = (0, 255, 0)  # Green
            
        conf_text = f"Match: {recognition_percent:.1f}%"
        put_text(img, conf_text, w-200, h-30, color=conf_color)
    
    # Add quit instruction in top bar
    put_text(img, "Press 'q' to quit", w-200, 40, color=(255, 255, 255))
    
    # Add decorative frame
    cv2.rectangle(img, (10, 10), (w-10, h-10), (0, 255, 0), 2)

def process_frame(frame, face_recognizer, name_dict, faces_detected, gray_img):
    """Process a single frame with all UI elements and improved visual effects"""
    for face in faces_detected:
        (x, y, w, h) = face
        roi_gray = gray_img[y:y+h, x:x+h]
        label, confidence = face_recognizer.predict(roi_gray)
        
        # Get gender and emotion
        gender, emotion = analyze_face(frame, face)
        
        # Calculate recognition percentage
        recognition_percent = max(0, min(100, 100 - confidence))
        
        # Determine face box color based on confidence
        if recognition_percent >= 70:
            box_color = (0, 255, 0)  # Green for high confidence
        elif recognition_percent >= 50:
            box_color = (0, 165, 255)  # Orange for medium confidence
        else:
            box_color = (0, 0, 255)  # Red for low confidence
        
        # Draw rounded rectangle with appropriate color
        draw_rounded_rect(frame, face, color=box_color)
        
        # Add name and info with improved layout
        if recognition_percent >= 50:
            predicted_name = name_dict[label]
        else:
            predicted_name = "Unknown"
        
        put_text(frame, predicted_name, x, y-70)
        put_text(frame, f"Gender: {gender}", x, y-40)
        put_text(frame, f"Emotion: {emotion}", x, y-10)
        
        # Add UI elements
        add_ui_elements(frame, faces_detected, confidence, gender, emotion)
    
    if len(faces_detected) == 0:
        add_ui_elements(frame, faces_detected)
    
    return frame
