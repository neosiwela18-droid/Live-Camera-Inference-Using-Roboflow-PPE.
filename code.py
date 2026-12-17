from inference_sdk import InferenceConfiguration, InferenceHTTPClient
import cv2 as cv

API_KEY = ''
API_URL = ''
MODEL_ID = 'neo-siwela/construction_workers-1-rfdetr-medium-t1'

client = InferenceHTTPClient(
    api_key= API_KEY,
    api_url= API_URL
)

CLASS_COLORS = {
    "person": (255, 89, 94),
    "construction_vest": (0, 200, 255),
    "helmet": (255, 200, 0),
    "boots": (0, 255, 127),
    "no_gloves": (0, 0, 255),
    "goggles": (0, 255, 255),
    "no_goggles": (255, 0, 255),
    "fork_lift": (255, 0, 0),
    "gloves": (0, 255, 0),
    "no_boots":(255, 74, 86),
    "no_construction_vest": (92, 0, 204)
}

def draw_detection(frame, x, y, w, h, label, confidence, color):

    x1 = int(x - w / 2)
    y1 = int(y - h / 2)
    x2 = int(x + w / 2)
    y2 = int(y + h / 2)

    h_img, w_img = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img - 1, x2), min(h_img - 1, y2)


    cv.rectangle(frame, (x1, y1), (x2, y2), color, 2)


    text = f"{label} {100 * confidence:.2f}%"
    (tw, th), baseline = cv.getTextSize(
        text, cv.FONT_HERSHEY_SIMPLEX, 0.55, 1
    )

    ty = y1 - 8
    if ty - th < 0:
        ty = y1 + th + 8

    cv.rectangle(
        frame,
        (x1, ty - th - 5),
        (x1 + tw + 6, ty + 5),
        color,
        -1,
    )
    
    cv.putText(
        frame,
        text,
        (x1 + 3, ty),
        cv.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        1,
        cv.LINE_AA,
    )
    
    return frame

cap = cv.VideoCapture(0)

if not cap.isOpened():
    print('Error')
    exit()

frame_count = 0
while True:
    
    success, frame = cap.read()
    
    if not success:
        print('Issu with cam')
        break
    
    result = client.infer(
                            frame,
                            model_id = MODEL_ID
    )
    
    predict = result.get('predictions', [])
    
    for pred in predict:
        draw_detection(
            frame,
            pred['x'],
            pred['y'],
            pred['width'],
            pred['height'],
            pred['class'],
            pred['confidence'],
            CLASS_COLORS.get(pred['class'],(255, 255, 255))
            )
        

    frame_count += 1
    
    cv.imshow('Live Cam', frame)
    if cv.waitKey(1) & 0xFF == ord("q"):
        break
    
cap.release()
cv.destroyAllWindows()
