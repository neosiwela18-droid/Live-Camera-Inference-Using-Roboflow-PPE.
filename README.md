# Live Camera PPE Detection with Roboflow

## This MD file was made using AI!!!

This script runs real-time object detection on a webcam feed using a Roboflow-hosted model. It detects construction PPE items (helmets, vests, gloves, boots, goggles) and draws labeled bounding boxes on each frame.

## Requirements

- Python 3
- `opencv-python` (`cv2`)
- `inference-sdk` (Roboflow Inference SDK)
- A webcam
- A Roboflow API key and model endpoint

Install dependencies:

```bash
pip install opencv-python inference-sdk
```

## Configuration

```python
API_KEY = ''
API_URL = ''
MODEL_ID = 'neo-siwela/construction_workers-1-rfdetr-medium-t1'
```

- `API_KEY` is your Roboflow private API key.
- `API_URL` is the hosted inference server URL (leave blank to use the default Roboflow endpoint).
- `MODEL_ID` identifies the specific trained model on Roboflow.

The client is created once:

```python
client = InferenceHTTPClient(api_key=API_KEY, api_url=API_URL)
```

## Class Colors

`CLASS_COLORS` maps each detectable class to a BGR color used for its box:

| Class | Color (BGR) |
|---|---|
| person | (255, 89, 94) |
| construction_vest | (0, 200, 255) |
| helmet | (255, 200, 0) |
| boots | (0, 255, 127) |
| no_gloves | (0, 0, 255) |
| goggles | (0, 255, 255) |
| no_goggles | (255, 0, 255) |
| fork_lift | (255, 0, 0) |
| gloves | (0, 255, 0) |
| no_boots | (255, 74, 86) |
| no_construction_vest | (92, 0, 204) |

Any class not in this dictionary defaults to white `(255, 255, 255)`.

## The `draw_detection` Function

Roboflow returns each prediction as a center point plus width and height. The function converts that into corner coordinates:

```python
x1 = int(x - w / 2)
y1 = int(y - h / 2)
x2 = int(x + w / 2)
y2 = int(y + h / 2)
```

It then clamps the coordinates to the frame boundaries so boxes never extend outside the image:

```python
x1, y1 = max(0, x1), max(0, y1)
x2, y2 = min(w_img - 1, x2), min(h_img - 1, y2)
```

Next it draws the rectangle and builds a label string showing the class and confidence percentage:

```python
text = f"{label} {100 * confidence:.2f}%"
```

The label background is positioned above the box. If there is not enough room above, it is placed below instead:

```python
ty = y1 - 8
if ty - th < 0:
    ty = y1 + th + 8
```

A filled rectangle is drawn behind the text, then the text is written in black for contrast.

## Main Loop

```python
cap = cv.VideoCapture(0)
```

Opens the default webcam (index `0`). If it fails to open, the script prints `Error` and exits.

For each frame:

1. `cap.read()` grabs a frame. If reading fails, it prints a message and breaks.
2. `client.infer(frame, model_id=MODEL_ID)` sends the frame to Roboflow and returns predictions.
3. `result.get('predictions', [])` safely extracts the prediction list.
4. Each prediction is passed to `draw_detection` with its class color.
5. `cv.imshow('Live Cam', frame)` displays the annotated frame.
6. `cv.waitKey(1) & 0xFF == ord("q")` exits the loop when `q` is pressed.

After the loop, the camera is released and all windows are closed:

```python
cap.release()
cv.destroyAllWindows()
```

## How It Works End to End

The webcam frame is captured locally, sent over the network to Roboflow's inference server, and the model returns bounding boxes, class names, and confidence scores. The script overlays those results on the original frame and shows it in a window, producing a live PPE-detection view.

## Notes

- Inference runs on Roboflow's servers, so an internet connection and valid API key are required.
- Sending every frame over the network adds latency; frame rate depends on connection speed and model response time.
- Keep your API key private. Do not commit it to a public repository.
