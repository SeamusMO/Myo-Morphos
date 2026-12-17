# Myo-Morphos

A brief project I transitioned away from after coming up with the idea for NRIR. The goal was to create an accurate visual representation of the gym progress a lifter could get after a period of training.

**Status:** archived prototype. It is no longer in active development, and its output has not been validated against real before-and-after results.

## What it does

Myo-Morphos is a small FastAPI service. You send it a physique photo, and it estimates the scale of the body in the image, projects how much muscle could be gained in a year, and warps the arms and shoulders to show that growth.

## Photos

| Before | After (projected) |
|:---:|:---:|
| <img src="images/before-after.jpg" alt="Front double biceps, original" width="350"> |

## How it works

1. **Landmarks and silhouette.** MediaPipe finds the pose, face and body outline, and OpenCV turns the outline into an edge map.
2. **Scale.** Pixels per inch is a weighted average of three estimates: head height, shoulder width and upper-arm length. Estimates that disagree with the upper-arm value are down-weighted.
3. **Wrist measurement.** Wrist width and circumference are measured from the edge map, falling back to points further up the forearm if the wrist is poorly visible.
4. **Growth estimate.** Lyle McDonald's model gives a yearly muscle gain in pounds, which is converted to volume (1.06 g/mL) and split across muscle groups.
5. **Warping.** The deltoids, biceps and triceps are located by ray casting, their added volume is converted to pixels, and the image is warped to match.

## Setup

You need Python 3 and MediaPipe 0.10 or newer.

```bash
pip install fastapi uvicorn python-multipart opencv-python mediapipe numpy scipy matplotlib
python api.py
```

The server runs at `http://localhost:4000`. On first start it downloads the MediaPipe pose and face models next to `api.py`.

## Configuration

Settings are constants at the top of `api.py`.

| Constant | Default | Meaning |
|---|---|---|
| `USER_HEIGHT_INCHES` | `70` | Lifter's height, used for scale |
| `YEARS_TRAINING` | `0` | Training age, from `0` to `4` |
| `MALEBOOL` | `True` | Selects the male or female formulas |
| `DEFINEDSHOULDER` | `"RIGHT"` | Side used for the wrist and upper-arm measurements |

## API

### `GET /health`

Returns `{"status": "healthy"}`.

### `POST /analyze`

Takes an image as multipart form data in the `file` field.

```bash
curl -F "file=@photo.jpg" http://localhost:4000/analyze
```

A successful response looks like this:

```json
{
  "success": true,
  "image": "data:image/jpeg;base64,...",
  "measurements": {
    "wrist_data": {},
    "face_data": {},
    "shoulder_data": {},
    "global_ppi": 0.0,
    "insertion_data": {}
  }
}
```

If processing raises an error, the response has `"success": false`, an `error` message and the original image. If no wrist measurement can be made, it returns only an `error` message.

The latest output image is also saved as `output.jpg` in the working directory.

## Photo guidelines

- Use one person per photo, with the face, shoulders and arms clearly visible.
- Flex your arms. Warping only happens when the right elbow is bent to less than 90°, as in a front or back double biceps. Otherwise the image comes back unchanged.
- The intended poses were front and back double biceps, side chest or triceps, relaxed, and lat spread, but not all of them are supported by the warping step.

## Limitations

- Only the shoulders and arms are changed. Growth is calculated for the torso, legs and other groups but never drawn.
- The projection covers one year.
- Scale relies on population averages, such as a 9.25 in head and shoulder width proportional to height.
- Bicep and triceps each receive half of the total arm volume *per arm*, so arm growth is about double what the distribution intends.
- Camera angle, lighting, clothing and busy backgrounds can all affect the measurements.
