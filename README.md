# signlanguage-hand-tracking-model

Real-time Singaporean Sign Language (SgSL) recogniser supporting letters **A through M** (excluding **J**).
Uses OpenCV, MediaPipe's pretrained Hand Landmarker and geometric gesture rules.

## Files

- `hand_tracking.py`: model loading, camera loop, tracking, and drawing.
- `gestures.py`: extracts normalised hand features, evaluates gesture rules and label stabilization.
- `models/hand_landmarker.task`: pretrained model, downloaded automatically if missing.
- `requirements.txt`: dependencies.

## Future Plan
- Plan on adding the remaining letters (**N–Y**) and recognising dynamic letters (**J** and **Z**).