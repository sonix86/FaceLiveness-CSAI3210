# Fool the Camera

CSAI-3210 Assignment 2. A phone supplies the video feed. The laptop detects faces and displays **REAL** or **FAKE** for each detected face using a model trained on your dataset. Predictions run locally and require no action from the people in view.

## Windows executable

Open `dist/FaceLiveness-v4/FaceLiveness-v4.exe` for the updated desktop window for recording, video import, training, evaluation and the live demo. Keep the `_internal` folder next to the executable. This build runs the model on the CPU. When launched from this project's `dist` folder, it uses the same `data` and `runs` directories as the Python commands. A copied application folder stores its data next to its executable.

For Camo Studio on this laptop, select source `0` and backend `dshow`. Keep Camo open and confirm that it shows the iPhone. Begin with the recording function. After collecting and labeling all subjects, train the model and then start the demo.

To rebuild, use `build_windows.ps1` with a Python 3.11 environment containing the requirements below, CPU PyTorch and PyInstaller. The default build environment is `.build-venv`. Pass `-PythonExe` to use another CPU environment, or `-AppName FaceLiveness-v4` to build an adjacent copy.

## Screen and print checks in v4

The live demo now examines the full camera frame as well as the face crop. It associates a surrounding rectangular image with a detected phone, monitor, laptop or book. Three visible sides are sufficient when the fourth continues beyond the frame. A second object pass around a candidate rectangle helps with tilted displays. Two consistent observations produce **FAKE**, overriding a high crop-model score. A brief boundary dropout preserves this decision for at most 0.6 seconds. No old device boxes are reused on new frames.

A separate optical-flow check tests whether the face and surrounding image move together as a plane. It can support a visible print boundary. Mere translation, a stationary face, head direction or a rectangle alone does not establish liveness or a spoof. A live face beside a phone is evaluated separately. Screen/print decisions display their reason without presenting the crop model's raw score as a fused probability.

The custom binary checkpoints remain `runs/liveness-v3.pt` and `runs/liveness-v3-distance.pt`; v4 changes the inference pipeline and does not retrain them on annotated screenshots. The added [Torchvision SSDLite320 COCO model](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html) locates generic objects only. It is not a pretrained anti-spoofing classifier. Its local weights and source/license information are in `liveness/assets/`. Inference does not download models or transmit camera images.

Run `python -m unittest discover -s tests -v` for geometry, independent per-face decisions, profile continuity, photo/replay rejection and optical-flow regressions. Real-world validation must include new live people, profiles, several distances, printed photos, phone/laptop photos and replay videos. These checks reduce visible-screen false accepts; they do not guarantee rejection of every print, cropped borderless photo or replay. Archived face crops cannot validate full-scene context. Missing optional object weights produce a visible limited-observation warning.

## Set up Python on Windows

Use Python 3.11. Run the commands in PowerShell from the project folder.

```powershell
py -3.11 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
```

For NVIDIA training, install the CUDA build of PyTorch and torchvision before installing requirements. Use the Windows CUDA 12.8 command for version 2.9.1 without torchaudio. The training and demo commands select CUDA automatically when available. [PyTorch installation commands](https://pytorch.org/get-started/previous-versions/#v291)

## Record iPhone clips without Camo

Use the built-in Camera app to film the four presentations listed below. Record short clips and keep each clip labeled with one subject and presentation. Use **Settings > Camera > Formats > Most Compatible** to record H.264 for easier Windows decoding. Connect the iPhone by USB, unlock it and use **Import** in Windows Photos to copy the selected clips. [Apple's transfer instructions](https://support.apple.com/en-us/120267)

Import the crops with the same subject IDs and presentation labels used by live collection. This example takes up to 20 crops at one-second intervals from one clip. Store the original clips privately. The code accepts several paths after `--video` when they share a subject and presentation.

```powershell
& $python -m liveness.import_video --subject p01 --presentation real --video 'data/raw/p01-real.MOV' --count 20 --interval 1
```

The importer saves crops and labels to the same `data/manifest.csv` as live collection. Use `--rotate 90`, `180` or `270` if a clip's orientation still comes out sideways after metadata rotation. Train and evaluate normally after importing. For the live demonstration, connect a phone using one of the following methods.

## Connect the iPhone through Safari

1. Connect the iPhone and the laptop to the same trusted local network. Run the bridge on Windows. It prints the Safari address, a new eight-digit code and a path to a temporary certificate profile. If the wrong adapter is selected, pass `--host` with the IPv4 address of the adapter the iPhone can reach.

   ```powershell
   & $python -m liveness.phone
   ```

2. Send the generated `.mobileconfig` file to your own iPhone via a trusted channel and open it. Transfer the identified profile file only. In Settings, tap **Profile Downloaded** and install the profile. Then go to **Settings > General > About > Certificate Trust Settings** and enable trust for the generated **FaceLiveness Camera CA** certificate. Safari requires a trusted HTTPS address for camera access. [Install a profile](https://support.apple.com/en-us/102400) · [Enable certificate trust](https://support.apple.com/en-us/102390)
3. Open the printed HTTPS address in Safari. Enter the eight-digit code, tap **Включить камеру** and allow camera access. Keep Safari and the bridge open. If Safari cannot connect, check the address, the network and whether Windows Firewall allows the Python bridge on that trusted network. The bridge receives frames in memory and provides them to the desktop on `127.0.0.1`.
4. Open another PowerShell window for collection or the live demo. Use the printed desktop address as `--source`. Leave `--backend` at `auto`. You can open the collector and press **Q** before **Space** to check the feed without saving any crops.

   ```powershell
   & $python -m liveness.demo --source http://127.0.0.1:8766/video --checkpoint runs/best.pt
   ```

The certificate can be reused for the same Windows IPv4 address until it expires. If the address changes, use the newly generated profile. Remove the profile from the iPhone after the project.

## Connect the iPhone through Camo

1. Open Camo Camera on the iPhone and Camo Studio on Windows. Complete the Windows compatibility add-on setup so desktop apps can see the virtual camera. [Camo setup instructions](https://camo.com/support/camo/camo-getting-started)
2. Connect the phone with a USB data cable, grant camera permission in the iPhone app and select the iPhone in Camo Studio. Check that Camo Studio shows the iPhone feed. [Camo iPhone guide](https://camo.com/support/how-to/use-iphone-as-webcam)
3. Start the collector below with `--source 0 --backend dshow`. If the feed is unavailable or shows a different camera, try another device index. Point the iPhone away from the laptop to confirm which camera supplies the feed. Press **Q** before **Space** if you only want a preview.

The app also supports a USB webcam device index and a direct HTTP(S) or RTSP phone-stream URL. Use `--backend auto` for a stream URL.

## Collect your data

Ask for consent first. Assign one pseudonym per person depicted and reuse it for every presentation of that person's face. Include several consenting people in each split and collect these four presentations.

| `--presentation` | What the phone camera sees |
| --- | --- |
| `real` | The person in front of the camera |
| `print` | A printed photo of that person |
| `screen` | A still photo of that person on a display |
| `replay` | A recording of that person playing on a display |

This command records one session for one subject and presentation using the Camo camera device. With Safari, replace `--source 0 --backend dshow` with `--source http://127.0.0.1:8766/video`. Press **Space** to start saving crops. Repeat across sessions, varying lighting, angle, distance, paper types, displays and display brightness. Use **Q** to stop early.

```powershell
& $python -m liveness.collect --source 0 --backend dshow --subject p01 --presentation real --count 20 --interval 1
```

The collector saves square face crops under `data/images/` and writes `data/manifest.csv`. Collection and import accept frames with a single detected face, so each crop can use the specified subject and presentation. Keep the media and metadata private and delete course face data after grades are released. To use existing private square face crops, place them under `data/` and fill in the CSV with columns `path,subject,presentation,split`, relative image paths and blank split values.

## Train and evaluate

```powershell
& $python -m liveness.prepare --manifest data/manifest.csv --seed 3210
& $python -m liveness.train --manifest data/manifest.csv
& $python -m liveness.evaluate --manifest data/manifest.csv
```

Prepare assigns entire people to splits, prioritizing coverage across presentations and aiming for 60/20/20 by person. Check for all four presentation types in the summary. Finalize collection before assigning splits. You can also enter your own subject-disjoint splits using `train`, `val` and `test`.

Training starts from MobileNetV3 Small ImageNet-1K weights, downloaded on the first run. The new final layer produces one logit. The first stage trains the classifier with features frozen. The second stage fine-tunes the classifier and the last two feature modules with a lower learning rate. Feature BatchNorm running statistics stay fixed. Input crops are resized to 224 × 224 and normalized with ImageNet statistics. Training also uses random horizontal flips. [MobileNetV3 Small documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html)

Pass `--robust-augment` to test additional variations in position, lighting and partial occlusion during training. `--distance-augment` simulates loss of fine detail by reducing the native crop resolution during training. Measure performance on recordings with the intended viewing angles, distances and coverings.

The checkpoint with the lowest class-balanced validation loss is selected. A crop is REAL when its sigmoid score exceeds the saved threshold. Validation selects the threshold that maximizes live acceptance under a 5% fake acceptance target by default. Ties favor fewer fake accepts, then a higher threshold. The held-out evaluation uses the fixed threshold and reports a confusion matrix, fake acceptance and live rejection. `runs/evaluation.json` supplies the report. Review `runs/evaluation_errors.csv` privately for observed failures. These metrics cover detected crops. Record missed detections and the time of the first label in live rehearsals.

## Run the demo

Use the command from the Safari section for the bridge. For Camo, run the following.

```powershell
& $python -m liveness.demo --source 0 --backend dshow
```

Confirm the feed comes from the iPhone. The demo uses `runs/liveness-v3.pt` when available and otherwise loads `runs/best.pt`. With the v3 checkpoint, the adjacent `runs/liveness-v3-distance.pt` handles small face crops. To use other weights, pass `--checkpoint` and, optionally, `--distance-checkpoint`.

Each numbered face has its own liveness score. The detector scans at two resolutions and checks profiles in both directions. The decision uses a short window of scores, and visible facial motion can support a borderline score. Moving a photo can move the whole box, and a video replay can also contain facial motion. Very small or ambiguous detections can show **UNCERTAIN**. A simple illustrated face on a strongly colored, rounded object may show **FACE-LIKE IMAGE**. Frames without a face or that specific pattern show **No face detected**.

Head direction is relative to the image and gaze is approximate relative to the eyes. The preview can show closed eyes, an open mouth, possible hand overlap, hair across the eyes or nose, a mask, glasses, sunglasses and a visible outline around a face. Press **Q** to close the window.

The bundled model files and license notices are in `liveness/assets/`. Face detection uses the March 2023 YuNet model. Face and hand observations use the Float16 v1 MediaPipe landmark models. Hair overlap uses the MediaPipe Hair Segmenter. Mask and glasses observations use the Qualcomm v0.67.0 float ONNX FaceAttribNet export. [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) · [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) · [MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) · [MediaPipe Hair Segmenter](https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Hair) · [FaceAttribNet](https://huggingface.co/qualcomm/Facial-Attribute-Detection)
